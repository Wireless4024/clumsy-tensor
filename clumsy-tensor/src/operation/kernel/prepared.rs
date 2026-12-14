//! Repeated execution retains the same Tensor bindings, module owner and scratch.
use super::*;
use clumsy_compute::{
    Passes,
    launch::LaunchDecision,
};
use std::cell::RefMut;

/// One device-timed batch, not individual-dispatch latency or host API time.
#[derive(Clone, Copy, Debug)]
pub struct DeviceTiming {
    pub elapsed_ms: f64,
    pub repetitions: usize,
    pub method: &'static str,
}
impl DeviceTiming {
    pub fn mean_us(&self) -> f64 {
        self.elapsed_ms * 1000. / self.repetitions as f64
    }
}

/// A bound invocation. Inputs stay read-borrowed and outputs exclusively borrowed
/// until drop; scratch, resolved native entries and dynamic commands retain their execution owners.
/// No device allocation, Tensor rebinding or packet construction occurs in `run`.
pub struct Prepared<'kernel, 'buffers, A, W> {
    // Destroy captured commands before releasing the addresses they reference.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    replay: Option<(usize, timing::Replay)>,
    invocation: Invocation<'buffers, A, W>,
    kernel: Kernel<'kernel, A, W>,
    reads: Vec<Ref<'buffers, Allocation>>,
    writes: Vec<RefMut<'buffers, Allocation>>,
    scratch: Vec<Allocation>,
    decision: Option<LaunchDecision>,
    second_decision: Option<LaunchDecision>,
}
enum Invocation<'buffers, A, W> {
    Empty,
    #[cfg(feature = "dynamic")]
    Dynamic(Box<dyn clumsy_kernels::backend::ErasedDispatch>),
    Bound {
        /// Boxed once, when the launch is prepared: every run reuses them, and
        /// the empty and dynamic cases stay small.
        passes: Box<Passes<(binding::Entry<A, W>, A)>>,
        work: &'buffers W,
    },
}

impl<'kernel, A: Copy, W> Kernel<'kernel, A, W> {
    /// Bind initialized destinations once, using the same checks and loading path
    /// as `write_into`. Metadata used by the packet can be another input Tensor.
    /// Empty outputs do not invoke `bind`, load an image or allocate scratch.
    ///
    /// # Safety
    /// The `write_into` access contract must hold for EVERY repeated execution.
    /// All packet pointees must be supplied inputs, outputs or scratch, with their
    /// offsets in bounds. The callback must not retain addresses elsewhere or
    /// submit work. Scratch is initially uninitialized and is not reset on replay.
    pub async unsafe fn prepare_into<'buffers>(
        &self,
        inputs: &[&'buffers Tensor],
        outputs: &'buffers mut [&mut TensorMut],
        scratch: &[usize],
        work: &'buffers W,
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
    ) -> Result<Prepared<'kernel, 'buffers, A, W>> {
        ensure!(
            self.input_ranges.is_empty() && self.output_ranges.is_empty() && self.input_footprints.is_none(),
            "prepared kernels require full-storage bindings"
        );
        #[cfg(feature = "dynamic")]
        if let Device::Dynamic(device) = self.owner {
            crate::reject_capture("prepared kernel bindings")?;
            // SAFETY: the packet `bind` builds over resource offsets obeys the
            // same entry access contract, held for preparation and every retained run.
            let resources::Bound {
                dispatch,
                reads,
                writes,
                scratch,
            } = unsafe { resources::prepare_into(self, device, inputs, outputs, scratch, bind).await? };
            let (invocation, decision) = match dispatch {
                Some(dispatch) => (Invocation::Dynamic(dispatch), None),
                None => (Invocation::Empty, Some(LaunchDecision::Skip)),
            };
            return Ok(Prepared {
                #[cfg(any(feature = "cuda", feature = "hip"))]
                replay: None,
                invocation,
                kernel: Kernel::new(self.owner, self.module, self.entry),
                reads,
                writes,
                scratch,
                decision,
                second_decision: None,
            });
        }
        // SAFETY: the caller upholds prepare_into's contract; with no second invocation, the pair rule
        // reduces to the inherited allocate rule that scratch is written before it is read in each run.
        unsafe {
            self.prepare_pair_into(inputs, outputs, scratch, work, |inputs, outputs, scratch| {
                bind(inputs, outputs, scratch).map(|args| Passes::new(args, None))
            })
        }
    }

    /// Bind one or two ordered invocations of the same entry. Both launch plans
    /// are resolved before capture; timing includes the complete pair. Scratch
    /// and all address guards remain live across both submissions and replay.
    /// The callback returns a nonempty [`Passes`] sequence in execution order.
    /// # Safety
    /// The `prepare_into` contract applies to the pair as a whole. The first
    /// invocation must initialize every scratch element read by the second on
    /// EVERY run; neither may depend on scratch contents from a previous run.
    pub unsafe fn prepare_pair_into<'buffers>(
        &self,
        inputs: &[&'buffers Tensor],
        outputs: &'buffers mut [&mut TensorMut],
        scratch: &[usize],
        work: &'buffers W,
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<Passes<A>>,
    ) -> Result<Prepared<'kernel, 'buffers, A, W>> {
        // SAFETY: the caller upholds prepare_pair_into's contract for the pair; both dispatches use this
        // Kernel's own entry with its own module, the pairing that contract already covers.
        unsafe {
            self.prepare_dispatches_into(inputs, outputs, scratch, work, |inputs, outputs, scratch| {
                Ok(bind(inputs, outputs, scratch)?.map(|args| (*self.entry, args)))
            })
        }
    }

    /// Bind one or two ordered entries from this module with a common packet
    /// type. Each entry's own resource metadata and launch policy are resolved
    /// before capture. Selection may depend on the bound logical addresses.
    /// Each payload in the returned [`Passes`] contains its entry and packet.
    /// # Safety
    /// The complete pair obeys prepare_pair_into's initialization and lifetime
    /// contract. The selected entries must belong to this module.
    pub unsafe fn prepare_dispatches_into<'buffers>(
        &self,
        inputs: &[&'buffers Tensor],
        outputs: &'buffers mut [&mut TensorMut],
        scratch: &[usize],
        work: &'buffers W,
        bind: impl FnOnce(&[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<Passes<(TypedKernel<A, W>, A)>>,
    ) -> Result<Prepared<'kernel, 'buffers, A, W>> {
        crate::reject_capture("prepared kernel bindings")?;
        ensure!(
            self.input_ranges.is_empty() && self.output_ranges.is_empty() && self.input_footprints.is_none(),
            "prepared kernels require full-storage bindings"
        );
        #[cfg(feature = "dynamic")]
        if matches!(self.owner, Device::Dynamic(_)) {
            return Err(resources::unsupported(self.owner, "native multi-entry preparation"));
        }
        let specs = self.writable_specs(inputs, outputs)?;
        let run = self.preflight_values(inputs, &specs, scratch)?;
        let reads = inputs
            .iter()
            .map(|v| v.storage().read_encoded())
            .collect::<Result<Vec<_>>>()?;
        let mut writes = outputs
            .iter()
            .map(|v| v.storage().write())
            .collect::<Result<Vec<_>>>()?;
        let mut temporaries = if run {
            scratch
                .iter()
                .map(|bytes| Allocation::new(*bytes, self.owner.as_ref()))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let args = if run {
            Some(binding::with_bindings(
                self.owner,
                &[],
                inputs,
                &reads,
                Destinations {
                    specs: &specs,
                    allocations: &mut writes.iter_mut().map(|v| &mut **v).collect::<Vec<_>>(),
                    initialized: true,
                    ranges: &[],
                },
                scratch,
                &mut temporaries,
                bind,
            )?)
        } else {
            None
        };
        let prepare = |(entry, args): (TypedKernel<A, W>, A)| -> Result<_> {
            let entry = binding::Entry::resolve(self.owner, self.module, &entry)?;
            let decision = entry.plan(self.owner, &args, work)?;
            if let Some(decision) = decision {
                ensure!(
                    matches!(decision, LaunchDecision::Run(_)),
                    "nonempty output kernel skipped initialization"
                );
            }
            Ok(((entry, args), decision))
        };
        let (invocation, decision, second_decision) = match args {
            None => (Invocation::Empty, Some(LaunchDecision::Skip), None),
            Some(passes) => {
                let prepared = passes.try_map(prepare)?;
                let decision = prepared.first().1;
                let second_decision = prepared.second().and_then(|pass| pass.1);
                let passes = Box::new(prepared.map(|(pass, _)| pass));
                (Invocation::Bound { passes, work }, decision, second_decision)
            }
        };
        Ok(Prepared {
            #[cfg(any(feature = "cuda", feature = "hip"))]
            replay: None,
            invocation,
            kernel: Kernel::new(self.owner, self.module, self.entry),
            reads,
            writes,
            scratch: temporaries,
            decision,
            second_decision,
        })
    }
}

impl<A: Copy, W> Prepared<'_, '_, A, W> {
    /// The production policy's checked launch at preparation, or None for CPU/Dynamic execution.
    pub fn launch_decision(&self) -> Option<LaunchDecision> {
        self.decision
    }
    /// Optional second launch at preparation; absent for single-stage or CPU execution.
    pub fn second_launch_decision(&self) -> Option<LaunchDecision> {
        self.second_decision
    }
    pub fn entry_name(&self) -> &'static str {
        match &self.invocation {
            Invocation::Bound { passes, .. } => passes.first().0.name(),
            _ => self.kernel.entry.name(),
        }
    }
    pub fn second_entry_name(&self) -> Option<&'static str> {
        match &self.invocation {
            Invocation::Bound { passes, .. } => passes.second().map(|v| v.0.name()),
            _ => None,
        }
    }

    /// Enqueue on the Tensor owner's stream; outputs become accessible on drop.
    /// Native execution retains entry resolution and replans from current work
    /// under live access guards. Dynamic execution calls its retained command
    /// directly, without encoding or resource discovery.
    pub fn run(&mut self) -> Result<()> {
        #[cfg(feature = "dynamic")]
        if let Invocation::Dynamic(dispatch) = &mut self.invocation {
            // SAFETY: preparation retains all Storage read/write grants and
            // private scratch until after this command is dropped. The caller
            // promised the entry contract for every repetition.
            return unsafe { dispatch.run() };
        }
        let (passes, work) = match &self.invocation {
            Invocation::Bound { passes, work } => (passes.as_ref(), *work),
            _ => return Ok(()),
        };
        let kernel = &self.kernel;
        // SAFETY: Invocation::Bound is built only by prepare_dispatches_into, whose caller's contract
        // holds for every repeated run. The retained reads/writes/scratch keep the bound allocations
        // alive, unreplaced and exclusive; with_addresses re-acquires this owner's guards for the enqueue.
        binding::with_addresses(
            kernel.owner,
            &[],
            &[],
            &self.reads,
            &mut self.writes.iter_mut().map(|v| &mut **v).collect::<Vec<_>>(),
            &mut self.scratch,
            |_, _, _| unsafe {
                for (entry, args) in passes {
                    entry.execute(kernel.owner, *args, work)?;
                }
                Ok(())
            },
        )
    }

    /// Measure a serial device batch. CUDA/HIP capture the ordinary `run` path once
    /// per repetition count, then use native events around graph replay. Loading,
    /// binding, graph construction/upload and allocation are outside the interval.
    /// Graph scheduling and any queue gaps are included; short kernels can remain launch dominated.
    /// Callers own warmup, statistical sampling and exclusive use of the GPU.
    /// Unsupported backends report an error, never host wall time.
    pub fn time(&mut self, repetitions: usize) -> Result<DeviceTiming> {
        ensure!(repetitions > 0, "device timing needs nonzero repetitions");
        ensure!(
            !matches!(self.invocation, Invocation::Empty),
            "empty kernel invocation has no device timing"
        );
        // Explicit device timing owns its event interval, including capture/replay.
        #[cfg(feature = "fastrace")]
        let _trace = clumsy_gpu_driver::profiling::suppress_gpu();
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            let owner = self.kernel.owner;
            let capturing = match owner {
                #[cfg(feature = "cuda")]
                Device::Cuda(device) => device.stream().is_capturing()?,
                #[cfg(feature = "hip")]
                Device::Hip(device) => device.stream().is_capturing()?,
                _ => {
                    return Err(TensorError::UnsupportedBackend {
                        operation: "prepared kernel device timing",
                    }
                    .into());
                }
            };
            ensure!(!capturing, "device timing cannot nest inside stream capture");
            if self.replay.as_ref().map(|v| v.0) != Some(repetitions) {
                self.replay = None;
                self.replay = Some((repetitions, timing::Replay::capture(owner, repetitions, || self.run())?));
            }
            let replay = &mut self.replay.as_mut().expect("prepared graph").1;
            return binding::with_addresses(
                owner,
                &[],
                &[],
                &self.reads,
                &mut self.writes.iter_mut().map(|v| &mut **v).collect::<Vec<_>>(),
                &mut self.scratch,
                |_, _, _| replay.time(repetitions),
            );
        }
        #[allow(unreachable_code)]
        Err(TensorError::UnsupportedBackend {
            operation: "prepared kernel device timing",
        }
        .into())
    }
}

#[cfg(any(feature = "cuda", feature = "hip"))]
mod timing {
    use super::*;
    use clumsy_gpu_driver::{
        Event,
        ExecutableGraph,
        GpuBackend,
        Stream,
    };
    use std::rc::Rc;

    pub(super) enum Replay {
        #[cfg(feature = "cuda")]
        Cuda(NativeReplay<clumsy_gpu_driver::Cuda>),
        #[cfg(feature = "hip")]
        Hip(NativeReplay<clumsy_gpu_driver::Hip>),
    }
    impl Replay {
        pub(super) fn capture(owner: &Device, repetitions: usize, run: impl FnMut() -> Result<()>) -> Result<Self> {
            match owner {
                #[cfg(feature = "cuda")]
                Device::Cuda(device) => Ok(Self::Cuda(NativeReplay::capture(
                    device.stream().clone(),
                    repetitions,
                    run,
                )?)),
                #[cfg(feature = "hip")]
                Device::Hip(device) => Ok(Self::Hip(NativeReplay::capture(
                    device.stream().clone(),
                    repetitions,
                    run,
                )?)),
                _ => Err(TensorError::UnsupportedBackend {
                    operation: "prepared kernel device timing",
                }
                .into()),
            }
        }
        pub(super) fn time(&mut self, repetitions: usize) -> Result<DeviceTiming> {
            let (elapsed_ms, method) = match self {
                #[cfg(feature = "cuda")]
                Self::Cuda(replay) => (replay.time()?, "cuda_graph_device_time"),
                #[cfg(feature = "hip")]
                Self::Hip(replay) => (replay.time()?, "hip_graph_device_time"),
            };
            Ok(DeviceTiming {
                elapsed_ms,
                repetitions,
                method,
            })
        }
    }
    pub(super) struct NativeReplay<B: GpuBackend> {
        // Drain/destroy the graph before its events and stream.
        graph: ExecutableGraph<B>,
        start: Event<B>,
        end: Event<B>,
        stream: Rc<Stream<B>>,
    }
    impl<B: GpuBackend> NativeReplay<B> {
        fn capture(stream: Rc<Stream<B>>, repetitions: usize, mut run: impl FnMut() -> Result<()>) -> Result<Self> {
            stream.synchronize()?;
            stream.begin_capture(B::CAPTURE_THREAD_LOCAL)?;
            let captured = (0..repetitions).try_for_each(|_| run());
            // Always leave capture, including a failed launch.
            let graph = stream.end_capture();
            captured?;
            let graph = graph?.instantiate()?;
            graph.upload(&stream)?;
            stream.synchronize()?;
            let start = stream.context().new_event(true)?;
            let end = stream.context().new_event(true)?;
            Ok(Self {
                graph,
                start,
                end,
                stream,
            })
        }
        fn time(&mut self) -> Result<f64> {
            self.start.record(&self.stream)?;
            // SAFETY: the graph replays Prepared::run launches whose prepare_* contract holds on every run;
            // the owning Prepared keeps their allocations alive, and its `replay` field drops first, where
            // ExecutableGraph::drop synchronizes. check_stream rejects another owner's stream.
            unsafe {
                self.graph.launch(&self.stream)?;
            }
            self.end.record(&self.stream)?;
            Ok(f64::from(self.start.elapsed_ms(&self.end)?))
        }
    }
}
