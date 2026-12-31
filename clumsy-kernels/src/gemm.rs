//! Dense products on a native stream. Share recipes, not workspace or bindings.
use crate::{
    Entry,
    Modules,
    NN,
    NativeLoader,
    Probe,
    ProfileProvenance,
    TuningLevel,
    TuningPolicy,
    autotune::{
        NativeMeasurement,
        TuningCache,
        TuningOptions,
        execute_heuristic,
    },
    nn::gemm::{
        self,
        Bf16Args,
        F32Image,
        Fp8Image,
        GemmArgs,
        HalfImage,
        menu,
        split::{
            self,
            Bf16Output,
            PartialArgs,
            SplitK,
            SumArgs,
        },
    },
};
use anyhow::Result;
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    TypedKernel,
    memory::{
        Global,
        ReadWrite,
    },
    nn::Gemm,
};
use clumsy_gpu_driver::{
    Buffer,
    ErrorKind,
    Stream,
};
use std::{
    cell::RefCell,
    rc::Rc,
};
use tuning::{
    Choice,
    Invocation,
    Recipe,
};

mod tuning;

type FloatOutput = Global<f32, ReadWrite>;

// Keep each packet paired with its own image facts and resolved ABI.
macro_rules! products {
    ($($name:ident: $packet:ty, $image:ty, $tiles:path $(, $op:ident: $ty:ty)?;)+) => {
        /// A dense matrix mode with current guarded device addresses. `Tf32`
        /// explicitly permits input rounding. Full F32 and F64 stay separate.
        pub enum Product {
            $($name($packet $(, $ty)?),)+
        }

        enum Bound {
            $($name($packet, $image $(, $ty)?),)+
        }

        impl Bound {
            fn direct(&self, mut offer: impl FnMut(Recipe)) {
                match self {
                    $(Self::$name(a, i $(, $op)?) => $tiles(a, $(*$op,)? i).map(Recipe::direct).for_each(&mut offer),)+
                }
            }

            fn prepare_direct<B: NativeLoader>(&self, modules: &mut Modules<B>, name: &str) -> Result<Option<Prepared<B>>> {
                match self {
                    $(Self::$name(a, i $(, $op)?) => {
                        let Some(kernel) = $tiles(a, $(*$op,)? i).find(|k| k.name() == name) else { return Ok(None) };
                        Ok(probe(modules, kernel, a)?.map(|entry| Prepared::$name(entry, *a)))
                    })+
                }
            }
        }

        impl Product {
            fn bind<B: NativeLoader>(self, modules: &mut Modules<B>) -> Result<Bound> {
                match self {
                    $(Self::$name(a $(, $op)?) => Ok(Bound::$name(a, *modules.image_fact::<$image>(&NN)? $(, $op)?)),)+
                }
            }
        }

        enum Prepared<B: NativeLoader> {
            $($name(Entry<B, $packet>, $packet),)+
            SumF32(Partition<B, FloatOutput>),
            SumBf16(Partition<B, Bf16Output>),
        }

        impl<B: NativeLoader> Prepared<B> {
            unsafe fn run(&self, rt: &mut Runtime<'_, B>) -> Result<()> {
                // SAFETY: the caller retains the guarded operands, axes and
                // exclusive output through all submissions on this stream.
                unsafe {
                    match self {
                        $(Self::$name(entry, args) => rt.modules.launch_resolved(rt.stream, entry, args, &()).map(|_| ()),)+
                        Self::SumF32(p) => p.run(rt),
                        Self::SumBf16(p) => p.run(rt),
                    }
                }
            }
        }
    };
}

products! {
    Bf16: Bf16Args, HalfImage, menu::bf16;
    Bf16F32: GemmArgs<BF16, BF16, f32>, HalfImage, menu::bf16_f32;
    F16F32: GemmArgs<F16, F16, f32>, HalfImage, menu::f16_f32;
    Tf32: GemmArgs<f32>, F32Image, menu::tf32;
    F16: GemmArgs<F16>, HalfImage, menu::f16, op: Gemm;
    E4M3: GemmArgs<F8E4M3FN>, Fp8Image, gemm::tiles_f8e4m3fn, op: Gemm;
    E5M2: GemmArgs<F8E5M2>, Fp8Image, gemm::tiles_f8e5m2, op: Gemm;
}

struct Bucket<B: NativeLoader> {
    owner: Rc<()>,
    cache: Rc<RefCell<TuningCache<Choice<B>>>>,
}

/// Retain one instance per CUDA or HIP stream. Releasing the partial planes
/// after every product can synchronize the stream.
pub struct DenseGemm<B: NativeLoader> {
    stream: Rc<Stream<B>>,
    scratch: Option<Buffer<B, f32>>,
    bucket: Option<Bucket<B>>,
}

impl<B: NativeLoader> DenseGemm<B> {
    pub fn new(stream: Rc<Stream<B>>) -> Self {
        Self {
            stream,
            scratch: None,
            bucket: None,
        }
    }

    /// Launch the selected product. `host_axes` is the batch metadata before
    /// upload. Bypass and full-precision fallback report no tuning selection.
    /// Only `Fast` can regroup K. Grow scratch on demand, never during graph
    /// recording or capture. Warm up before recording a `CaptureFrame` so it
    /// can retain the buffer. Without space or retention, use the direct entry.
    ///
    /// # Safety
    /// Supply live [`GemmArgs`] views with the batch dimensions, input spans,
    /// representable offsets and exclusive output required by
    /// [`product`](crate::nn::gemm::product). Retain guards, allocations and
    /// replay dependencies as for [`Modules::launch`], including on error.
    /// The axes must match the device packet and any [`Bf16Args`] bias must
    /// be readable and disjoint from output. Every trial overwrites output.
    pub unsafe fn launch(
        &mut self,
        modules: &mut Modules<B>,
        product: Product,
        host_axes: &[u64],
        policy: TuningPolicy,
    ) -> Result<Option<ProfileProvenance>> {
        let product = product.bind(modules)?;
        if let Bound::Tf32(a, image) = &product
            && !image.tf32
        {
            let kernel = gemm::select_f32(a, Gemm::default(), Some(image));
            // SAFETY: input rounding was optional; the packet is unchanged.
            unsafe { modules.launch(&NN, &self.stream, &kernel, a, &())? };
            return Ok(None);
        }
        let mut rt = Runtime {
            modules,
            stream: &self.stream,
            scratch: &mut self.scratch,
        };
        let TuningPolicy::Enabled(level) = policy else {
            let args = Invocation {
                product,
                axes: Default::default(),
            };
            // SAFETY: the ordinary plan has the caller's guarded views.
            unsafe { execute_heuristic::<Choice<B>>(&mut rt, &args)? };
            return Ok(None);
        };
        let args = Invocation {
            product,
            axes: host_axes.into(),
        };
        let bucket = match &self.bucket {
            Some(bucket) if Rc::ptr_eq(&bucket.owner, &rt.modules.owner) => bucket,
            _ => self.bucket.insert(Bucket {
                owner: rt.modules.owner.clone(),
                cache: rt.modules.module_tuning(&NN)?.cache(),
            }),
        };
        let mut timer = NativeMeasurement::new(self.stream.clone());
        // SAFETY: all alternatives use this stream and exclusive output. Each
        // rebinds and validates the current invocation before submission.
        let outcome = unsafe {
            bucket
                .cache
                .try_borrow_mut()?
                .execute_observed(&mut rt, &args, TuningOptions::new(level), &mut timer)?
        };
        Ok(Some(outcome.provenance))
    }
}

struct Runtime<'a, B: NativeLoader> {
    modules: &'a mut Modules<B>,
    stream: &'a Rc<Stream<B>>,
    scratch: &'a mut Option<Buffer<B, f32>>,
}

fn probe<B: NativeLoader, A>(
    modules: &mut Modules<B>,
    kernel: TypedKernel<A>,
    args: &A,
) -> Result<Option<Entry<B, A>>> {
    let result = modules.resolve(&NN, &kernel).and_then(|entry| {
        modules.plan_resolved(&entry, args, &())?;
        Ok(entry)
    });
    Ok(match Probe::from_result(result)? {
        Probe::Eligible(entry) => Some(entry),
        Probe::Ineligible(_) => None,
    })
}

struct Partition<B: NativeLoader, O> {
    split: SplitK<O>,
    partial: Entry<B, PartialArgs>,
    finish: Entry<B, SumArgs<O>>,
}

impl<B: NativeLoader> Runtime<'_, B> {
    fn prepare_split<O: Copy>(
        &mut self,
        split: SplitK<O>,
        finish: TypedKernel<SumArgs<O>>,
    ) -> Result<Option<Partition<B, O>>> {
        let stream = self.stream;
        let frame = stream.has_capture_frame();
        if !frame && stream.is_capturing()? {
            // Bare graph capture cannot retain our private allocation.
            return Ok(None);
        }
        // Neither plan reads the workspace address. Check both launches before
        // growing it, then take a write guard only when actually submitting.
        let (partial, sum) = split.bind(core::ptr::null_mut());
        let Some(partial) = probe(self.modules, split.partial, &partial)? else {
            return Ok(None);
        };
        let Some(finish) = probe(self.modules, finish, &sum)? else {
            return Ok(None);
        };
        let len = split.scratch_len();
        if self.scratch.as_ref().is_none_or(|b| b.len() < len) {
            if frame {
                return Ok(None);
            }
            // SAFETY: every invocation initializes all active cells before use.
            match unsafe { stream.alloc::<f32>(len) } {
                Ok(buffer) => *self.scratch = Some(buffer),
                Err(e) if e.kind() == ErrorKind::OutOfMemory => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
        Ok(Some(Partition { split, partial, finish }))
    }
}

impl<B: NativeLoader, O: Copy> Partition<B, O> {
    unsafe fn run(&self, rt: &mut Runtime<'_, B>) -> Result<()> {
        let scratch = rt.scratch.as_mut().expect("prepared split workspace");
        let (ptr, _guard) = scratch.device_ptr_mut(rt.stream)?;
        let (partial, sum) = self.split.bind(ptr as *mut f32);
        // SAFETY: scratch is exclusive to these ordered passes on this stream.
        // Propagate even a post-enqueue error; do not retry the direct launch.
        unsafe {
            rt.modules.launch_resolved(rt.stream, &self.partial, &partial, &())?;
            rt.modules.launch_resolved(rt.stream, &self.finish, &sum, &())?;
        }
        Ok(())
    }
}
