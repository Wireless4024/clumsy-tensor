//! This is a separate consumer crate: the anchor below is its only reference
//! to the provider package. Discovery and every operation use the public SDK.
extern crate clumsy_backend_example as _;

use anyhow::Result;
use clumsy_compute::{
    DType,
    DynLayout,
    memory::{
        Global,
        ReadWrite,
    },
    nn::Gemm,
    ops::Binary,
};
use clumsy_kernels::{
    Module,
    TuningLevel,
    TuningPolicy,
    backend::{
        Access,
        AllocationId,
        BinaryOperation,
        BufferSpec,
        ErasedBuffer,
        ErasedDevice,
        ErasedDispatch,
        Format,
        Initialization,
        KernelPacket,
        LocalFuture,
        MatmulOperation,
        Operation,
        Owner,
        PrepareOptions,
        ResourceView,
        TensorSpec,
        UnsupportedOperation,
        initialize,
        with_providers,
    },
    nn::PreparedMatmul,
};
use std::{
    any::Any,
    rc::Rc,
    task::{
        Context,
        Poll,
        Waker,
    },
};

const NAME: &str = "example-matmul";
const F32: Format = Format::Dense(DType::F32);
const BYPASS: PrepareOptions = PrepareOptions {
    tuning: TuningPolicy::Bypass,
};

fn poll<T>(future: &mut LocalFuture<'_, T>) -> Poll<Result<T>> {
    future.as_mut().poll(&mut Context::from_waker(Waker::noop()))
}
fn complete<T>(mut future: LocalFuture<'_, T>) -> Result<T> {
    // Each fixture step yields once; upload composes allocation and transfer.
    // A production caller chooses its local executor; the SDK imposes no runtime
    // or Send bound.
    for _ in 0..5 {
        if let Poll::Ready(value) = poll(&mut future) {
            return value;
        }
    }
    panic!("mock completion did not finish");
}
fn device() -> Result<Rc<dyn ErasedDevice>> {
    Ok(initialize(NAME, "")?.expect("explicit anchor must retain provider registration"))
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_ne_bytes()).collect()
}
fn read(device: &dyn ErasedDevice, buffer: &dyn ErasedBuffer) -> Result<Vec<u8>> {
    let view = ResourceView::new(
        buffer,
        0,
        buffer.spec().bytes(),
        Access::Read,
        Initialization::Initialized,
    )?;
    // SAFETY: every caller finishes prior writes and keeps the bytes initialized
    // and readable until this synchronous test completion returns.
    complete(unsafe { device.readback(view) })
}

struct Fixture {
    lhs: DynLayout,
    rhs: DynLayout,
    prepared: PreparedMatmul,
    buffers: [Box<dyn ErasedBuffer>; 3],
}
impl Fixture {
    fn new(device: &dyn ErasedDevice) -> Result<Self> {
        let lhs = DynLayout::strided(&[2, 3], &[1, 2])?;
        let rhs = DynLayout::contiguous([3, 2])?;
        let prepared = PreparedMatmul::new(&lhs, &rhs)?;
        let mut a = vec![0xa5; 32];
        a[5..29].copy_from_slice(&bytes(&[1., 4., 2., 5., 3., 6.]));
        let mut b = vec![0xa5; 29];
        b[3..27].copy_from_slice(&bytes(&[7., 8., 9., 10., 11., 12.]));
        let c = vec![0xa5; 29];
        let upload = |data: Vec<u8>| complete(device.upload(BufferSpec::new(F32, data.len(), 1)?, data));
        Ok(Self {
            lhs,
            rhs,
            prepared,
            buffers: [upload(a)?, upload(b)?, upload(c)?],
        })
    }
    fn operation(&self) -> Operation<'_> {
        Operation::Matmul(MatmulOperation {
            policy: Gemm::default(),
            prepared: &self.prepared,
            tensors: [
                TensorSpec {
                    format: F32,
                    value_dtype: DType::F32,
                    layout: &self.lhs,
                    logical_offset: 1,
                },
                TensorSpec {
                    format: F32,
                    value_dtype: DType::F32,
                    layout: &self.rhs,
                    logical_offset: 0,
                },
                TensorSpec {
                    format: F32,
                    value_dtype: DType::F32,
                    layout: self.prepared.output_layout(),
                    logical_offset: 1,
                },
            ],
        })
    }
    fn views(&self) -> Result<[ResourceView<'_>; 3]> {
        Ok([
            ResourceView::new(&*self.buffers[0], 1, 28, Access::Read, Initialization::Initialized)?,
            ResourceView::new(&*self.buffers[1], 3, 24, Access::Read, Initialization::Initialized)?,
            ResourceView::new(&*self.buffers[2], 3, 20, Access::Write, Initialization::Initialized)?,
        ])
    }
    fn prepare(&self, device: &dyn ErasedDevice, options: PrepareOptions) -> Result<Box<dyn ErasedDispatch>> {
        // SAFETY: the layouts describe these initialized F32 inputs, output has
        // exclusive writable access, and no transfer or invocation is pending.
        // This includes tuning trials performed during preparation.
        unsafe { complete(device.prepare(self.operation(), &self.views()?, None, options)) }
    }
    fn check_output(&self, device: &dyn ErasedDevice) -> Result<()> {
        let output = read(device, &*self.buffers[2])?;
        assert_eq!(&output[..7], &[0xa5; 7]);
        assert_eq!(&output[7..23], bytes(&[58., 64., 139., 154.]));
        assert_eq!(&output[23..], &[0xa5; 6]);
        Ok(())
    }
}

#[test]
fn explicit_anchor_discovers_semantic_only_provider_and_preserves_arguments() -> Result<()> {
    assert!(with_providers(|providers| providers
        .iter()
        .any(|provider| provider.name() == NAME))?);
    assert!(initialize("not-a-linked-provider", "")?.is_none());
    let opaque = "adapter=0, opaque=(keep spaces), utf8=\u{2713}\n";
    let a = initialize(NAME, opaque)?.expect("linked provider");
    let b = device()?;
    assert_eq!(a.backend().name(), NAME);
    assert!(a.catalogue_backend().is_none());
    assert!(!a.owner().same(b.owner()));
    // The provider recognizes the exact raw fixture string. Any normalization
    // in discovery or forwarding would make the successful init above fail.
    assert!(initialize(NAME, opaque.trim()).is_err());
    assert!(initialize(NAME, "adapter=99").is_err());
    Ok(())
}

#[test]
fn typed_strided_matmul_replays_after_erased_owners_are_dropped() -> Result<()> {
    let device = device()?;
    let fixture = Fixture::new(&*device)?;
    assert!(device.supports(&fixture.operation())?);
    #[cfg(feature = "fastrace")]
    let before = clumsy_kernels::profiling::discovery_counters();
    let mut invocation = fixture.prepare(&*device, BYPASS)?;
    #[cfg(feature = "fastrace")]
    {
        let after = clumsy_kernels::profiling::discovery_counters();
        assert_eq!(
            tuning_counts(before),
            tuning_counts(after),
            "bypass must not enter the tuner"
        );
        assert_eq!(after.resource_downcasts - before.resource_downcasts, 3);
    }
    #[cfg(feature = "fastrace")]
    let prepared = clumsy_kernels::profiling::discovery_counters();
    for _ in 0..3 {
        // SAFETY: the same initialized inputs/exclusive output remain owned and
        // no operation is concurrent with this complete synchronous invocation.
        unsafe { invocation.run()? };
    }
    #[cfg(feature = "fastrace")]
    assert_eq!(clumsy_kernels::profiling::discovery_counters(), prepared);
    fixture.check_output(&*device)?;
    drop(fixture);
    drop(device);
    #[cfg(feature = "fastrace")]
    let retained = clumsy_kernels::profiling::discovery_counters();
    // SAFETY: the prepared invocation retains all concrete resources; no other
    // handles remain to race its initialized inputs or exclusive output.
    unsafe { invocation.run()? };
    drop(invocation);
    #[cfg(feature = "fastrace")]
    assert_eq!(clumsy_kernels::profiling::discovery_counters(), retained);
    Ok(())
}

#[test]
fn owned_transfers_can_be_cancelled_and_outlive_their_wrappers() -> Result<()> {
    let device = device()?;
    let spec = BufferSpec::new(F32, 8, 1)?;
    let mut upload = device.upload(spec, vec![0; 8]);
    assert!(poll(&mut upload).is_pending());
    drop(upload);
    let buffer = complete(device.upload(spec, (0..8).collect()))?;
    let view = ResourceView::new(&*buffer, 1, 4, Access::Write, Initialization::Initialized)?;
    // SAFETY: this local test owns the exclusive writable byte range until the
    // pending transfer is cancelled; no copy has started in this mock provider.
    let mut write = unsafe { device.write(view, vec![9; 4]) };
    assert!(poll(&mut write).is_pending());
    drop(write);
    assert_eq!(read(&*device, &*buffer)?, (0..8).collect::<Vec<_>>());
    // SAFETY: the cancelled write released its resources, and this completion
    // holds exclusive access to the same bounded byte range.
    complete(unsafe { device.write(view, vec![9; 4]) })?;
    let view = ResourceView::new(&*buffer, 0, 8, Access::Read, Initialization::Initialized)?;
    // SAFETY: all bytes are initialized and no writer remains during readback.
    let pending = unsafe { device.readback(view) };
    drop(buffer);
    drop(device);
    assert_eq!(complete(pending)?, [0, 9, 9, 9, 9, 5, 6, 7]);
    Ok(())
}

struct ForeignBuffer(Box<dyn ErasedBuffer>);
impl ErasedBuffer for ForeignBuffer {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn owner(&self) -> &Owner {
        self.0.owner()
    }
    fn allocation(&self) -> &AllocationId {
        self.0.allocation()
    }
    fn spec(&self) -> BufferSpec {
        self.0.spec()
    }
}

#[test]
fn owner_and_concrete_type_must_both_match() -> Result<()> {
    let a = device()?;
    let b = device()?;
    let buffer = complete(a.upload(BufferSpec::new(F32, 4, 4)?, bytes(&[3.])))?;
    let view = ResourceView::new(&*buffer, 0, 4, Access::Read, Initialization::Initialized)?;
    // SAFETY: the source owns initialized readable bytes. The SDK rejects the
    // mismatched initialized device before calling the provider's transfer.
    let error = complete(unsafe { b.readback(view) }).expect_err("foreign owner must be rejected");
    assert!(error.to_string().contains("owner mismatch"));
    let foreign = ForeignBuffer(buffer);
    let view = ResourceView::new(&foreign, 0, 4, Access::Read, Initialization::Initialized)?;
    // SAFETY: the wrapper retains the actual initialized allocation and valid
    // access declarations, but its erased concrete type is deliberately foreign.
    let error = complete(unsafe { a.readback(view) }).expect_err("foreign concrete type must be rejected");
    assert!(error.to_string().contains("type mismatch"));
    Ok(())
}

#[test]
fn unsupported_operations_are_explicit_capability_results() -> Result<()> {
    let device = device()?;
    let fixture = Fixture::new(&*device)?;
    let layout = DynLayout::contiguous([1])?;
    let prepared = clumsy_kernels::binary::prepare(&layout, &layout)?;
    let tensor = TensorSpec {
        format: F32,
        value_dtype: DType::F32,
        layout: &layout,
        logical_offset: 0,
    };
    let binary = Operation::Binary(BinaryOperation {
        operation: Binary::Add,
        parameters: &[],
        prepared: &prepared,
        tensors: [tensor; 3],
    });
    assert!(!device.supports(&binary)?);
    // SAFETY: all three views contain initialized input/writable output extents
    // matching these scalar descriptors; the provider declines before execution.
    let error = unsafe { complete(device.prepare(binary, &fixture.views()?, None, BYPASS)) }
        .err()
        .expect("unsupported binary");
    assert_eq!(
        error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
        "binary"
    );
    let packet = KernelPacket::new(&0u32, &[])?;
    assert!(!device.supports(&packet.operation(None, "example_kernel", 1))?);
    // SAFETY: this unsupported no-resource entry cannot access storage.
    let error = unsafe { complete(device.prepare(packet.operation(None, "example_kernel", 1), &[], None, BYPASS)) }
        .err()
        .expect("unsupported kernel");
    assert_eq!(
        error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
        "example_kernel"
    );
    Ok(())
}

#[test]
fn plans_policy_also_works_without_a_timer_feature() -> Result<()> {
    let device = device()?;
    let fixture = Fixture::new(&*device)?;
    let options = PrepareOptions {
        tuning: TuningPolicy::Enabled(TuningLevel::Plans),
    };
    let mut first = fixture.prepare(&*device, options)?;
    #[cfg(feature = "fastrace")]
    let prepared = clumsy_kernels::profiling::discovery_counters();
    // SAFETY: the fixture grants its complete, nonoverlapping invocation.
    unsafe { first.run()? };
    #[cfg(feature = "fastrace")]
    assert_eq!(clumsy_kernels::profiling::discovery_counters(), prepared);
    fixture.check_output(&*device)?;
    #[cfg(feature = "fastrace")]
    let before_rebind = clumsy_kernels::profiling::discovery_counters();
    let mut cached = fixture.prepare(&*device, options)?;
    #[cfg(feature = "fastrace")]
    {
        let rebound = clumsy_kernels::profiling::discovery_counters();
        assert_eq!(rebound.tuning_measurements, before_rebind.tuning_measurements);
        assert_eq!(rebound.tuning_candidates, before_rebind.tuning_candidates);
        #[cfg(not(feature = "autotune"))]
        assert_eq!(tuning_counts(rebound), tuning_counts(before_rebind));
    }
    // SAFETY: the first synchronous invocation completed; the same grants hold.
    unsafe { cached.run()? };
    fixture.check_output(&*device)?;
    Ok(())
}

/// A consumer's packet for `example_scale`, in the layout its provider documents.
#[repr(C)]
#[derive(clumsy_compute::ShaderArg)]
struct ScaleArgs {
    input: Global<f32>,
    output: Global<f32, ReadWrite>,
    len: u64,
    stride: u64,
    factor: f32,
}

#[test]
fn kernel_packets_preserve_unaligned_origins_and_retain_concrete_commands() -> Result<()> {
    let device = initialize("example-dynamic", "")?.expect("linked kernel provider");
    let descriptor = Module::registered("example-custom");
    let module = complete(device.load_module(&descriptor))?;
    let mut source = vec![0xa5; 30];
    source[7..27].copy_from_slice(&bytes(&[1., 2., 3., 4., 5.]));
    let input = complete(device.upload(BufferSpec::new(F32, source.len(), 1)?, source))?;
    let output = complete(device.upload(BufferSpec::new(F32, 24, 1)?, vec![0xa5; 24]))?;
    let resources = [
        ResourceView::new(&*input, 3, 27, Access::Read, Initialization::Initialized)?,
        ResourceView::new(&*output, 1, 22, Access::Write, Initialization::Initialized)?,
    ];
    // Each view handle holds its byte offset within its resource: one F32 in.
    let packet = KernelPacket::new(
        &ScaleArgs {
            input: Global::new(core::ptr::without_provenance(4)),
            output: Global::new_mut(core::ptr::without_provenance_mut(4)),
            len: 3,
            stride: 2,
            factor: 2.,
        },
        &[0, 1],
    )?;
    let call = packet.operation(Some(&descriptor), "example_scale", 3);
    assert!(device.supports(&call)?);
    // SAFETY: the three strided F32 values are initialized at byte 7, 15 and
    // 23; the exclusive output interval is byte 5..17. Both lie in their views.
    let mut command = unsafe { complete(device.prepare(call, &resources, Some(&*module), BYPASS))? };
    drop(module);
    #[cfg(feature = "fastrace")]
    let before = clumsy_kernels::profiling::discovery_counters();
    // SAFETY: no resource access races this synchronous execution.
    unsafe { command.run()? };
    #[cfg(feature = "fastrace")]
    assert_eq!(clumsy_kernels::profiling::discovery_counters(), before);
    let result = read(&*device, &*output)?;
    assert_eq!(&result[..5], &[0xa5; 5]);
    assert_eq!(&result[5..17], bytes(&[2., 6., 10.]));
    assert_eq!(&result[17..], &[0xa5; 7]);
    drop(input);
    drop(output);
    drop(device);
    // SAFETY: the typed command retains all resources and no competing handles
    // remain; its original initialized input/exclusive output grants still hold.
    unsafe { command.run()? };
    Ok(())
}

#[cfg(feature = "fastrace")]
fn tuning_counts(counts: clumsy_kernels::profiling::DiscoveryCounters) -> [u64; 10] {
    [
        counts.tuning_module_lookups,
        counts.tuning_family_lookups,
        counts.tuning_keys,
        counts.tuning_candidates,
        counts.tuning_fingerprints,
        counts.tuning_disk_setups,
        counts.tuning_disk_reads,
        counts.tuning_disk_writes,
        counts.tuning_timers,
        counts.tuning_measurements,
    ]
}
