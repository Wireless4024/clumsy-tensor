#![cfg(feature = "backend")]

use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use clumsy_compute::{
    DType,
    DynLayout,
    encoding::QuantizedFormat,
    memory::{
        Global,
        ReadWrite,
    },
    ops::Binary,
};
use clumsy_kernels::{
    BackendKey,
    Module,
    TuningLevel,
    TuningPolicy,
    Variant,
    backend::{
        Access,
        Adapter,
        AllocationId,
        Backend,
        BinaryOperation,
        BufferSpec,
        ErasedBuffer,
        ErasedDevice,
        ErasedModule,
        Format,
        Initialization,
        KernelPacket,
        Operation,
        Owner,
        PrepareOptions,
        ResourceView,
        TensorSpec,
        TypedResource,
    },
};
use std::{
    any::Any,
    cell::{
        Cell,
        RefCell,
    },
    future::Future,
    ops::Range,
    pin::pin,
    rc::{
        Rc,
        Weak,
    },
    task::{
        Context as TaskContext,
        Poll,
        Waker,
    },
};

const KEY: BackendKey = BackendKey::new("sdk-contract-mock");
const MODULE: &str = "sdk_contract_fill";
const BYPASS: PrepareOptions = PrepareOptions {
    tuning: TuningPolicy::Bypass,
};

#[derive(Clone, Copy)]
struct Program {
    stamp: u8,
    fail: bool,
}

#[clumsy_kernels::module(default)]
fn registered_fill() -> Module {
    direct_program(11, false)
}

fn direct_program(stamp: u8, fail: bool) -> Module {
    Module::new(MODULE).with_variant(Variant::new(KEY).with_artifact(Program { stamp, fail }))
}

#[derive(Clone)]
struct ObservedResource {
    allocation: AllocationId,
    spec: BufferSpec,
    offset: usize,
    bytes: usize,
    access: Access,
    initialization: Initialization,
}

#[derive(Default)]
struct State {
    allocations: Cell<usize>,
    preparations: Cell<usize>,
    runs: Cell<usize>,
    loads: RefCell<Vec<u8>>,
    options: Cell<Option<PrepareOptions>>,
    resources: RefCell<Vec<ObservedResource>>,
    tensors: RefCell<Vec<(Format, DType, usize)>>,
    buffers: RefCell<Vec<Weak<MockBuffer>>>,
    module: RefCell<Weak<MockModule>>,
    drops: RefCell<Vec<&'static str>>,
}

struct MockDevice {
    state: Rc<State>,
}
struct MockBuffer {
    state: Rc<State>,
    spec: BufferSpec,
    bytes: RefCell<Vec<u8>>,
}
struct MockModule {
    state: Rc<State>,
    stamp: u8,
}
struct MockDispatch {
    state: Rc<State>,
    buffer: Weak<MockBuffer>,
    module: Weak<MockModule>,
    offset: usize,
    bytes: usize,
    value: u8,
}

macro_rules! record_drop {
    ($ty:ty, $name:literal) => {
        impl Drop for $ty {
            fn drop(&mut self) {
                self.state.drops.borrow_mut().push($name);
            }
        }
    };
}
record_drop!(MockDevice, "device");
record_drop!(MockBuffer, "buffer");
record_drop!(MockModule, "module");
record_drop!(MockDispatch, "dispatch");

struct LocalBackend;

// SAFETY: independent byte stores model non-overlapping device allocations.
// Transfers complete synchronously when polled and own all staging/resources.
// The only executable entry is a checked byte fill; unsupported semantic work
// is rejected during preparation. Rc/RefCell deliberately make this backend local.
unsafe impl Backend for LocalBackend {
    const KEY: BackendKey = KEY;
    type Device = MockDevice;
    type Buffer = MockBuffer;
    type Module = MockModule;
    type Dispatch = MockDispatch;

    fn init(arguments: &str) -> Result<Self::Device> {
        ensure!(arguments == "same-hardware", "unexpected mock device arguments");
        Ok(MockDevice { state: Rc::default() })
    }
    fn memory_domain(_: &MockDevice) -> Option<u64> {
        Some(7)
    }
    fn memory_info(_: &MockDevice) -> Result<Option<clumsy_kernels::backend::MemoryInfo>> {
        Ok(Some(clumsy_kernels::backend::MemoryInfo {
            free_bytes: 16,
            total_bytes: 16,
        }))
    }
    async fn allocate(device: Rc<MockDevice>, spec: BufferSpec) -> Result<MockBuffer> {
        ensure!(spec.alignment() == 1, "byte-vector mock supports alignment 1");
        device.state.allocations.set(device.state.allocations.get() + 1);
        Ok(MockBuffer {
            state: device.state.clone(),
            spec,
            bytes: RefCell::new(vec![0; spec.bytes()]),
        })
    }
    fn buffer_spec(buffer: &MockBuffer) -> BufferSpec {
        buffer.spec
    }
    async unsafe fn write(device: Rc<MockDevice>, buffer: Rc<MockBuffer>, offset: usize, bytes: Vec<u8>) -> Result<()> {
        ensure!(Rc::ptr_eq(&device.state, &buffer.state), "foreign transfer owner");
        buffer.bytes.borrow_mut()[offset..offset + bytes.len()].copy_from_slice(&bytes);
        Ok(())
    }
    async unsafe fn read(device: Rc<MockDevice>, buffer: Rc<MockBuffer>, range: Range<usize>) -> Result<Vec<u8>> {
        ensure!(Rc::ptr_eq(&device.state, &buffer.state), "foreign transfer owner");
        Ok(buffer.bytes.borrow()[range].to_vec())
    }
    async fn synchronize(device: Rc<MockDevice>) -> Result<()> {
        drop(device);
        Ok(())
    }
    fn supports(_: &MockDevice, operation: &Operation<'_>) -> Result<bool> {
        Ok(match operation {
            Operation::Kernel(call) => call.entry == "fill",
            Operation::Binary(call) => call.operation == Binary::Add && call.parameters.is_empty(),
            Operation::Matmul(_) => false,
        })
    }
    fn load_module(
        device: Rc<MockDevice>,
        _: &Module,
        variant: &Variant,
    ) -> impl Future<Output = Result<MockModule>> + 'static {
        let program = variant
            .get_artifact::<Program>()
            .copied()
            .context("missing mock program");
        async move {
            let program = program?;
            device.state.loads.borrow_mut().push(program.stamp);
            ensure!(!program.fail, "mock module load failure");
            Ok(MockModule {
                state: device.state.clone(),
                stamp: program.stamp,
            })
        }
    }
    async unsafe fn prepare(
        device: &Rc<MockDevice>,
        operation: &Operation<'_>,
        resources: &[TypedResource<MockBuffer>],
        module: Option<&Rc<MockModule>>,
        options: PrepareOptions,
    ) -> Result<MockDispatch> {
        let state = &device.state;
        state.preparations.set(state.preparations.get() + 1);
        state.options.set(Some(options));
        // These checks make owner-spoof regressions observable without ever
        // reading or writing a resource in the wrong initialized context.
        ensure!(
            resources
                .iter()
                .all(|resource| Rc::ptr_eq(state, &resource.buffer.state)),
            "typed preparation received foreign buffer owner"
        );
        ensure!(
            module.is_none_or(|module| Rc::ptr_eq(state, &module.state)),
            "typed preparation received foreign module owner"
        );
        *state.resources.borrow_mut() = resources
            .iter()
            .map(|resource| ObservedResource {
                allocation: resource.allocation.clone(),
                spec: resource.spec,
                offset: resource.offset,
                bytes: resource.bytes,
                access: resource.access,
                initialization: resource.initialization,
            })
            .collect();
        let call = match operation {
            Operation::Binary(call) => {
                *state.tensors.borrow_mut() = call
                    .tensors
                    .iter()
                    .map(|tensor| (tensor.format, tensor.value_dtype, tensor.logical_offset))
                    .collect();
                ensure!(
                    call.tensors
                        .iter()
                        .zip(resources)
                        .all(|(tensor, resource)| tensor.format == resource.spec.format()),
                    "typed preparation received mismatched physical format"
                );
                if call
                    .tensors
                    .iter()
                    .any(|tensor| matches!(tensor.format, Format::Encoded(_)))
                {
                    bail!("mock codec unavailable");
                }
                bail!("mock semantic kernel unavailable");
            }
            Operation::Kernel(call) => call,
            Operation::Matmul(_) => bail!("mock matmul unavailable"),
        };
        let [view] = call.views else {
            bail!("fill expects one view");
        };
        let value = call.packet[core::mem::offset_of!(FillPacket, value)..]
            .first_chunk()
            .context("fill packet has no byte value")?;
        let resource = &resources[view.resource];
        ensure!(resource.access.writes(), "fill destination is not writable");
        let value = u8::try_from(u32::from_le_bytes(*value))?;
        let module = module.context("fill requires a module")?;
        *state.buffers.borrow_mut() = resources
            .iter()
            .map(|resource| Rc::downgrade(&resource.buffer))
            .collect();
        *state.module.borrow_mut() = Rc::downgrade(module);
        Ok(MockDispatch {
            state: state.clone(),
            buffer: Rc::downgrade(&resource.buffer),
            module: Rc::downgrade(module),
            offset: resource.offset,
            bytes: resource.bytes,
            value,
        })
    }
    unsafe fn run(device: &Rc<MockDevice>, dispatch: &mut MockDispatch) -> Result<()> {
        ensure!(Rc::ptr_eq(&device.state, &dispatch.state), "foreign dispatch owner");
        let buffer = dispatch.buffer.upgrade().context("prepared buffer was dropped")?;
        let module = dispatch.module.upgrade().context("prepared module was dropped")?;
        buffer.bytes.borrow_mut()[dispatch.offset..dispatch.offset + dispatch.bytes]
            .fill(dispatch.value.wrapping_add(module.stamp));
        dispatch.state.runs.set(dispatch.state.runs.get() + 1);
        Ok(())
    }
}

fn adapter() -> (Adapter<LocalBackend>, Rc<State>) {
    let device = Adapter::<LocalBackend>::new(LocalBackend::init("same-hardware").unwrap());
    let state = device.device().state.clone();
    (device, state)
}

fn spec(bytes: usize) -> BufferSpec {
    BufferSpec::new(Format::Dense(DType::U8), bytes, 1).unwrap()
}

// Mock transfers never return Pending; this keeps the contract tests independent
// of an async executor while still testing the erased completion interface.
fn complete<T>(future: impl Future<Output = Result<T>>) -> Result<T> {
    let mut future = pin!(future);
    match future.as_mut().poll(&mut TaskContext::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("mock transfer unexpectedly suspended"),
    }
}

fn failure<T>(result: Result<T>) -> anyhow::Error {
    match result {
        Ok(_) => panic!("expected rejection"),
        Err(error) => error,
    }
}

fn view(buffer: &dyn ErasedBuffer, offset: usize, bytes: usize, access: Access) -> ResourceView<'_> {
    ResourceView::new(buffer, offset, bytes, access, Initialization::Initialized).unwrap()
}

/// The mock fill entry's packet: the destination view and the byte to store.
#[repr(C)]
#[derive(clumsy_compute::ShaderArg)]
struct FillPacket {
    output: Global<u8, ReadWrite>,
    value: u32,
}

/// A fill of `resource` from its first byte.
fn fill_packet(resource: usize, value: u32) -> KernelPacket {
    let packet = FillPacket {
        output: Global::new_mut(core::ptr::without_provenance_mut(0)),
        value,
    };
    KernelPacket::new(&packet, &[resource]).unwrap()
}

fn fill(packet: &KernelPacket) -> Operation<'_> {
    packet.operation(None, "fill", 1)
}

fn binary<'a>(prepared: &'a clumsy_kernels::binary::Prepared, tensors: [TensorSpec<'a>; 3]) -> Operation<'a> {
    Operation::Binary(BinaryOperation {
        operation: Binary::Add,
        parameters: &[],
        prepared,
        tensors,
    })
}

struct ForeignBuffer {
    owner: Owner,
    source: Box<dyn ErasedBuffer>,
    delegate_any: bool,
    claimed_spec: Option<BufferSpec>,
}
impl ErasedBuffer for ForeignBuffer {
    fn as_any(&self) -> &dyn Any {
        if self.delegate_any { self.source.as_any() } else { self }
    }
    fn owner(&self) -> &Owner {
        &self.owner
    }
    fn allocation(&self) -> &AllocationId {
        self.source.allocation()
    }
    fn spec(&self) -> BufferSpec {
        self.claimed_spec.unwrap_or_else(|| self.source.spec())
    }
}
struct ForeignModule {
    owner: Owner,
    source: Box<dyn ErasedModule>,
    delegate_any: bool,
}
impl ErasedModule for ForeignModule {
    fn as_any(&self) -> &dyn Any {
        if self.delegate_any { self.source.as_any() } else { self }
    }
    fn owner(&self) -> &Owner {
        &self.owner
    }
}

#[test]
fn same_backend_does_not_merge_independently_initialized_owners() {
    let (local, state) = adapter();
    let (other, _) = adapter();
    assert_eq!(local.backend(), other.backend());
    assert!(!local.owner().same(other.owner()));
    assert_ne!(local.owner().id(), other.owner().id());
    assert_eq!(local.memory_domain(), Some(7));
    assert_eq!(local.memory_domain(), other.memory_domain());
    assert_eq!(local.memory_info().unwrap().unwrap().free_bytes, 16);
    let buffer = complete(other.allocate(spec(4))).unwrap();
    let module = complete(local.load_module(&direct_program(0, false))).unwrap();
    let values = fill_packet(0, 3);
    // The test owns the full write grant; rejection must precede typed access.
    let error = failure(unsafe {
        complete(local.prepare(
            fill(&values),
            &[view(&*buffer, 0, 4, Access::Write)],
            Some(&*module),
            BYPASS,
        ))
    });
    assert!(error.to_string().contains("owner mismatch"));
    assert_eq!(state.preparations.get(), 0);

    let buffer = complete(local.allocate(spec(4))).unwrap();
    let module = complete(other.load_module(&direct_program(0, false))).unwrap();
    let error = failure(unsafe {
        complete(local.prepare(
            fill(&values),
            &[view(&*buffer, 0, 4, Access::Write)],
            Some(&*module),
            BYPASS,
        ))
    });
    assert!(error.to_string().contains("owner mismatch"));
    assert_eq!(state.preparations.get(), 0);
}

#[test]
fn copied_owner_does_not_make_a_foreign_erased_concrete_type_valid() {
    let (local, state) = adapter();
    let buffer = ForeignBuffer {
        owner: local.owner().clone(),
        source: complete(local.allocate(spec(4))).unwrap(),
        delegate_any: false,
        claimed_spec: None,
    };
    let module = complete(local.load_module(&direct_program(0, false))).unwrap();
    let values = fill_packet(0, 3);
    // All storage is initialized and exclusively owned by this synchronous test.
    let error = failure(unsafe {
        complete(local.prepare(
            fill(&values),
            &[view(&buffer, 0, 4, Access::Write)],
            Some(&*module),
            BYPASS,
        ))
    });
    assert!(error.to_string().contains("type mismatch"));
    let buffer = complete(local.allocate(spec(4))).unwrap();
    let module = ForeignModule {
        owner: local.owner().clone(),
        source: module,
        delegate_any: false,
    };
    let error = failure(unsafe {
        complete(local.prepare(
            fill(&values),
            &[view(&*buffer, 0, 4, Access::Write)],
            Some(&module),
            BYPASS,
        ))
    });
    assert!(error.to_string().contains("type mismatch"));
    assert_eq!(state.preparations.get(), 0);
}

#[test]
fn reported_owner_cannot_spoof_recovered_buffer_owner() {
    let (local, state) = adapter();
    let (other, _) = adapter();
    let buffer = ForeignBuffer {
        owner: local.owner().clone(),
        source: complete(other.allocate(spec(4))).unwrap(),
        delegate_any: true,
        claimed_spec: None,
    };
    let module = complete(local.load_module(&direct_program(0, false))).unwrap();
    let values = fill_packet(0, 3);
    // A safe wrapper lies about ownership but delegates Any to a genuine private
    // buffer wrapper. The mock refuses wrong-owner resources without using them.
    assert!(
        unsafe {
            complete(local.prepare(
                fill(&values),
                &[view(&buffer, 0, 4, Access::Write)],
                Some(&*module),
                BYPASS,
            ))
        }
        .is_err()
    );
    assert_eq!(
        state.preparations.get(),
        0,
        "owner validation must precede typed preparation"
    );
}

#[test]
fn reported_owner_cannot_spoof_recovered_module_owner() {
    let (local, state) = adapter();
    let (other, _) = adapter();
    let buffer = complete(local.allocate(spec(4))).unwrap();
    let module = ForeignModule {
        owner: local.owner().clone(),
        source: complete(other.load_module(&direct_program(0, false))).unwrap(),
        delegate_any: true,
    };
    let values = fill_packet(0, 3);
    // No module entry is executed if recovery admits the spoof: the typed mock
    // records and rejects the foreign initialized owner during preparation.
    assert!(
        unsafe {
            complete(local.prepare(
                fill(&values),
                &[view(&*buffer, 0, 4, Access::Write)],
                Some(&module),
                BYPASS,
            ))
        }
        .is_err()
    );
    assert_eq!(
        state.preparations.get(),
        0,
        "owner validation must precede typed preparation"
    );
}

#[test]
fn byte_transfers_preserve_root_ranges_and_check_access_and_initialization() {
    let (device, state) = adapter();
    assert!(BufferSpec::new(Format::Dense(DType::U8), usize::MAX, 1).is_err());
    assert!(BufferSpec::new(Format::Dense(DType::U8), 8, 3).is_err());
    assert!(Format::Dense(DType::F64).bytes_for_shape(&[usize::MAX]).is_err());
    assert!(complete(device.upload(spec(8), vec![0; 7])).is_err());
    assert_eq!(state.allocations.get(), 0);
    let buffer = complete(device.upload(spec(8), (0..8).collect())).unwrap();
    assert!(ResourceView::new(&*buffer, usize::MAX, 1, Access::Write, Initialization::Uninitialized).is_err());
    assert!(ResourceView::new(&*buffer, 9, 0, Access::Write, Initialization::Uninitialized).is_err());
    assert!(ResourceView::new(&*buffer, 0, 1, Access::Read, Initialization::Uninitialized).is_err());
    assert!(ResourceView::new(&*buffer, 0, 1, Access::ReadWrite, Initialization::Uninitialized).is_err());
    assert!(ResourceView::new(&*buffer, 8, 0, Access::Read, Initialization::Uninitialized).is_ok());
    let write = ResourceView::new(&*buffer, 1, 4, Access::Write, Initialization::Uninitialized).unwrap();
    assert!(write.buffer().allocation().same(buffer.allocation()));
    // This test owns the only buffer handle and waits for every transfer before
    // granting another access; the initialized source was uploaded above.
    complete(unsafe { device.write(write, vec![9, 8, 7, 6]) }).unwrap();
    assert!(complete(unsafe { device.readback(write) }).is_err());
    let read = view(&*buffer, 1, 4, Access::Read);
    assert!(complete(unsafe { device.write(read, vec![0; 4]) }).is_err());
    assert!(complete(unsafe { device.write(write, vec![0; 3]) }).is_err());
    assert_eq!(complete(unsafe { device.readback(read) }).unwrap(), [9, 8, 7, 6]);
    assert_eq!(
        complete(unsafe { device.readback(view(&*buffer, 0, 8, Access::Read)) }).unwrap(),
        [0, 9, 8, 7, 6, 5, 6, 7]
    );
    complete(device.synchronize()).unwrap();
}

#[test]
fn semantic_roles_and_dense_logical_extents_are_checked_before_typed_preparation() {
    let (device, state) = adapter();
    let buffers: Vec<_> = (0..3).map(|_| complete(device.allocate(spec(4))).unwrap()).collect();
    let layout = DynLayout::contiguous(&[4_usize]).unwrap();
    let prepared = clumsy_kernels::binary::prepare(&layout, &layout).unwrap();
    let tensor = TensorSpec {
        format: Format::Dense(DType::U8),
        value_dtype: DType::U8,
        layout: &layout,
        logical_offset: 0,
    };
    for accesses in [
        [Access::Write, Access::Read, Access::Write],
        [Access::Read, Access::Read, Access::Read],
    ] {
        let resources = core::array::from_fn::<_, 3, _>(|index| view(&*buffers[index], 0, 4, accesses[index]));
        // All bytes exist and are initialized; invalid role declarations must
        // reject before this mock can read or write any resource.
        assert!(unsafe { complete(device.prepare(binary(&prepared, [tensor; 3]), &resources, None, BYPASS)) }.is_err());
    }
    let resources = [
        view(&*buffers[0], 0, 4, Access::Read),
        view(&*buffers[1], 0, 4, Access::Read),
        view(&*buffers[2], 0, 4, Access::Write),
    ];
    for logical_offset in [1, usize::MAX] {
        let invalid = TensorSpec {
            logical_offset,
            ..tensor
        };
        assert!(
            unsafe { complete(device.prepare(binary(&prepared, [invalid, tensor, tensor]), &resources, None, BYPASS)) }
                .is_err()
        );
    }
    assert_eq!(state.preparations.get(), 0);
}

#[test]
fn dense_reinterpret_preserves_physical_format_and_bounds_by_value_width() {
    let (device, state) = adapter();
    let buffers: Vec<_> = (0..3)
        .map(|_| complete(device.upload(spec(16), vec![0; 16])).unwrap())
        .collect();
    let layout = DynLayout::contiguous(&[2_usize]).unwrap();
    let prepared = clumsy_kernels::binary::prepare(&layout, &layout).unwrap();
    let tensor = TensorSpec {
        format: Format::Dense(DType::U8),
        value_dtype: DType::F32,
        layout: &layout,
        logical_offset: 1,
    };
    let resources = [
        view(&*buffers[0], 0, 16, Access::Read),
        view(&*buffers[1], 0, 16, Access::Read),
        view(&*buffers[2], 0, 16, Access::Write),
    ];
    // All-zero bytes are valid F32 values. Reinterpreting the dense allocation
    // changes its logical value width, not its retained physical format.
    let error = failure(unsafe { complete(device.prepare(binary(&prepared, [tensor; 3]), &resources, None, BYPASS)) });
    assert_eq!(error.to_string(), "mock semantic kernel unavailable");
    assert_eq!(state.preparations.get(), 1);
    assert_eq!(state.tensors.borrow()[0], (Format::Dense(DType::U8), DType::F32, 1));

    let invalid = TensorSpec {
        logical_offset: 3,
        ..tensor
    };
    // Five U8 values would fit, but this view requires five F32 values. The
    // adapter must reject before typed preparation can interpret the resource.
    let error = failure(unsafe {
        complete(device.prepare(binary(&prepared, [invalid, tensor, tensor]), &resources, None, BYPASS))
    });
    assert_eq!(error.to_string(), "logical view exceeds resource bytes");
    assert_eq!(state.preparations.get(), 1);
}

#[test]
fn declared_physical_format_must_match_the_recovered_allocation() {
    let (device, state) = adapter();
    let lhs = complete(device.allocate(BufferSpec::new(Format::Dense(DType::U32), 4, 1).unwrap())).unwrap();
    let rhs = complete(device.allocate(BufferSpec::new(Format::Dense(DType::F32), 4, 1).unwrap())).unwrap();
    let output = complete(device.allocate(BufferSpec::new(Format::Dense(DType::F32), 4, 1).unwrap())).unwrap();
    let layout = DynLayout::contiguous(&[1_usize]).unwrap();
    let prepared = clumsy_kernels::binary::prepare(&layout, &layout).unwrap();
    let tensor = TensorSpec {
        format: Format::Dense(DType::F32),
        value_dtype: DType::F32,
        layout: &layout,
        logical_offset: 0,
    };
    let resources = [
        view(&*lhs, 0, 4, Access::Read),
        view(&*rhs, 0, 4, Access::Read),
        view(&*output, 0, 4, Access::Write),
    ];
    // Initialized zero bytes are valid for both scalar types. The typed mock
    // rejects the declaration if it arrives, without interpreting those bytes.
    assert!(unsafe { complete(device.prepare(binary(&prepared, [tensor; 3]), &resources, None, BYPASS)) }.is_err());
    assert_eq!(
        state.preparations.get(),
        0,
        "format validation must precede typed preparation"
    );

    // A same-owner wrapper can expose a matching public format while delegating
    // Any to the real U32 allocation. Admission must inspect the recovered spec.
    let lhs = ForeignBuffer {
        owner: device.owner().clone(),
        source: lhs,
        delegate_any: true,
        claimed_spec: Some(rhs.spec()),
    };
    assert_eq!(lhs.spec().format(), tensor.format);
    let resources = [
        view(&lhs, 0, 4, Access::Read),
        view(&*rhs, 0, 4, Access::Read),
        view(&*output, 0, 4, Access::Write),
    ];
    assert!(unsafe { complete(device.prepare(binary(&prepared, [tensor; 3]), &resources, None, BYPASS)) }.is_err());
    assert_eq!(
        state.preparations.get(),
        0,
        "format validation must use the private recovered spec"
    );
}

#[test]
fn encoded_format_value_dtype_and_logical_origin_remain_distinct() {
    let (device, state) = adapter();
    let encoded = Format::Encoded(QuantizedFormat::Q8_0);
    let encoded_bytes = encoded.bytes_for_shape(&[32]).unwrap();
    let payload = vec![0; encoded_bytes];
    QuantizedFormat::Q8_0.validate_bytes(&payload).unwrap();
    let mut storage = vec![0; 3];
    storage.extend_from_slice(&payload);
    let lhs = complete(device.upload(BufferSpec::new(encoded, storage.len(), 1).unwrap(), storage)).unwrap();
    let dense = Format::Dense(DType::F16);
    let rhs = complete(device.upload(BufferSpec::for_shape(dense, &[4], 1).unwrap(), vec![0; 8])).unwrap();
    let output = complete(device.allocate(BufferSpec::for_shape(dense, &[4], 1).unwrap())).unwrap();
    let layout = DynLayout::contiguous(&[4_usize]).unwrap();
    let prepared = clumsy_kernels::binary::prepare(&layout, &layout).unwrap();
    let tensor = TensorSpec {
        format: dense,
        value_dtype: DType::F16,
        layout: &layout,
        logical_offset: 0,
    };
    let tensors = [
        TensorSpec {
            format: encoded,
            logical_offset: 7,
            ..tensor
        },
        tensor,
        tensor,
    ];
    let resources = [
        view(&*lhs, 3, encoded_bytes, Access::Read),
        view(&*rhs, 0, 8, Access::Read),
        view(&*output, 0, 8, Access::Write),
    ];
    let options = PrepareOptions {
        tuning: TuningPolicy::Enabled(TuningLevel::Plans),
    };
    // The encoded block and dense operands are initialized and the output is
    // exclusively owned. Codec support is the backend's admission decision.
    let error = failure(unsafe { complete(device.prepare(binary(&prepared, tensors), &resources, None, options)) });
    assert_eq!(error.to_string(), "mock codec unavailable");
    assert_eq!(state.preparations.get(), 1);
    assert_eq!(state.tensors.borrow()[0], (encoded, DType::F16, 7));
    let observed = &state.resources.borrow()[0];
    assert_eq!(
        (observed.spec.format(), observed.offset, observed.bytes),
        (encoded, 3, encoded_bytes)
    );
    assert_eq!(state.options.get(), Some(options));
}

#[test]
fn kernel_views_name_their_resources_and_dispatch_retains_its_dependencies() {
    let (device, state) = adapter();
    let weak_device = Rc::downgrade(device.device());
    let input = complete(device.upload(spec(4), vec![1, 2, 3, 4])).unwrap();
    let output = complete(device.allocate(spec(8))).unwrap();
    let root = output.allocation().clone();
    let module = complete(device.load_module(&direct_program(2, false))).unwrap();
    let resources = [
        view(&*input, 0, 4, Access::Read),
        ResourceView::new(&*output, 1, 4, Access::Write, Initialization::Uninitialized).unwrap(),
    ];
    let missing = fill_packet(2, 7);
    // Inputs remain initialized and the output has one exclusive writer.
    assert!(unsafe { complete(device.prepare(fill(&missing), &resources, Some(&*module), BYPASS)) }.is_err());
    assert_eq!(state.preparations.get(), 0);
    let values = fill_packet(1, 7);
    assert!(unsafe { complete(device.prepare(fill(&values), &resources, None, BYPASS)) }.is_err());
    #[cfg(feature = "fastrace")]
    let before = clumsy_kernels::profiling::discovery_counters();
    let mut dispatch = unsafe { complete(device.prepare(fill(&values), &resources, Some(&*module), BYPASS)) }.unwrap();
    assert!(dispatch.owner().same(device.owner()));
    let observed = state.resources.borrow();
    assert!(observed[1].allocation.same(&root));
    assert_eq!((observed[1].offset, observed[1].bytes), (1, 4));
    assert_eq!(
        (observed[1].access, observed[1].initialization),
        (Access::Write, Initialization::Uninitialized)
    );
    drop(observed);
    assert_eq!(state.options.get(), Some(BYPASS));
    #[cfg(feature = "fastrace")]
    {
        let after = clumsy_kernels::profiling::discovery_counters();
        assert_eq!(after.resource_downcasts - before.resource_downcasts, 3);
    }
    drop((module, input, output, device));
    assert!(weak_device.upgrade().is_some());
    assert!(state.module.borrow().upgrade().is_some());
    assert!(state.buffers.borrow().iter().all(|buffer| buffer.upgrade().is_some()));
    assert!(state.drops.borrow().is_empty());
    #[cfg(feature = "fastrace")]
    let before_replay = clumsy_kernels::profiling::discovery_counters();
    for _ in 0..3 {
        // The dispatch now holds the only strong resource owners. No conflicting
        // accesses exist; each synchronous repetition renews the write grant.
        unsafe { dispatch.run() }.unwrap();
    }
    #[cfg(feature = "fastrace")]
    assert_eq!(clumsy_kernels::profiling::discovery_counters(), before_replay);
    assert_eq!(state.preparations.get(), 1);
    assert_eq!(state.runs.get(), 3);
    assert_eq!(
        &*state.buffers.borrow()[0].upgrade().unwrap().bytes.borrow(),
        &[1, 2, 3, 4]
    );
    assert_eq!(
        &*state.buffers.borrow()[1].upgrade().unwrap().bytes.borrow(),
        &[0, 9, 9, 9, 9, 0, 0, 0]
    );
    drop(dispatch);
    assert!(weak_device.upgrade().is_none());
    assert!(state.module.borrow().upgrade().is_none());
    assert!(state.buffers.borrow().iter().all(|buffer| buffer.upgrade().is_none()));
    assert_eq!(
        &*state.drops.borrow(),
        &["dispatch", "module", "buffer", "buffer", "device"]
    );
}

#[test]
fn direct_modules_never_use_a_namesake_or_fallback_after_a_load_error() {
    let (device, state) = adapter();
    let _registered = complete(device.load_module(&Module::registered(MODULE))).unwrap();
    let _direct = complete(device.load_module(&direct_program(29, false))).unwrap();
    assert_eq!(&*state.loads.borrow(), &[11, 29]);
    let missing = Module::new(MODULE).with_variant(Variant::new(BackendKey::new("unrelated")));
    assert!(complete(device.load_module(&missing)).is_err());
    assert_eq!(&*state.loads.borrow(), &[11, 29]);
    let error = failure(complete(device.load_module(&direct_program(99, true))));
    assert_eq!(error.to_string(), "mock module load failure");
    assert_eq!(&*state.loads.borrow(), &[11, 29, 99]);
}
