//! A separately linked, local CPU provider for byte transfers and F32 matmul.
//! The implementation is deliberately private: consumers use only the public
//! backend SDK and an explicit `extern crate clumsy_backend_example as _` anchor.
//! Optional autotuning uses synthetic timings to demonstrate the shared contract,
//! not to report performance or recommend a real CPU implementation.

pub mod diagnostics;
mod dynamic;

#[cfg(feature = "autotune")]
mod tuning;
#[cfg(feature = "autotune")]
use clumsy_kernels::autotune::AutotunableImpl as _;

use anyhow::{
    Result,
    ensure,
};
use clumsy_compute::DType;
use clumsy_kernels::{
    BackendKey,
    backend::{
        Backend,
        BufferSpec,
        DynamicDevice,
        Format,
        MatmulOperation,
        Operation,
        PrepareOptions,
        TypedResource,
        UnsupportedOperation,
    },
};
use std::{
    cell::RefCell,
    future::poll_fn,
    ops::Range,
    rc::Rc,
    task::Poll,
};

const KEY: BackendKey = BackendKey::new("example-matmul");
const OPAQUE_ARGUMENTS: &str = "adapter=0, opaque=(keep spaces), utf8=\u{2713}\n";

struct Example;
struct Device {
    _local: Rc<()>,
    _arguments: String,
    #[cfg(feature = "autotune")]
    tuning: std::cell::OnceCell<tuning::Cache>,
}
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Block {
    _bytes: [u8; 16],
}
struct Buffer {
    spec: BufferSpec,
    // Explicit block alignment does not depend on a scalar's platform ABI.
    // Byte views let float elements begin at arbitrary byte origins.
    words: RefCell<Vec<Block>>,
}
impl Buffer {
    fn bytes(words: &[Block]) -> &[u8] {
        // SAFETY: Block has exactly 16 initialized bytes and no padding, and
        // allocation checked the padded extent before constructing this vector.
        unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
    }
    fn bytes_mut(words: &mut [Block]) -> &mut [u8] {
        // SAFETY: every byte pattern is valid Block and this borrow is exclusive.
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), std::mem::size_of_val(words)) }
    }
}

#[derive(Clone)]
struct Matrix {
    buffer: Rc<Buffer>,
    origin: usize,
    strides: [usize; 2],
}
impl Matrix {
    fn new(
        resource: &TypedResource<Buffer>,
        logical_offset: usize,
        shape: [usize; 2],
        strides: [usize; 2],
    ) -> Result<Self> {
        ensure!(
            matches!(resource.spec.format(), Format::Dense(_)),
            "matmul requires dense resources with F32 value interpretation"
        );
        let offset = logical_offset
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("logical byte origin overflows"))?;
        let bytes = if shape.contains(&0) {
            0
        } else {
            (shape[0] - 1)
                .checked_mul(strides[0])
                .and_then(|left| {
                    (shape[1] - 1)
                        .checked_mul(strides[1])
                        .and_then(|right| left.checked_add(right))
                })
                .and_then(|last| last.checked_add(1))
                .and_then(|elements| elements.checked_mul(4))
                .ok_or_else(|| anyhow::anyhow!("matrix byte extent overflows"))?
        };
        ensure!(
            offset.checked_add(bytes).is_some_and(|end| end <= resource.bytes),
            "matrix traversal exceeds its resource view"
        );
        let origin = resource
            .offset
            .checked_add(offset)
            .ok_or_else(|| anyhow::anyhow!("matrix origin overflows"))?;
        Ok(Self {
            buffer: resource.buffer.clone(),
            origin,
            strides,
        })
    }
    fn address(&self, row: usize, column: usize) -> usize {
        self.origin + (row * self.strides[0] + column * self.strides[1]) * 4
    }
    fn get(&self, bytes: &[u8], row: usize, column: usize) -> f32 {
        let address = self.address(row, column);
        f32::from_ne_bytes(bytes[address..address + 4].try_into().expect("checked matrix element"))
    }
}

#[derive(Clone)]
struct Bindings {
    matrices: [Matrix; 3],
    m: usize,
    n: usize,
    k: usize,
}
impl Bindings {
    fn new(call: &MatmulOperation<'_>, resources: &[TypedResource<Buffer>]) -> Result<Self> {
        ensure!(resources.len() == 3, "matmul needs three resources");
        let traversal = call.prepared.traversal();
        ensure!(
            traversal.batch_dims.is_empty(),
            "example backend supports nonbatched matmul only"
        );
        let (m, n, k) = (
            usize::try_from(traversal.m)?,
            usize::try_from(traversal.n)?,
            usize::try_from(traversal.k)?,
        );
        let lhs_strides = [
            usize::try_from(traversal.lhs_strides[0])?,
            usize::try_from(traversal.lhs_strides[1])?,
        ];
        let rhs_strides = [
            usize::try_from(traversal.rhs_strides[0])?,
            usize::try_from(traversal.rhs_strides[1])?,
        ];
        Ok(Self {
            matrices: [
                Matrix::new(&resources[0], call.tensors[0].logical_offset, [m, k], lhs_strides)?,
                Matrix::new(&resources[1], call.tensors[1].logical_offset, [k, n], rhs_strides)?,
                Matrix::new(&resources[2], call.tensors[2].logical_offset, [m, n], [n, 1])?,
            ],
            m,
            n,
            k,
        })
    }
}

struct Command {
    binding: Bindings,
    output: Vec<f32>,
}
impl Command {
    fn new(binding: Bindings) -> Result<Self> {
        let len = binding
            .m
            .checked_mul(binding.n)
            .ok_or_else(|| anyhow::anyhow!("output extent overflows"))?;
        let mut output = Vec::new();
        output.try_reserve_exact(len)?;
        output.resize(len, 0.);
        Ok(Self { binding, output })
    }
    fn execute(&mut self, columns: usize) {
        let [lhs, rhs, output] = &self.binding.matrices;
        {
            let lhs_words = lhs.buffer.words.borrow();
            let rhs_words = rhs.buffer.words.borrow();
            let (a, b) = (Buffer::bytes(&lhs_words), Buffer::bytes(&rhs_words));
            for row in 0..self.binding.m {
                for start in (0..self.binding.n).step_by(columns) {
                    for column in start..(start + columns).min(self.binding.n) {
                        let mut sum = 0f32;
                        for inner in 0..self.binding.k {
                            // Gemm's reduced-precision flags permit a faster
                            // approximation; full F32 remains a valid fallback.
                            sum = lhs.get(a, row, inner).mul_add(rhs.get(b, inner, column), sum);
                        }
                        self.output[row * self.binding.n + column] = sum;
                    }
                }
            }
        }
        // Scratch preserves the inputs until their last read, even when the
        // declared views use disjoint parts of the same root allocation.
        let mut words = output.buffer.words.borrow_mut();
        let bytes = Buffer::bytes_mut(&mut words);
        for row in 0..self.binding.m {
            for column in 0..self.binding.n {
                let address = output.address(row, column);
                bytes[address..address + 4].copy_from_slice(&self.output[row * self.binding.n + column].to_ne_bytes());
            }
        }
    }
}

enum Dispatch {
    Heuristic(Command),
    #[cfg(feature = "autotune")]
    Tuned {
        choice: tuning::Columns,
        command: Command,
    },
}

async fn suspend_once() {
    let mut suspended = false;
    poll_fn(|context| {
        if suspended {
            Poll::Ready(())
        } else {
            suspended = true;
            context.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await
}

// SAFETY: allocations have independent owned backing and report their actual
// alignment/extent. Transfers own all staging and resources, and complete their
// copies before returning; cancellation before the copy drops only owned state.
// Execution is synchronous with retained concrete buffers and checked traversal.
unsafe impl Backend for Example {
    const KEY: BackendKey = KEY;
    type Device = Device;
    type Buffer = Buffer;
    type Module = ();
    type Dispatch = Dispatch;

    fn init(arguments: &str) -> Result<Device> {
        diagnostics::update(|count| count.initializations += 1);
        ensure!(
            arguments.is_empty() || arguments == OPAQUE_ARGUMENTS,
            "unrecognized example arguments: {arguments:?}"
        );
        Ok(Device {
            _local: Rc::new(()),
            _arguments: String::from(arguments),
            #[cfg(feature = "autotune")]
            tuning: std::cell::OnceCell::new(),
        })
    }
    async fn allocate(_: Rc<Device>, spec: BufferSpec) -> Result<Buffer> {
        diagnostics::update(|count| count.allocations += 1);
        suspend_once().await;
        ensure!(
            spec.alignment() <= 16,
            "example backend supports alignment up to 16 bytes"
        );
        let count = spec
            .bytes()
            .checked_add(15)
            .ok_or_else(|| anyhow::anyhow!("padded allocation overflows"))?
            / 16;
        std::alloc::Layout::array::<Block>(count)?;
        let mut words = Vec::new();
        words.try_reserve_exact(count)?;
        words.resize(count, Block { _bytes: [0; 16] });
        Ok(Buffer {
            // Expose only the requested guarantee. Private over-alignment must
            // not hide a consumer that omitted its logical view's requirement.
            spec,
            words: RefCell::new(words),
        })
    }
    fn buffer_spec(buffer: &Buffer) -> BufferSpec {
        buffer.spec
    }

    async unsafe fn write(device: Rc<Device>, buffer: Rc<Buffer>, offset: usize, bytes: Vec<u8>) -> Result<()> {
        let _device = device;
        diagnostics::update(|count| count.writes += 1);
        suspend_once().await;
        let mut words = buffer.words.borrow_mut();
        Buffer::bytes_mut(&mut words)[offset..offset + bytes.len()].copy_from_slice(&bytes);
        Ok(())
    }
    async unsafe fn read(device: Rc<Device>, buffer: Rc<Buffer>, range: Range<usize>) -> Result<Vec<u8>> {
        let _device = device;
        diagnostics::update(|count| count.reads += 1);
        suspend_once().await;
        Ok(Buffer::bytes(&buffer.words.borrow())[range].to_vec())
    }
    async fn synchronize(device: Rc<Device>) -> Result<()> {
        let _device = device;
        suspend_once().await;
        Ok(())
    }
    fn supports(_: &Device, operation: &Operation<'_>) -> Result<bool> {
        Ok(match operation {
            Operation::Matmul(call) => {
                call.prepared.traversal().batch_dims.is_empty()
                    && call
                        .tensors
                        .iter()
                        .all(|tensor| matches!(tensor.format, Format::Dense(_)) && tensor.value_dtype == DType::F32)
                    && call.tensors[2].layout == call.prepared.output_layout()
            }
            _ => false,
        })
    }
    async unsafe fn prepare(
        device: &Rc<Device>,
        operation: &Operation<'_>,
        resources: &[TypedResource<Buffer>],
        _: Option<&Rc<()>>,
        options: PrepareOptions,
    ) -> Result<Dispatch> {
        diagnostics::update(|count| count.preparations += 1);
        suspend_once().await;
        let Operation::Matmul(call) = operation else {
            return Err(UnsupportedOperation {
                backend: KEY,
                operation: operation.name(),
            }
            .into());
        };
        let binding = Bindings::new(call, resources)?;
        #[cfg(feature = "autotune")]
        if let clumsy_kernels::TuningPolicy::Enabled(level) = options.tuning {
            let cache = device.tuning.get_or_init(tuning::cache);
            // SAFETY: preparation holds the complete invocation's input and
            // output grants, including any synchronous tuning trials.
            let (choice, command) = unsafe { tuning::prepare(cache, &binding, level)? };
            return Ok(Dispatch::Tuned { choice, command });
        }
        #[cfg(not(feature = "autotune"))]
        let _ = (device, options);
        Ok(Dispatch::Heuristic(Command::new(binding)?))
    }
    unsafe fn run(_: &Rc<Device>, dispatch: &mut Dispatch) -> Result<()> {
        diagnostics::update(|count| count.runs += 1);
        match dispatch {
            Dispatch::Heuristic(command) => {
                command.execute(1);
                Ok(())
            }
            #[cfg(feature = "autotune")]
            Dispatch::Tuned { choice, command } => {
                // SAFETY: preparation retained the selected concrete command;
                // the caller renews the original access grants for this run.
                unsafe { choice.run(&mut (), command) }
            }
        }
    }
}

#[clumsy_kernels::register_backend]
fn provider() -> DynamicDevice {
    diagnostics::update(|count| count.factories += 1);
    DynamicDevice::of::<Example>()
}
