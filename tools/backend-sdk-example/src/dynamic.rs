//! A second provider adds binary/kernel dispatch while reusing the example's
//! concrete storage and matmul implementation. Neither implementation depends
//! on Tensor or on a native GPU driver.
use super::{
    Buffer,
    Device,
    Dispatch,
    Example,
    diagnostics,
};
use anyhow::{
    Context as _,
    Result,
    ensure,
};
use clumsy_compute::{
    DType,
    ops::Binary,
};
use clumsy_kernels::{
    BackendKey,
    Module,
    Variant,
    backend::{
        Backend,
        BinaryOperation,
        BufferSpec,
        DynamicDevice,
        Format,
        KernelOperation,
        Operation,
        PrepareOptions,
        TypedResource,
        UnsupportedOperation,
    },
};
use std::{
    ops::Range,
    rc::Rc,
};

const KEY: BackendKey = BackendKey::new("example-dynamic");
const SCALE: &str = "example_scale";

struct Dynamic;
#[derive(Clone, Copy)]
struct Program {
    reject_load: bool,
}
enum Command {
    Matmul(Dispatch),
    Add(Add),
    Scale(Scale),
}

#[derive(Clone)]
struct Span {
    buffer: Rc<Buffer>,
    origin: usize,
}
impl Span {
    fn new(resource: &TypedResource<Buffer>, offset: usize, elements: usize) -> Result<Self> {
        ensure!(
            matches!(resource.spec.format(), Format::Dense(_)),
            "example entry requires dense resources with F32 value interpretation"
        );
        let bytes = offset
            .checked_add(elements)
            .and_then(|value| value.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("example span overflows"))?;
        ensure!(bytes <= resource.bytes, "example span exceeds resource view");
        let origin = resource
            .offset
            .checked_add(
                offset
                    .checked_mul(4)
                    .ok_or_else(|| anyhow::anyhow!("origin overflows"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("origin overflows"))?;
        Ok(Self {
            buffer: resource.buffer.clone(),
            origin,
        })
    }
    fn get(&self, bytes: &[u8], element: usize) -> f32 {
        let offset = self.origin + element * 4;
        f32::from_ne_bytes(bytes[offset..offset + 4].try_into().expect("bounded F32 span"))
    }
    fn store(&self, values: &[f32]) {
        let mut words = self.buffer.words.borrow_mut();
        let bytes = Buffer::bytes_mut(&mut words);
        for (index, value) in values.iter().enumerate() {
            let offset = self.origin + index * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
    }
}

struct Add {
    spans: [Span; 3],
    axes: Vec<[usize; 3]>,
    output: Vec<f32>,
}
impl Add {
    fn new(call: &BinaryOperation<'_>, resources: &[TypedResource<Buffer>]) -> Result<Self> {
        ensure!(resources.len() == 3, "Add requires three resources");
        let [lhs, rhs, output] = &call.tensors;
        let spans = [
            Span::new(&resources[0], lhs.logical_offset, lhs.layout.span_elements())?,
            Span::new(&resources[1], rhs.logical_offset, rhs.layout.span_elements())?,
            Span::new(&resources[2], output.logical_offset, output.layout.numel())?,
        ];
        let axes = call
            .prepared
            .traversal()
            .axes()
            .map(|[dim, left, right]| Ok([usize::try_from(dim)?, usize::try_from(left)?, usize::try_from(right)?]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            spans,
            axes,
            output: vec![0.; output.layout.numel()],
        })
    }
    fn run(&mut self) {
        let [lhs, rhs, output] = &self.spans;
        {
            let a = lhs.buffer.words.borrow();
            let b = rhs.buffer.words.borrow();
            for (linear, out) in self.output.iter_mut().enumerate() {
                let (mut index, mut left, mut right) = (linear, 0, 0);
                for &[dim, lhs_stride, rhs_stride] in self.axes.iter().rev() {
                    let coordinate = index % dim;
                    index /= dim;
                    left += coordinate * lhs_stride;
                    right += coordinate * rhs_stride;
                }
                *out = lhs.get(Buffer::bytes(&a), left) + rhs.get(Buffer::bytes(&b), right);
            }
        }
        output.store(&self.output);
    }
}

/// The layout of `example_scale`'s packet, which computes
/// `output[i] = input[i * stride] * factor` for `len` F32 values. A consumer
/// declares a `repr(C)` packet with these fields in this order; its two view
/// handles occupy the first two.
#[repr(C)]
struct ScalePacket {
    input: u64,
    output: u64,
    len: u64,
    stride: u64,
    factor: f32,
}

struct Scale {
    input: Span,
    output: Span,
    stride: usize,
    factor: f32,
    values: Vec<f32>,
}
impl Scale {
    fn new(call: &KernelOperation<'_>, resources: &[TypedResource<Buffer>]) -> Result<Self> {
        use core::mem::offset_of;
        let [input, output] = call.views else {
            anyhow::bail!("example_scale takes a source and an output view");
        };
        ensure!(
            (input.position as usize, output.position as usize)
                == (offset_of!(ScalePacket, input), offset_of!(ScalePacket, output))
                && call.packet.len() >= size_of::<ScalePacket>(),
            "example_scale packet does not have the documented layout"
        );
        let word = |at: usize| u64::from_le_bytes(*call.packet[at..].first_chunk().expect("checked packet size"));
        // A view field counts bytes from its resource's start.
        let elements = |at: usize| -> Result<usize> {
            let bytes = usize::try_from(word(at))?;
            ensure!(bytes.is_multiple_of(4), "example_scale views start on whole F32 values");
            Ok(bytes / 4)
        };
        let (input_offset, output_offset) = (elements(input.position as usize)?, elements(output.position as usize)?);
        let (input, output) = (
            resources.get(input.resource).context("scale input is not bound")?,
            resources.get(output.resource).context("scale output is not bound")?,
        );
        ensure!(input.access.reads(), "scale input must be readable");
        ensure!(output.access.writes(), "scale output must be writable");
        let len = usize::try_from(word(offset_of!(ScalePacket, len)))?;
        let stride = usize::try_from(word(offset_of!(ScalePacket, stride)))?;
        let factor = *call.packet[offset_of!(ScalePacket, factor)..]
            .first_chunk()
            .expect("checked packet size");
        let input_elements = if len == 0 {
            0
        } else {
            (len - 1)
                .checked_mul(stride)
                .and_then(|last| last.checked_add(1))
                .ok_or_else(|| anyhow::anyhow!("scale traversal overflows"))?
        };
        Ok(Self {
            input: Span::new(input, input_offset, input_elements)?,
            output: Span::new(output, output_offset, len)?,
            stride,
            factor: f32::from_le_bytes(factor),
            values: vec![0.; len],
        })
    }
    fn run(&mut self) {
        {
            let words = self.input.buffer.words.borrow();
            let bytes = Buffer::bytes(&words);
            for (index, value) in self.values.iter_mut().enumerate() {
                *value = self.input.get(bytes, index * self.stride) * self.factor;
            }
        }
        self.output.store(&self.values);
    }
}

// SAFETY: storage/transfers reuse Example's disjoint, aligned, owned backing.
// Commands retain bounded concrete spans and finish synchronously. Temporary
// output storage separates reads from writes, including declared aliases.
unsafe impl Backend for Dynamic {
    const KEY: BackendKey = KEY;
    type Device = Device;
    type Buffer = Buffer;
    type Module = Program;
    type Dispatch = Command;

    fn init(arguments: &str) -> Result<Device> {
        Example::init(arguments)
    }
    async fn allocate(device: Rc<Device>, spec: BufferSpec) -> Result<Buffer> {
        Example::allocate(device, spec).await
    }
    fn buffer_spec(buffer: &Buffer) -> BufferSpec {
        buffer.spec
    }
    async unsafe fn write(device: Rc<Device>, buffer: Rc<Buffer>, offset: usize, bytes: Vec<u8>) -> Result<()> {
        // SAFETY: the adapter supplies the same bounded exclusive access grant.
        unsafe { Example::write(device, buffer, offset, bytes).await }
    }
    async unsafe fn read(device: Rc<Device>, buffer: Rc<Buffer>, range: Range<usize>) -> Result<Vec<u8>> {
        // SAFETY: the adapter supplies the same bounded initialized read grant.
        unsafe { Example::read(device, buffer, range).await }
    }
    async fn synchronize(device: Rc<Device>) -> Result<()> {
        Example::synchronize(device).await
    }
    fn supports(device: &Device, operation: &Operation<'_>) -> Result<bool> {
        Ok(match operation {
            Operation::Binary(call) => {
                call.operation == Binary::Add
                    && call.parameters.is_empty()
                    && call
                        .tensors
                        .iter()
                        .all(|tensor| matches!(tensor.format, Format::Dense(_)) && tensor.value_dtype == DType::F32)
                    && call.tensors[2].layout == call.prepared.output_layout()
            }
            Operation::Matmul(call) => {
                if call
                    .tensors
                    .iter()
                    .any(|tensor| matches!(tensor.format, Format::Encoded(_)))
                {
                    diagnostics::update(|count| count.encoded_matmul_admissions += 1);
                }
                Example::supports(device, operation)?
            }
            Operation::Kernel(call) => call.entry == SCALE,
        })
    }
    fn load_module(
        device: Rc<Device>,
        _: &Module,
        variant: &Variant,
    ) -> impl std::future::Future<Output = Result<Program>> + 'static {
        let program = variant
            .get_artifact::<Program>()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("example module has no program artifact"));
        async move {
            let _device = device;
            diagnostics::update(|count| count.module_loads += 1);
            super::suspend_once().await;
            let program = program?;
            ensure!(!program.reject_load, "example program loader rejected its artifact");
            Ok(program)
        }
    }
    async unsafe fn prepare(
        device: &Rc<Device>,
        operation: &Operation<'_>,
        resources: &[TypedResource<Buffer>],
        module: Option<&Rc<Program>>,
        options: PrepareOptions,
    ) -> Result<Command> {
        super::suspend_once().await;
        match operation {
            Operation::Matmul(_) => {
                // SAFETY: semantic metadata and all resource grants are forwarded
                // unchanged, including any trials performed during preparation.
                Ok(Command::Matmul(unsafe {
                    Example::prepare(device, operation, resources, None, options).await?
                }))
            }
            Operation::Binary(call) if Self::supports(device, operation)? => {
                diagnostics::update(|count| count.preparations += 1);
                Ok(Command::Add(Add::new(call, resources)?))
            }
            Operation::Kernel(call) if call.entry == SCALE => {
                ensure!(module.is_some(), "example_scale requires its module");
                diagnostics::update(|count| count.preparations += 1);
                Ok(Command::Scale(Scale::new(call, resources)?))
            }
            _ => Err(UnsupportedOperation {
                backend: KEY,
                operation: operation.name(),
            }
            .into()),
        }
    }
    unsafe fn run(device: &Rc<Device>, dispatch: &mut Command) -> Result<()> {
        match dispatch {
            Command::Matmul(command) => {
                // SAFETY: the caller renews the retained semantic command's
                // input/output access grants for this complete execution.
                unsafe { Example::run(device, command) }
            }
            Command::Add(command) => {
                diagnostics::update(|count| count.runs += 1);
                command.run();
                Ok(())
            }
            Command::Scale(command) => {
                diagnostics::update(|count| count.runs += 1);
                command.run();
                Ok(())
            }
        }
    }
}

#[clumsy_kernels::register_backend]
fn provider() -> DynamicDevice {
    diagnostics::update(|count| count.factories += 1);
    DynamicDevice::of::<Dynamic>()
}

#[clumsy_kernels::module(default)]
fn custom_module() -> Module {
    Module::new("example-custom").with_variant(Variant::new(KEY).with_artifact(Program { reject_load: false }))
}

#[clumsy_kernels::module(default)]
fn rejected_module() -> Module {
    Module::new("example-rejected").with_variant(Variant::new(KEY).with_artifact(Program { reject_load: true }))
}
