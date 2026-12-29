//! Semantic dispatch binds guarded resources before any native address packet.
use crate::operation::kernel::{
    Input,
    Kernel,
    Output,
};
use crate::{
    BF16,
    DType,
    DynLayout,
    F8E4M3FN,
    F8E5M2,
    F16,
    Gemm,
    GemmMode,
    Result,
    StorageFormat,
    Tensor,
    TensorElement,
    device::DynamicDevice,
    storage::{
        Allocation,
        DynamicAllocation,
        dynamic_format,
    },
};
use clumsy_compute::{
    Scalar,
    element::packet::Axes,
    ops::{
        self,
        Binary,
        BinaryOp,
        NumericalPolicy,
    },
};
use clumsy_kernels::{
    backend::{
        Access,
        BinaryOperation,
        Initialization,
        KernelPacket,
        MatmulOperation,
        Operation,
        PrepareOptions,
        TensorSpec,
        UnsupportedOperation,
        Value,
    },
    binary,
    nn::{
        PreparedMatmul,
        arguments::InlineMatmulArgs,
        matmul::alu::{
            InlineMatmulKernel,
            admit_inline,
            clumsy_gemv_bf16_f32_inline,
        },
        matmul::cooperative::clumsy_matmul_bf16_f32_coop_inline,
    },
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

/// Only DATA copy takes external axes through a shader binding. For a
/// pointwise entry whose inline packet is too small, pack the *broadcast*
/// views on their owner and run the ordinary contiguous entry.
async fn pack(input: &Tensor, dims: &[usize]) -> Result<Tensor> {
    crate::data::packed(&input.broadcast_unrecorded(dims)?).await
}

fn offer_pack(device: &DynamicDevice, input: &Tensor, dims: &[usize]) -> Result<Tensor> {
    let view = input.broadcast_unrecorded(dims)?;
    crate::data::packing_offered(device, &view)?;
    Ok(view)
}

/// The catalogue module that holds the unary family's entries.
const UNARY: clumsy_kernels::Module = clumsy_kernels::Module::registered("unary");

/// A built-in unary operation on a dynamic device: its family entry, launched
/// with the packet the native devices bind.
pub(super) trait Unary<T: TensorElement>: ops::UnaryOp<T> {
    /// A fresh allocation that holds the operation's output once the future
    /// completes. The caller keeps `source` readable until then.
    fn execute<'a>(
        &'a self,
        input: &'a Tensor,
        source: &'a Allocation,
        prepared: &'a clumsy_kernels::unary::Prepared,
    ) -> Result<LocalBoxFuture<'a, Result<Allocation>>>;
}
impl<T: TensorElement, Op: ops::UnaryOp<T> + 'static> Unary<T> for Op {
    default fn execute<'a>(
        &'a self,
        input: &'a Tensor,
        _: &'a Allocation,
        _: &'a clumsy_kernels::unary::Prepared,
    ) -> Result<LocalBoxFuture<'a, Result<Allocation>>> {
        Err(match input.device() {
            crate::DeviceRef::Dynamic(device) => unsupported(device, core::any::type_name::<Op>()),
            _ => crate::TensorError::BackendMismatch.into(),
        })
    }
}
impl<T, Op> Unary<T> for Op
where
    T: TensorElement,
    Op: ops::UnaryOp<T, Output = T> + clumsy_kernels::unary::UnaryKernel<T> + 'static,
{
    #[allow(clippy::await_holding_refcell_ref)] // Keep the packed input readable through submission.
    fn execute<'a>(
        &'a self,
        input: &'a Tensor,
        source: &'a Allocation,
        prepared: &'a clumsy_kernels::unary::Prepared,
    ) -> Result<LocalBoxFuture<'a, Result<Allocation>>> {
        let crate::DeviceRef::Dynamic(device) = input.device() else {
            return Err(crate::TensorError::BackendMismatch.into());
        };
        Ok(async move {
            let layout = prepared.output_layout();
            super::family::output_bytes(layout.numel(), size_of::<T>())?;
            let owner = crate::Device::Dynamic(device.clone());
            let (packed, read, flat);
            let (input, source, prepared) = if prepared.metadata().is_empty() {
                (input, source, prepared)
            } else {
                packed = crate::data::packed(input).await?;
                read = packed.storage().read()?;
                flat = clumsy_kernels::unary::prepare(layout)?;
                (&packed, &*read, &flat)
            };
            // Contiguity is a fact of the layout, so null addresses select the entry.
            let bound = prepared.bind(core::ptr::null::<T>(), core::ptr::null_mut::<T>(), self.parameter());
            let entry = bound.kernel(self);
            let destination = crate::ValueSpec {
                layout: layout.clone(),
                offset: 0,
                format: StorageFormat::Dense(T::DTYPE),
                dtype: T::DTYPE,
                owner: owner.clone(),
            };
            // SAFETY: the caller holds the input's read grant and the output is
            // fresh. The packet is the one the native devices bind from the
            // same Prepared, for the entry it selects, which writes every value.
            let mut output = unsafe {
                crate::operation::kernel::Kernel::new(&owner, &UNARY, &entry)
                    .built_in_fresh(device, &[input], &[source], &[destination], |inputs, outputs, _| {
                        Ok(prepared.bind(inputs[0].dense::<T>()?, outputs[0].dense::<T>()?, self.parameter()))
                    })
                    .await?
            };
            output
                .pop()
                .ok_or_else(|| anyhow::anyhow!("a unary launch returns its one output"))
        }
        .boxed_local())
    }
}

pub(crate) fn tensor_spec(value: &Tensor) -> TensorSpec<'_> {
    TensorSpec {
        format: dynamic_format(value.storage().format()),
        value_dtype: value.dtype(),
        layout: value.layout(),
        logical_offset: value.start_offset(),
    }
}

pub(crate) fn output_spec(dtype: DType, layout: &DynLayout) -> TensorSpec<'_> {
    TensorSpec {
        format: dynamic_format(StorageFormat::Dense(dtype)),
        value_dtype: dtype,
        layout,
        logical_offset: 0,
    }
}

pub(crate) fn unsupported(device: &DynamicDevice, operation: &'static str) -> anyhow::Error {
    UnsupportedOperation {
        backend: device.erased().backend(),
        operation,
    }
    .into()
}

fn admit(device: &DynamicDevice, operation: &Operation<'_>) -> Result<()> {
    if device.erased().supports(operation)? {
        Ok(())
    } else {
        Err(unsupported(device, operation.name()))
    }
}

/// Ask about a required launch whose fresh output of `T` does not exist yet.
/// The packet carries byte offsets; `resources` is in packet field order.
/// Actual allocations and binding ranges are still checked at submission.
pub(crate) fn planned_kernel<T: TensorElement, A: clumsy_compute::shader_arg::ShaderArg>(
    device: &DynamicDevice,
    module: &clumsy_kernels::Module,
    entry: clumsy_compute::TypedKernel<A, impl Sized>,
    args: A,
    resources: &[usize],
    elements: usize,
) -> Result<()> {
    let refusal = || unsupported(device, entry.name());
    let (Some(_), Some(admission)) = (entry.shader_form(), entry.admission()) else {
        return Err(refusal());
    };
    let work = admission(&args).map_err(|_| refusal())?;
    let bytes = T::DTYPE.storage_bytes(elements).ok_or_else(refusal)?;
    let packet = KernelPacket::new(&args, resources)?;
    admit(device, &packet.requirement(module, entry.name(), work, bytes))
}

/// The catalogue module that holds the binary family's entries.
const BINARY: clumsy_kernels::Module = clumsy_kernels::Module::registered("binary");

/// Only recognized built-in types have a declared parameter codec. A custom
/// BinaryOp identity does not authorize discarding its instance configuration.
struct BinaryConfig {
    operation: Binary,
    parameters: [Value; 2],
    parameter_count: usize,
}
impl BinaryConfig {
    /// The semantic form of `op`; none for an operation outside the built-in set.
    fn new<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R> + 'static>(op: &Op) -> Option<Self> {
        let operation = Op::OP?;
        let concrete = op as &dyn core::any::Any;
        let mut parameters = [Value::U32(0); 2];
        let mut parameter_count = 0;
        macro_rules! recognized {
            ($($kind:ident),+ $(,)?) => {
                match operation {
                    $(Binary::$kind => concrete.is::<ops::$kind>(),)+
                    Binary::Div => {
                        if let Some(op) = concrete.downcast_ref::<ops::Div>() {
                            parameters = [Value::U32(op.0 as u32), Value::U32(op.1 as u32)];
                            parameter_count = 2;
                            true
                        } else {
                            false
                        }
                    }
                }
            };
        }
        let known = recognized!(
            Add,
            Sub,
            Mul,
            BitAnd,
            BitOr,
            BitXor,
            Shl,
            Shr,
            Powf,
            Powi,
            Maximum,
            Minimum,
            Equal,
            NotEqual,
            Less,
            LessEqual,
            Greater,
            GreaterEqual,
        );
        known.then_some(Self {
            operation,
            parameters,
            parameter_count,
        })
    }

    fn operation<'a>(
        &'a self,
        lhs: &'a Tensor,
        rhs: &'a Tensor,
        prepared: &'a binary::Prepared,
        dtype: DType,
    ) -> Operation<'a> {
        Operation::Binary(BinaryOperation {
            operation: self.operation,
            parameters: &self.parameters[..self.parameter_count],
            prepared,
            tensors: [
                tensor_spec(lhs),
                tensor_spec(rhs),
                output_spec(dtype, prepared.output_layout()),
            ],
        })
    }
}

/// The provider's own implementation of the operation, when it declares one
/// for these values. The question needs no allocation, so it is asked before
/// an operand moves to the device.
fn semantic<T, R, Op>(
    op: &Op,
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &binary::Prepared,
) -> Result<Option<BinaryConfig>>
where
    T: TensorElement,
    R: TensorElement,
    Op: BinaryOp<T, R> + 'static,
    Op::Output: TensorElement,
{
    let Some(config) = BinaryConfig::new::<T, R, Op>(op) else {
        return Ok(None);
    };
    let declared = device
        .erased()
        .supports(&config.operation(lhs, rhs, prepared, Op::Output::DTYPE))?;
    Ok(declared.then_some(config))
}

/// The provider's semantic operation, into a fresh allocation.
async fn semantic_binary<T, R, Op>(
    config: BinaryConfig,
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    a: &Allocation,
    b: &Allocation,
    prepared: &binary::Prepared,
) -> Result<Allocation>
where
    T: TensorElement,
    R: TensorElement,
    Op: BinaryOp<T, R> + 'static,
    Op::Output: TensorElement,
{
    let (Allocation::Dynamic(a), Allocation::Dynamic(b)) = (a, b) else {
        return Err(crate::TensorError::BackendMismatch.into());
    };
    let operation = config.operation(lhs, rhs, prepared, Op::Output::DTYPE);
    let bytes = super::family::output_bytes(prepared.output_layout().numel(), size_of::<Op::Output>())?;
    let output = DynamicAllocation::new(StorageFormat::Dense(Op::Output::DTYPE), bytes, device).await?;
    // SAFETY: the caller retains both input storage read guards. The output is
    // fresh and disjoint, and Prepared describes these checked Tensor layouts.
    unsafe { submit(device, operation, a, b, &output).await? };
    Ok(Allocation::Dynamic(output))
}

/// A binary operation on a dynamic device: the provider's semantic operation
/// where it declares one for the values, otherwise the operation's family
/// entry, launched with the packet the native devices bind.
pub(super) trait BinaryEntry<T: TensorElement, R: TensorElement>: BinaryOp<T, R>
where
    Self::Output: TensorElement,
{
    /// Whether the device takes the operation for these values. Asked before
    /// an operand moves to the device: nothing is allocated or launched.
    fn preflight(
        &self,
        name: &'static str,
        device: &DynamicDevice,
        lhs: &Tensor,
        rhs: &Tensor,
        prepared: &binary::Prepared,
    ) -> Result<()>;

    /// A fresh allocation that holds the operation's output once the future
    /// completes. The caller keeps both sources readable until then.
    fn execute<'a>(
        &'a self,
        name: &'static str,
        lhs: &'a Tensor,
        rhs: &'a Tensor,
        a: &'a Allocation,
        b: &'a Allocation,
        prepared: &'a binary::Prepared,
    ) -> Result<LocalBoxFuture<'a, Result<Allocation>>>;
}
/// An operation without a family entry runs only as a semantic operation.
impl<T: TensorElement, R: TensorElement, Op: BinaryOp<T, R> + 'static> BinaryEntry<T, R> for Op
where
    Op::Output: TensorElement,
{
    default fn preflight(
        &self,
        name: &'static str,
        device: &DynamicDevice,
        lhs: &Tensor,
        rhs: &Tensor,
        prepared: &binary::Prepared,
    ) -> Result<()> {
        semantic::<T, R, Op>(self, device, lhs, rhs, prepared)?
            .map(drop)
            .ok_or_else(|| unsupported(device, name))
    }
    default fn execute<'a>(
        &'a self,
        name: &'static str,
        lhs: &'a Tensor,
        rhs: &'a Tensor,
        a: &'a Allocation,
        b: &'a Allocation,
        prepared: &'a binary::Prepared,
    ) -> Result<LocalBoxFuture<'a, Result<Allocation>>> {
        let crate::DeviceRef::Dynamic(device) = lhs.device() else {
            return Err(crate::TensorError::BackendMismatch.into());
        };
        let config =
            semantic::<T, R, Op>(self, device, lhs, rhs, prepared)?.ok_or_else(|| unsupported(device, name))?;
        Ok(semantic_binary::<T, R, Op>(config, device, lhs, rhs, a, b, prepared).boxed_local())
    }
}

/// The layout after packing, if the two-input packet needs external axes.
fn packed_binary(prepared: &binary::Prepared) -> Result<Option<binary::Prepared>> {
    let output = prepared.output_layout();
    Ok((!prepared.metadata().is_empty())
        .then(|| binary::prepare(output, output))
        .transpose()?)
}

/// The family entry for the prepared layouts: the contiguous one, or the one
/// that indexes through the packet's inline axes with a grid-stride loop,
/// which a capped dispatch grid still covers. Broadcast axes arrive there with
/// stride zero. Contiguity and the axes are facts of the layouts, so null
/// addresses select the entry.
fn binary_entry<T, R, Op>(
    op: &Op,
    device: &DynamicDevice,
    prepared: &binary::Prepared,
) -> Result<clumsy_compute::TypedKernel<binary::BinaryArgs<T, Op::Output, Op, R>, clumsy_compute::raw_tensor::MapWork>>
where
    T: TensorElement,
    R: TensorElement,
    Op: binary::BinaryKernel<T, R>,
{
    let bound = prepared
        .bind(
            core::ptr::null::<T>(),
            core::ptr::null::<R>(),
            core::ptr::null_mut::<Op::Output>(),
        )
        .with_parameter(*op);
    if bound.is_contiguous() {
        Ok(Op::KERNELS[0])
    } else if !bound.is_indirect() && bound.is_inline_strided() {
        Ok(Op::INLINE_GRID_STRIDE1)
    } else {
        Err(unsupported(
            device,
            "binary operation on layouts its packet cannot carry inline with 32-bit extents and strides",
        ))
    }
}
/// The fresh output of a binary launch.
fn binary_destination<U: TensorElement>(owner: &crate::Device, prepared: &binary::Prepared) -> crate::ValueSpec {
    crate::ValueSpec {
        layout: prepared.output_layout().clone(),
        offset: 0,
        format: StorageFormat::Dense(U::DTYPE),
        dtype: U::DTYPE,
        owner: owner.clone(),
    }
}
impl<T, R, Op> BinaryEntry<T, R> for Op
where
    T: TensorElement,
    R: TensorElement,
    Op: BinaryOp<T, R> + binary::BinaryKernel<T, R> + 'static,
    Op::Output: TensorElement,
{
    fn preflight(
        &self,
        _: &'static str,
        device: &DynamicDevice,
        lhs: &Tensor,
        rhs: &Tensor,
        prepared: &binary::Prepared,
    ) -> Result<()> {
        if semantic::<T, R, Op>(self, device, lhs, rhs, prepared)?.is_some() {
            return Ok(());
        }
        let flat = packed_binary(prepared)?;
        let prepared = flat.as_ref().unwrap_or(prepared);
        let entry = binary_entry::<T, R, Op>(self, device, prepared)?;
        let owner = crate::Device::Dynamic(device.clone());
        let destination = binary_destination::<Op::Output>(&owner, prepared);
        let views;
        let inputs = if flat.is_some() {
            let dims: Vec<_> = prepared.output_layout().dims().collect();
            views = [offer_pack(device, lhs, &dims)?, offer_pack(device, rhs, &dims)?];
            views.each_ref()
        } else {
            [lhs, rhs]
        };
        crate::operation::kernel::Kernel::new(&owner, &BINARY, &entry).offered_fresh(
            device,
            &inputs,
            &[destination],
            |inputs, outputs, _| {
                Ok(prepared
                    .bind(
                        inputs[0].after_packing::<T>(flat.is_some())?,
                        inputs[1].after_packing::<R>(flat.is_some())?,
                        outputs[0].dense::<Op::Output>()?,
                    )
                    .with_parameter(*self))
            },
        )
    }
    #[allow(clippy::await_holding_refcell_ref)] // Hold packed buffers until the launch is submitted.
    fn execute<'a>(
        &'a self,
        _: &'static str,
        lhs: &'a Tensor,
        rhs: &'a Tensor,
        a: &'a Allocation,
        b: &'a Allocation,
        prepared: &'a binary::Prepared,
    ) -> Result<LocalBoxFuture<'a, Result<Allocation>>> {
        let crate::DeviceRef::Dynamic(device) = lhs.device() else {
            return Err(crate::TensorError::BackendMismatch.into());
        };
        if let Some(config) = semantic::<T, R, Op>(self, device, lhs, rhs, prepared)? {
            return Ok(semantic_binary::<T, R, Op>(config, device, lhs, rhs, a, b, prepared).boxed_local());
        }
        let flat = packed_binary(prepared)?;
        Ok(async move {
            let (left, right, left_read, right_read);
            let (lhs, rhs, a, b, prepared) = if let Some(flat) = &flat {
                let dims: Vec<_> = flat.output_layout().dims().collect();
                left = pack(lhs, &dims).await?;
                right = pack(rhs, &dims).await?;
                left_read = left.storage().read()?;
                right_read = right.storage().read()?;
                (&left, &right, &*left_read, &*right_read, flat)
            } else {
                (lhs, rhs, a, b, prepared)
            };
            let entry = binary_entry::<T, R, Op>(self, device, prepared)?;
            let owner = crate::Device::Dynamic(device.clone());
            let destination = binary_destination::<Op::Output>(&owner, prepared);
            // SAFETY: the caller holds both inputs' read grants and the output
            // is fresh. The packet is the one the native devices bind from the
            // same Prepared, for the entry its layouts select, which writes
            // every value.
            let mut output = unsafe {
                crate::operation::kernel::Kernel::new(&owner, &BINARY, &entry)
                    .built_in_fresh(device, &[lhs, rhs], &[a, b], &[destination], |inputs, outputs, _| {
                        Ok(prepared
                            .bind(
                                inputs[0].dense::<T>()?,
                                inputs[1].dense::<R>()?,
                                outputs[0].dense::<Op::Output>()?,
                            )
                            .with_parameter(*self))
                    })
                    .await?
            };
            output
                .pop()
                .ok_or_else(|| anyhow::anyhow!("a binary launch returns its one output"))
        }
        .boxed_local())
    }
}

/// The catalogue module that holds the ternary family's entries.
const TERNARY: clumsy_kernels::Module = clumsy_kernels::Module::registered("ternary");

/// External axes require packing all three inputs into the output shape
/// before passing them to the contiguous entry.
pub(crate) struct TernaryPlan<A> {
    pub entry: clumsy_compute::TypedKernel<A>,
    pub inline: Option<Axes<6>>,
    pub pack: bool,
}
pub(crate) fn ternary_entry<A>(
    layout: &DynLayout,
    axes: &[u64],
    contiguous: clumsy_compute::TypedKernel<A>,
    inline: clumsy_compute::TypedKernel<A>,
) -> TernaryPlan<A> {
    let mut plan = TernaryPlan {
        entry: contiguous,
        inline: None,
        pack: false,
    };
    if !axes.is_empty() {
        match Axes::<6>::try_prepared::<3>(axes, layout.rank(), layout.numel()) {
            Some(prepared) if prepared.is_contiguous() => {}
            Some(prepared) if prepared.has_narrow_dividers() => {
                plan.entry = inline;
                plan.inline = Some(prepared);
            }
            _ => plan.pack = true,
        }
    }
    plan
}
/// The fresh output of a three-input family launch.
fn ternary_destination<U: TensorElement>(owner: &crate::Device, layout: &DynLayout) -> crate::ValueSpec {
    crate::ValueSpec {
        layout: layout.clone(),
        offset: 0,
        format: StorageFormat::Dense(U::DTYPE),
        dtype: U::DTYPE,
        owner: owner.clone(),
    }
}
/// Whether the device takes a three-input family launch for these values.
/// Asked before an operand moves to the device: nothing is allocated or
/// launched.
pub(crate) fn ternary_preflight<A, U: TensorElement>(
    device: &DynamicDevice,
    inputs: &[&Tensor; 3],
    layout: &DynLayout,
    plan: &TernaryPlan<A>,
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>]) -> Result<A>,
) -> Result<()> {
    let owner = crate::Device::Dynamic(device.clone());
    let destination = ternary_destination::<U>(&owner, layout);
    let _reads = [
        inputs[0].storage().read()?,
        inputs[1].storage().read()?,
        inputs[2].storage().read()?,
    ];
    let views;
    let inputs = if plan.pack {
        let dims: Vec<_> = layout.dims().collect();
        views = [
            offer_pack(device, inputs[0], &dims)?,
            offer_pack(device, inputs[1], &dims)?,
            offer_pack(device, inputs[2], &dims)?,
        ];
        views.each_ref()
    } else {
        *inputs
    };
    Kernel::new(&owner, &TERNARY, &plan.entry).offered_fresh(device, &inputs, &[destination], |inputs, outputs, _| {
        bind(inputs, outputs)
    })
}
/// A fresh allocation that holds a three-input family launch's output of
/// `layout`. The future owns the inputs' read grants, which exclude aliased
/// writes while the device packs, prepares and submits.
///
/// # Safety
/// `plan.entry` writes every value of the output, from the packet `bind` builds for
/// the inputs' validated layouts.
#[allow(clippy::await_holding_refcell_ref)]
pub(crate) async unsafe fn ternary<A, U: TensorElement>(
    device: &DynamicDevice,
    inputs: &[&Tensor; 3],
    layout: &DynLayout,
    plan: &TernaryPlan<A>,
    bind: impl FnOnce(&[Input<'_>], &[Output<'_>]) -> Result<A>,
) -> Result<Allocation> {
    let owner = crate::Device::Dynamic(device.clone());
    let destination = ternary_destination::<U>(&owner, layout);
    let original = [
        inputs[0].storage().read()?,
        inputs[1].storage().read()?,
        inputs[2].storage().read()?,
    ];
    let packed;
    let packed_reads;
    let (inputs, reads) = if plan.pack {
        let dims: Vec<_> = layout.dims().collect();
        packed = [
            pack(inputs[0], &dims).await?,
            pack(inputs[1], &dims).await?,
            pack(inputs[2], &dims).await?,
        ];
        packed_reads = [
            packed[0].storage().read()?,
            packed[1].storage().read()?,
            packed[2].storage().read()?,
        ];
        (packed.each_ref(), &packed_reads)
    } else {
        (*inputs, &original)
    };
    // SAFETY: the read grants are held above and the output is fresh; the
    // caller vouches for the entry and its packet.
    let mut output = unsafe {
        Kernel::new(&owner, &TERNARY, &plan.entry)
            .built_in_fresh(
                device,
                &inputs,
                &[&reads[0], &reads[1], &reads[2]],
                &[destination],
                |inputs, outputs, _| bind(inputs, outputs),
            )
            .await?
    };
    output
        .pop()
        .ok_or_else(|| anyhow::anyhow!("a ternary launch returns its one output"))
}

fn matmul_operation<'a>(
    lhs: TensorSpec<'a>,
    rhs: TensorSpec<'a>,
    prepared: &'a PreparedMatmul,
    policy: Gemm,
) -> Operation<'a> {
    Operation::Matmul(MatmulOperation {
        policy,
        prepared,
        tensors: [lhs, rhs, output_spec(lhs.value_dtype, prepared.output_layout())],
    })
}

/// The catalogue module that holds the nn family's entries.
const NN: clumsy_kernels::Module = clumsy_kernels::Module::registered("nn");

type InlineEntry<T> = clumsy_compute::TypedKernel<InlineMatmulArgs<T>>;
enum FamilyMatmul {
    BF16(InlineEntry<BF16>),
    F8E4M3FN(InlineEntry<F8E4M3FN>),
    F8E5M2(InlineEntry<F8E5M2>),
    F16(InlineEntry<F16>),
    F32(InlineEntry<f32>),
}

/// Check the same typed packet for dense operands and the values a decode
/// will produce. Extents are limited in bytes, not in elements.
fn inline_matmul(
    device: &DynamicDevice,
    dtype: DType,
    prepared: &PreparedMatmul,
    policy: Gemm,
    tracked: bool,
) -> Result<FamilyMatmul> {
    fn entry<T: InlineMatmulKernel>(
        device: &DynamicDevice,
        prepared: &PreparedMatmul,
        tracked: bool,
    ) -> Result<InlineEntry<T>> {
        let refusal = || unsupported(device, NO_FAMILY_MATMUL);
        let args = prepared
            .bind_inline::<T>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
            .ok_or_else(refusal)?;
        if !prepared.output_layout().is_empty() {
            admit_inline(&args).map_err(|_| refusal())?;
        } else if tracked {
            // No launch will check the entry. A provider that declined the
            // semantic product still needs a family route to record it.
            let packet = KernelPacket::new(&args, &[0, 1, 2])?;
            admit(device, &packet.operation(Some(&NN), T::INLINE.name(), 0))?;
        }
        Ok(T::INLINE)
    }
    // TF32 is permission, not a requirement. An F16 accumulator, on the
    // other hand, cannot be replaced by one of these F32 entries.
    match (policy.mode(dtype), dtype) {
        (Some(GemmMode::F32 | GemmMode::Tf32), _) => entry(device, prepared, tracked).map(FamilyMatmul::F32),
        (Some(GemmMode::BF16F32), _) => entry(device, prepared, tracked).map(FamilyMatmul::BF16),
        (Some(GemmMode::F16F32), _) => entry(device, prepared, tracked).map(FamilyMatmul::F16),
        (Some(GemmMode::FP8F32), DType::F8E4M3FN) => entry(device, prepared, tracked).map(FamilyMatmul::F8E4M3FN),
        (Some(GemmMode::FP8F32), DType::F8E5M2) => entry(device, prepared, tracked).map(FamilyMatmul::F8E5M2),
        _ => Err(unsupported(device, NO_FAMILY_MATMUL)),
    }
}

/// The caller decodes encoded weights before binding a family entry.
fn family_matmul(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    policy: Gemm,
) -> Result<(FamilyMatmul, Option<PreparedMatmul>)> {
    if lhs.quantization().is_some() || rhs.quantization().is_some() || lhs.dtype() != rhs.dtype() {
        return Err(unsupported(device, NO_FAMILY_MATMUL));
    }
    let tracked = crate::autograd::recording() && (lhs.requires_grad() || rhs.requires_grad());
    // A stepped batch can have too many independent strides for the packet.
    // Pack the original views, not their broadcast expansion. Alternating
    // broadcasts that still do not fit have no such route.
    let packed = if prepared
        .bind_inline::<u8>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut())
        .is_none()
        && (!lhs.layout().is_contiguous() || !rhs.layout().is_contiguous())
    {
        let layout = |value: &Tensor| {
            if value.layout().is_contiguous() {
                Ok(value.layout().clone())
            } else {
                DynLayout::contiguous(value.layout())
            }
        };
        Some(PreparedMatmul::new(&layout(lhs)?, &layout(rhs)?)?)
    } else {
        None
    };
    let route = inline_matmul(
        device,
        lhs.dtype(),
        packed.as_ref().unwrap_or(prepared),
        policy,
        tracked,
    )?;
    if packed.is_some() {
        crate::data::packing_offered(device, lhs)?;
        crate::data::packing_offered(device, rhs)?;
    }
    if tracked {
        crate::nn::matmul_gradients_offered(device, lhs, rhs, prepared.output_layout())?;
    }
    Ok((route, packed))
}

/// The refusal of a product that neither the provider nor the family entry
/// computes.
const NO_FAMILY_MATMUL: &str = "matrix product outside the inline packet's precision, extent, stride or batch limits";

/// Whether this device multiplies dense operands of `dtype` in these layouts,
/// the left one from `origin`, asked before either operand exists there:
/// through its provider, or through the family entry [`family_matmul`] takes.
pub(crate) fn dense_matmul_offered(
    device: &DynamicDevice,
    dtype: DType,
    lhs: &DynLayout,
    origin: usize,
    rhs: &DynLayout,
) -> Result<()> {
    let prepared = PreparedMatmul::new(lhs, rhs)?;
    let spec = |layout, logical_offset| TensorSpec {
        format: dynamic_format(StorageFormat::Dense(dtype)),
        value_dtype: dtype,
        layout,
        logical_offset,
    };
    let operation = matmul_operation(spec(lhs, origin), spec(rhs, 0), &prepared, Gemm::default());
    if device.erased().supports(&operation)? {
        return Ok(());
    }
    inline_matmul(device, dtype, &prepared, Gemm::default(), false).map(drop)
}

/// The fresh, possibly broadcast result of an F32 adjoint contraction.
pub(crate) fn adjoint_product(device: &DynamicDevice, lhs: TensorSpec<'_>, rhs: TensorSpec<'_>) -> Result<DynLayout> {
    let prepared = PreparedMatmul::new(lhs.layout, rhs.layout)?;
    let operation = matmul_operation(lhs, rhs, &prepared, Gemm::default());
    if !device.erased().supports(&operation)? {
        let origin = |value: TensorSpec<'_>| core::ptr::null::<f32>().wrapping_add(value.logical_offset);
        let args = prepared
            .bind_inline(origin(lhs), origin(rhs), core::ptr::null_mut())
            .ok_or_else(|| unsupported(device, NO_FAMILY_MATMUL))?;
        let elements = prepared.output_layout().numel();
        if elements != 0 {
            planned_kernel::<f32, _>(device, &NN, f32::INLINE, args, &[0, 1, 2], elements)?;
        }
    }
    Ok(prepared.into_output_layout())
}

/// The refusal of a format whose decoders this build leaves out. The CPU of
/// the same build lacks them too, so [`last_resort`] leaves it standing.
pub(crate) const NO_DECODER: &str = "dequantize of a format that has no registered decoder";

/// A refused operation, computed by the CPU instead: the last resort of a
/// device that has no way to run it. Only a capability refusal qualifies, and
/// only while the calling thread permits implicit transfers
/// ([`crate::transfer::set_auto_transfer`]), since every input moves to the CPU
/// and the result moves back to `device`. A tracked input keeps the refusal:
/// its backward would run where its forward did. So do compositions scoped
/// by [`super::without_cpu_fallback`], a capture session in which no value
/// changes owner, and a refusal the CPU shares. The first use for each
/// refusal is logged as a warning.
pub(crate) async fn last_resort<const N: usize>(
    device: &DynamicDevice,
    refusal: anyhow::Error,
    inputs: [&Tensor; N],
    run: impl core::ops::AsyncFnOnce([Tensor; N]) -> Result<Tensor>,
) -> Result<Tensor> {
    last_resort_of(device, refusal, &inputs, async |moved: Vec<Tensor>| {
        let moved: [Tensor; N] = moved
            .try_into()
            .map_err(|_| anyhow::anyhow!("each input moves to the CPU once"))?;
        run(moved).await
    })
    .await
}

/// [`last_resort`] for an operation whose number of inputs is known only at
/// run time.
///
/// The whole future is erased. It runs only after a refusal, and its retry
/// re-enters the refused operation: every operation that can decline then
/// holds one pointer instead of both transfers and its own future again.
pub(crate) fn last_resort_of<'a>(
    device: &'a DynamicDevice,
    refusal: anyhow::Error,
    inputs: impl crate::operation::shape::TensorSlice + 'a,
    run: impl core::ops::AsyncFnOnce(Vec<Tensor>) -> Result<Tensor> + 'a,
) -> LocalBoxFuture<'a, Result<Tensor>> {
    async move {
        let Some(&declined) = refusal.downcast_ref::<UnsupportedOperation>() else {
            return Err(refusal);
        };
        if declined.operation == NO_DECODER
            || super::NO_CPU_FALLBACK.try_with(|_| ()).is_some()
            || crate::capture::is_recording_session()
            || (crate::autograd::recording() && inputs.tensors().any(Tensor::requires_grad))
        {
            return Err(refusal);
        }
        if !crate::transfer::auto_transfer_enabled() {
            return Err(
                refusal.context("transfer::set_auto_transfer(true) lets the CPU compute what the device declines")
            );
        }
        let mut moved = Vec::with_capacity(inputs.len());
        for input in inputs.tensors() {
            moved.push(input.to_device(&crate::Device::Cpu).await?);
        }
        let computed = match run(moved).await {
            Ok(computed) => computed,
            Err(error) => return Err(error.context(format!("{refusal:#}"))),
        };
        warn_last_resort(declined);
        computed.to_device(&crate::Device::Dynamic(device.clone())).await
    }
    .boxed_local()
}

/// Warns once for each refusal the CPU takes over.
fn warn_last_resort(declined: UnsupportedOperation) {
    static SEEN: std::sync::Mutex<Vec<UnsupportedOperation>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !seen.contains(&declined) {
        seen.push(declined);
        log::warn!("{declined}; the CPU computes it, moving its inputs there and the result back");
    }
}

/// Whether the provider computes the product itself, encoded operands
/// included.
pub(crate) fn provider_multiplies(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    policy: Gemm,
) -> Result<bool> {
    device
        .erased()
        .supports(&matmul_operation(tensor_spec(lhs), tensor_spec(rhs), prepared, policy))
}

/// Whether the provider computes the product itself; otherwise the family
/// entry must take it.
pub(crate) fn matmul_preflight(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    policy: Gemm,
) -> Result<()> {
    if provider_multiplies(device, lhs, rhs, prepared, policy)? {
        Ok(())
    } else {
        family_matmul(device, lhs, rhs, prepared, policy).map(drop)
    }
}

/// The product through the nn family's entry, into a fresh allocation.
async fn matmul_by_entry<T: TensorElement>(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    route: InlineEntry<T>,
    cooperative: &[InlineEntry<T>],
) -> Result<Allocation> {
    use super::family::{
        Family,
        launch_dynamic,
        output_bytes,
    };
    // SAFETY: both entries read just the two admitted operands, write the
    // entire fresh product and need no scratch allocation.
    let ([output], _) = unsafe {
        launch_dynamic(
            Family::Nn,
            device,
            &[lhs, rhs],
            [(T::DTYPE, prepared.output_layout())],
            (T::DTYPE, &[]),
            |inputs, outputs, _| {
                let args = prepared
                    .bind_inline(
                        inputs[0].dense::<T>()?,
                        inputs[1].dense::<T>()?,
                        outputs[0].dense::<T>()?,
                    )
                    .ok_or_else(|| anyhow::anyhow!("the admitted product has an inline packet"))?;
                // Only binding knows the actual alignment, including the
                // storage region's origin as well as the Tensor's offset.
                let mut entry = route;
                for &candidate in cooperative {
                    let Some(work) = candidate.admission().and_then(|admit| admit(&args).ok()) else {
                        continue;
                    };
                    // Provider queries take offsets relative to their resources,
                    // not the stand-in addresses used to check alignment.
                    use clumsy_compute::memory::Global;
                    let relative =
                        |i: usize| Global::new(core::ptr::null::<T>().wrapping_add(inputs[i].logical_offset()));
                    let packet = InlineMatmulArgs {
                        lhs: relative(0),
                        rhs: relative(1),
                        output: Global::new_mut(core::ptr::null_mut()),
                        ..args
                    };
                    let packet = KernelPacket::new(&packet, &[0, 1, 2])?;
                    let bytes = output_bytes(prepared.output_layout().numel(), size_of::<T>())?;
                    if device
                        .erased()
                        .supports(&packet.requirement(&NN, candidate.name(), work, bytes))?
                    {
                        entry = candidate;
                        break;
                    }
                }
                Ok(clumsy_compute::Passes::new((entry, args), None))
            },
        )
        .await?
    };
    Ok(output)
}

// Input grants exclude aliased writes through allocation, tuning and submission;
// provider completion uses retained buffers without reborrowing Tensor storage.
#[allow(clippy::await_holding_refcell_ref)]
pub(crate) async fn matmul(lhs: &Tensor, rhs: &Tensor, prepared: &PreparedMatmul, policy: Gemm) -> Result<Allocation> {
    if let crate::DeviceRef::Dynamic(device) = lhs.device()
        && !provider_multiplies(device, lhs, rhs, prepared, policy)?
    {
        let (route, packed) = family_matmul(device, lhs, rhs, prepared, policy)?;
        let operands;
        let (lhs, rhs, prepared) = if let Some(ref dense) = packed {
            let _leases = [lhs.storage().read()?, rhs.storage().read()?];
            operands = [crate::data::packed(lhs).await?, crate::data::packed(rhs).await?];
            (&operands[0], &operands[1], dense)
        } else {
            (lhs, rhs, prepared)
        };
        return match route {
            FamilyMatmul::F32(entry) => matmul_by_entry(device, lhs, rhs, prepared, entry, &[]).await,
            FamilyMatmul::BF16(entry) => {
                // Both reductions change F32 addition order. Admission sees the
                // folded row count and actual byte origins after binding.
                let candidates: &[InlineEntry<BF16>] = match NumericalPolicy::default() {
                    NumericalPolicy::Fast => &[
                        clumsy_gemv_bf16_f32_inline::TYPED,
                        clumsy_matmul_bf16_f32_coop_inline::TYPED,
                    ],
                    _ => &[],
                };
                matmul_by_entry(device, lhs, rhs, prepared, entry, candidates).await
            }
            FamilyMatmul::F16(entry) => matmul_by_entry(device, lhs, rhs, prepared, entry, &[]).await,
            FamilyMatmul::F8E4M3FN(entry) => matmul_by_entry(device, lhs, rhs, prepared, entry, &[]).await,
            FamilyMatmul::F8E5M2(entry) => matmul_by_entry(device, lhs, rhs, prepared, entry, &[]).await,
        };
    }
    let left = lhs.storage().read_encoded()?;
    let right = rhs.storage().read_encoded()?;
    let (Allocation::Dynamic(a), Allocation::Dynamic(b)) = (&*left, &*right) else {
        return Err(crate::TensorError::BackendMismatch.into());
    };
    anyhow::ensure!(a.device().same_device(b.device()), "matmul execution owner mismatch");
    let device = a.device();
    let operation = matmul_operation(tensor_spec(lhs), tensor_spec(rhs), prepared, policy);
    admit(device, &operation)?;
    let bytes = super::family::output_bytes(prepared.output_layout().numel(), lhs.dtype().size_in_bytes())?;
    let output = DynamicAllocation::new(StorageFormat::Dense(lhs.dtype()), bytes, device).await?;
    // SAFETY: live input guards cover the complete physical storage, including
    // encoded headers. Prepared and logical origins describe validated views;
    // this fresh output is disjoint and its successful dispatch initializes it.
    unsafe { submit(device, operation, a, b, &output).await? };
    Ok(Allocation::Dynamic(output))
}

/// Caller retains input read access and exclusive access to the unpublished
/// output through preparation (which may tune) and submission.
async unsafe fn submit(
    device: &DynamicDevice,
    operation: Operation<'_>,
    a: &DynamicAllocation,
    b: &DynamicAllocation,
    output: &DynamicAllocation,
) -> Result<()> {
    if output.num_bytes() == 0 {
        return Ok(());
    }
    let resources = [
        a.resource(Access::Read, Initialization::Initialized)?,
        b.resource(Access::Read, Initialization::Initialized)?,
        output.resource(Access::Write, Initialization::Uninitialized)?,
    ];
    // SAFETY: the caller grants these guarded access roles over the validated
    // semantic views, including complete tuning trials during preparation.
    let mut dispatch = unsafe {
        device
            .erased()
            .prepare(
                operation,
                &resources,
                None,
                PrepareOptions {
                    tuning: crate::tuning::requested_policy(),
                },
            )
            .await?
    };
    // SAFETY: the same input and exclusive output grants remain live. The SDK
    // provider retains and orders any queued commands when dispatch is dropped.
    unsafe { dispatch.run() }
}
