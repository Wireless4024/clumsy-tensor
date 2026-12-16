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
    Gemm,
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
    },
};
use clumsy_kernels::{
    backend::{
        Access,
        BinaryOperation,
        Initialization,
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
        },
    },
};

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
    ) -> Result<crate::LocalFuture<'a, Result<Allocation>>>;
}
impl<T: TensorElement, Op: ops::UnaryOp<T> + 'static> Unary<T> for Op {
    default fn execute<'a>(
        &'a self,
        input: &'a Tensor,
        _: &'a Allocation,
        _: &'a clumsy_kernels::unary::Prepared,
    ) -> Result<crate::LocalFuture<'a, Result<Allocation>>> {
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
    ) -> Result<crate::LocalFuture<'a, Result<Allocation>>> {
        let crate::DeviceRef::Dynamic(device) = input.device() else {
            return Err(crate::TensorError::BackendMismatch.into());
        };
        Ok(Box::pin(async move {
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
        }))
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

fn output_spec(dtype: DType, layout: &DynLayout) -> TensorSpec<'_> {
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
    ) -> Result<crate::LocalFuture<'a, Result<Allocation>>>;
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
    ) -> Result<crate::LocalFuture<'a, Result<Allocation>>> {
        let crate::DeviceRef::Dynamic(device) = lhs.device() else {
            return Err(crate::TensorError::BackendMismatch.into());
        };
        let config =
            semantic::<T, R, Op>(self, device, lhs, rhs, prepared)?.ok_or_else(|| unsupported(device, name))?;
        Ok(Box::pin(semantic_binary::<T, R, Op>(
            config, device, lhs, rhs, a, b, prepared,
        )))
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
    ) -> Result<crate::LocalFuture<'a, Result<Allocation>>> {
        let crate::DeviceRef::Dynamic(device) = lhs.device() else {
            return Err(crate::TensorError::BackendMismatch.into());
        };
        if let Some(config) = semantic::<T, R, Op>(self, device, lhs, rhs, prepared)? {
            return Ok(Box::pin(semantic_binary::<T, R, Op>(
                config, device, lhs, rhs, a, b, prepared,
            )));
        }
        let flat = packed_binary(prepared)?;
        Ok(Box::pin(async move {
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
        }))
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

fn matmul_operation<'a>(lhs: &'a Tensor, rhs: &'a Tensor, prepared: &'a PreparedMatmul, policy: Gemm) -> Operation<'a> {
    Operation::Matmul(MatmulOperation {
        policy,
        prepared,
        tensors: [
            tensor_spec(lhs),
            tensor_spec(rhs),
            output_spec(lhs.dtype(), prepared.output_layout()),
        ],
    })
}

/// The catalogue module that holds the nn family's entries.
const NN: clumsy_kernels::Module = clumsy_kernels::Module::registered("nn");

/// The nn family entry that computes a product of dense BF16 operands.
type FamilyMatmul = clumsy_compute::TypedKernel<InlineMatmulArgs<BF16>>;

/// The nn family entry that computes a product its provider declines: dense
/// BF16 operands, accumulated in F32. The entry's packet carries dimensions,
/// strides and batch axes inline in 32 bits. A native packet keeps batches in
/// a table of 64-bit words, which a dynamic device's packet cannot carry, so a
/// batch that needs more axes than the inline packet holds is refused.
/// Encoded weights never reach an entry: the caller decodes them first.
fn family_matmul(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
) -> Result<FamilyMatmul> {
    let packet = prepared.bind_inline(
        core::ptr::null::<BF16>(),
        core::ptr::null::<BF16>(),
        core::ptr::null_mut::<BF16>(),
    );
    // An empty output launches nothing, so it has no work to admit.
    let empty = prepared.output_layout().is_empty();
    // No GEMM policy changes a BF16 product, which accumulates in F32.
    let dense = |operand: &Tensor| !operand.is_quantized() && operand.dtype() == DType::BF16;
    let route = (dense(lhs) && dense(rhs))
        .then_some(packet)
        .flatten()
        .filter(|packet| empty || admit_inline(packet).is_ok())
        .map(|_| <BF16 as InlineMatmulKernel>::INLINE);
    let Some(route) = route else {
        return Err(unsupported(device, NO_FAMILY_MATMUL));
    };
    refuse_tracked(device, lhs, rhs)?;
    Ok(route)
}

/// The refusal of a product that neither the provider nor the family entry
/// computes.
const NO_FAMILY_MATMUL: &str = "matrix product other than dense BF16 operands, accumulated in F32 with 32-bit extents \
                                and strides and at most four batch axes";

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
    let operation = Operation::Matmul(MatmulOperation {
        policy: Gemm::default(),
        prepared: &prepared,
        tensors: [
            spec(lhs, origin),
            spec(rhs, 0),
            output_spec(dtype, prepared.output_layout()),
        ],
    });
    if device.erased().supports(&operation)? {
        return Ok(());
    }
    let packet = prepared.bind_inline(
        core::ptr::null::<BF16>(),
        core::ptr::null::<BF16>(),
        core::ptr::null_mut::<BF16>(),
    );
    let admitted = dtype == DType::BF16
        && packet.is_some_and(|packet| prepared.output_layout().is_empty() || admit_inline(&packet).is_ok());
    if admitted {
        Ok(())
    } else {
        Err(unsupported(device, NO_FAMILY_MATMUL))
    }
}

/// The backward of a product this device computes through its entries needs
/// products that have no entry, so a tracked input is refused when the product
/// is asked for and not when its gradient is.
pub(crate) fn refuse_tracked(device: &DynamicDevice, lhs: &Tensor, rhs: &Tensor) -> Result<()> {
    if crate::autograd::recording() && (lhs.requires_grad() || rhs.requires_grad()) {
        return Err(unsupported(
            device,
            "matrix product of a tracked input, whose backward products have no entry",
        ));
    }
    Ok(())
}

/// The refusal of a format whose decoders this build leaves out. The CPU of
/// the same build lacks them too, so [`last_resort`] leaves it standing.
pub(crate) const NO_DECODER: &str = "dequantize of a format that has no registered decoder";

/// A refused operation, computed by the CPU instead: the last resort of a
/// device that has no way to run it. Only a capability refusal qualifies, and
/// only while the calling thread permits implicit transfers
/// ([`crate::transfer::set_auto_transfer`]), since every input moves to the CPU
/// and the result moves back to `device`. A tracked input keeps the refusal:
/// its backward would run where its forward did. So does a capture session,
/// in which no value changes owner, and so does a refusal the CPU shares. The
/// first use for each refusal is logged as a warning.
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
pub(crate) async fn last_resort_of(
    device: &DynamicDevice,
    refusal: anyhow::Error,
    inputs: &[&Tensor],
    run: impl core::ops::AsyncFnOnce(Vec<Tensor>) -> Result<Tensor>,
) -> Result<Tensor> {
    let Some(&declined) = refusal.downcast_ref::<UnsupportedOperation>() else {
        return Err(refusal);
    };
    if declined.operation == NO_DECODER
        || crate::capture::is_recording_session()
        || (crate::autograd::recording() && inputs.iter().any(|input| input.requires_grad()))
    {
        return Err(refusal);
    }
    if !crate::transfer::auto_transfer_enabled() {
        return Err(refusal.context("transfer::set_auto_transfer(true) lets the CPU compute what the device declines"));
    }
    let mut moved = Vec::with_capacity(inputs.len());
    for input in inputs {
        moved.push(input.to_device(&crate::Device::Cpu).await?);
    }
    // A failure of the CPU's own run carries the whole text of the device's
    // refusal as its context.
    let computed = match run(moved).await {
        Ok(computed) => computed,
        Err(error) => return Err(error.context(format!("{refusal:#}"))),
    };
    warn_last_resort(declined);
    computed.to_device(&crate::Device::Dynamic(device.clone())).await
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
    device.erased().supports(&matmul_operation(lhs, rhs, prepared, policy))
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
        family_matmul(device, lhs, rhs, prepared).map(drop)
    }
}

/// The product through the nn family's entry, into a fresh allocation.
#[allow(clippy::await_holding_refcell_ref)]
async fn matmul_by_entry(
    device: &DynamicDevice,
    lhs: &Tensor,
    rhs: &Tensor,
    prepared: &PreparedMatmul,
    route: FamilyMatmul,
) -> Result<Allocation> {
    let owner = crate::Device::Dynamic(device.clone());
    // The result has the activation's dtype.
    let destination = crate::ValueSpec {
        layout: prepared.output_layout().clone(),
        offset: 0,
        format: StorageFormat::Dense(DType::BF16),
        dtype: DType::BF16,
        owner: owner.clone(),
    };
    let left = lhs.storage().read()?;
    let right = rhs.storage().read()?;
    // SAFETY: the read grants are held here and the output is fresh. The
    // packet is the admitted one, bound to the operands' logical origins, and
    // its entry writes every element of the output.
    let mut output = unsafe {
        Kernel::new(&owner, &NN, &route)
            .built_in_fresh(
                device,
                &[lhs, rhs],
                &[&left, &right],
                &[destination],
                |inputs, outputs, _| {
                    prepared
                        .bind_inline(
                            inputs[0].dense::<BF16>()?,
                            inputs[1].dense::<BF16>()?,
                            outputs[0].dense::<BF16>()?,
                        )
                        .ok_or_else(|| anyhow::anyhow!("the admitted product has an inline packet"))
                },
            )
            .await?
    };
    output
        .pop()
        .ok_or_else(|| anyhow::anyhow!("a matmul launch returns its one output"))
}

// Input grants exclude aliased writes through allocation, tuning and submission;
// provider completion uses retained buffers without reborrowing Tensor storage.
#[allow(clippy::await_holding_refcell_ref)]
pub(crate) async fn matmul(lhs: &Tensor, rhs: &Tensor, prepared: &PreparedMatmul, policy: Gemm) -> Result<Allocation> {
    if let crate::DeviceRef::Dynamic(device) = lhs.device()
        && !provider_multiplies(device, lhs, rhs, prepared, policy)?
    {
        let route = family_matmul(device, lhs, rhs, prepared)?;
        return matmul_by_entry(device, lhs, rhs, prepared, route).await;
    }
    let left = lhs.storage().read_encoded()?;
    let right = rhs.storage().read_encoded()?;
    let (Allocation::Dynamic(a), Allocation::Dynamic(b)) = (&*left, &*right) else {
        return Err(crate::TensorError::BackendMismatch.into());
    };
    anyhow::ensure!(a.device().same_device(b.device()), "matmul execution owner mismatch");
    let device = a.device();
    let operation = matmul_operation(lhs, rhs, prepared, policy);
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
