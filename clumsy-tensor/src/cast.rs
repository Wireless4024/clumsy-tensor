//! Dtype conversion through the data family's cast entries.
use crate::execution::family;
use crate::storage::Allocation;
use crate::{
    DType,
    DynLayout,
    Result,
    Storage,
    Tensor,
    TensorElement,
    TensorError,
};
use clumsy_compute::Scalar;
use clumsy_kernels::data::cast::{
    CastArgs,
    CastKernel,
};
use clumsy_kernels::data::checked_cast::{
    CheckedCastArgs,
    CheckedCastKernel,
};

impl Tensor {
    /// Numerically convert values to `dtype`; use [`Self::reinterpret`] for a
    /// zero-copy bitcast. Dense copy with compute's `Cast` rules: round to nearest
    /// even into narrower floats, saturating FP8 and FP4 encodings, and Rust `as`
    /// semantics between primitives, so float to integer saturates. The same dtype
    /// returns the existing handle. Supported tracked casts to F32/F64/BF16 or Decimal return a
    /// first-order contribution in the input's declared cotangent dtype, including
    /// widening narrow floating inputs. Other tracked target dtypes require an
    /// explicit derivative policy; no integer/encoding surrogate is inferred.
    /// F32/F64 and Decimal inputs with matching cotangents also support graph VJP and JVP:
    /// these differentiate the real cast, with converted actual seeds/directions.
    ///
    /// FE32x2/x4 and FE64x2/x4 convert to F32/F64 by rounding the exact limb sum
    /// once, nearest/even. Their nonidentity expansion conversions and F32/F64
    /// imports extract each component from the exact residual, nearest/even.
    /// Nonfinite input or leading-component overflow returns the first failing
    /// logical index; ordinary precision loss/underflow is allowed. Checked GPU
    /// conversion synchronizes to inspect status before returning a value.
    /// Expansion conversion is forward-only on CPU/CUDA/HIP; detach tracked
    /// inputs explicitly. Expansion conversions during capture are unsupported.
    /// Decimal128/512 import the actual finite F32/F64 value and round once to
    /// 28/144 decimal digits, half-even. NaN/infinity imports return an indexed
    /// error; negative zero becomes canonical decimal zero. Decimal exports
    /// round directly to F32/F64 nearest/even, including subnormals, signed
    /// underflow zero and overflow infinity. These casts support graph VJP/JVP
    /// and coefficientwise Taylor under the real-cast derivative convention.
    /// Decimal128 widens exactly to Decimal512; narrowing rounds half-even to
    /// 28 significant digits. Integer imports (8–64 bits) are exact. Conversion
    /// back to an integer requires an integral value in range. Decimal casts are
    /// CPU-only outside capture; failures return the first logical index.
    /// C64/C128 and complex Decimal convert componentwise under the same rules,
    /// as do the two complex Decimal widths. Either failing component reports
    /// the index of the complex element. No cast discards an imaginary part.
    pub fn to_dtype(&self, dtype: DType) -> impl Future<Output = Result<Self>> {
        crate::execution::on_owner([self], move |[input]: [Tensor; 1]| cast_on_owner(input, dtype))
    }
}

async fn cast_on_owner(input: Tensor, dtype: DType) -> Result<Tensor> {
    if dtype == input.dtype() {
        return Ok(input);
    }
    let input = &input;
    input.storage().require_dense("to_dtype")?;
    let expansion = expansion_dtype(input.dtype()) || expansion_dtype(dtype);
    let decimal = decimal_dtype(input.dtype()) || decimal_dtype(dtype);
    if decimal {
        crate::capture::reject("decimal numerical conversion inside forward capture")?;
    }
    if expansion {
        if input.requires_grad() {
            return Err(TensorError::BackwardNotSupported {
                operation: "expansion to_dtype",
            }
            .into());
        }
        crate::capture::reject("expansion numerical conversion inside forward capture")?;
    }
    if crate::autograd::recording()
        && input.requires_grad()
        && !matches!(dtype, DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512)
        && !(dtype == DType::BF16 && input.dtype() == DType::F32)
    {
        return Err(TensorError::BackwardNotSupported { operation: "to_dtype" }.into());
    }
    let allocation = if decimal {
        dispatch_decimal(input, dtype).await?
    } else if expansion {
        dispatch_expansion(input, dtype).await?
    } else {
        match input.device() {
            #[cfg(feature = "dynamic")]
            crate::DeviceRef::Dynamic(device) => dispatch_dynamic(device, input, dtype).await?,
            _ => dispatch(input, dtype)?,
        }
    };
    let layout = DynLayout::contiguous(input.layout())?;
    // SAFETY: each dispatch path returns a fresh allocation of numel `dtype` values whose cast or checked-cast
    // entry writes every logical element, inline on CPU or enqueued on the source owner's stream; checked
    // casts return it only after a clean status readback.
    let result = Tensor::from_storage(unsafe { Storage::initialized(dtype, allocation) }, layout, 0)?;
    let result = if crate::autograd::recording() && input.requires_grad() {
        let gradient = if dtype == DType::BF16 {
            crate::spec::services::<crate::BF16>()
        } else {
            family::float_gradient(dtype, "to_dtype")?
        };
        let graph = matches!(
            input.dtype(),
            DType::F32 | DType::F64 | DType::DECIMAL128 | DType::DECIMAL512
        ) && dtype != DType::BF16
            && input.backprop().expect("tracked cast input").gradient.dtype == input.dtype();
        crate::operation::record::record_single(result, [input.clone()], backward::Cast { graph }, gradient)?
    } else {
        result
    };
    crate::capture::record(
        || crate::capture::builtin::Cast { dtype }.describe(),
        &[input],
        &[],
        &result,
    )?;
    Ok(result)
}

/// Keep the BF16 value and its history, but accept an F32 seed at the
/// boundary. The ordinary cast VJP converts it to the producer's BF16 seed.
pub(crate) fn wide_bf16_cotangent(value: Tensor) -> Result<Tensor> {
    if value.dtype() == DType::BF16 && value.gradient_spec().is_some_and(|g| g.dtype() == DType::BF16) {
        crate::operation::record::record_single(
            value.detach(),
            [value],
            backward::Cast { graph: false },
            crate::spec::services::<f32>(),
        )
    } else {
        Ok(value)
    }
}

mod backward {
    use super::*;
    use crate::operation::{
        Contribution,
        GradientSink,
        record::SingleRule,
    };
    #[derive(Debug)]
    pub(super) struct Cast {
        pub(super) graph: bool,
    }
    impl SingleRule<1> for Cast {
        fn key(&self) -> &'static str {
            "to_dtype"
        }
        fn names(&self) -> &'static [&'static str] {
            &["input"]
        }
        fn graph(&self) -> bool {
            self.graph
        }
        fn supports_jvp(&self, _: bool) -> bool {
            self.graph
        }
        fn supports_taylor(&self, _: bool) -> bool {
            self.graph
        }
        async fn taylor(
            &self,
            [input]: &[crate::autograd::TaylorSeries; 1],
            output: &Tensor,
            order: usize,
        ) -> Result<crate::autograd::TaylorSeries> {
            let mut result = crate::autograd::TaylorSeries::constant(output.clone())?;
            for k in 1..=order {
                result.push(input.coefficient(k).await?.to_dtype(output.dtype()).await?)?;
            }
            Ok(result)
        }
        async fn tangent(
            &self,
            _: &[Tensor; 1],
            output: &Tensor,
            [tangent]: &[Option<&Tensor>; 1],
        ) -> Result<Option<Tensor>> {
            match tangent {
                Some(value) => Ok(Some(value.to_dtype(output.dtype()).await?)),
                None => Ok(None),
            }
        }
        async fn backward(
            &self,
            [input]: &[Tensor; 1],
            _: &Tensor,
            grad: &Tensor,
            sink: &mut GradientSink<'_>,
        ) -> Result<()> {
            if crate::autograd::recording() {
                family::check_same_dtype(grad, "to_dtype backward")?;
            }
            sink.contribute(
                0,
                Contribution::Value(
                    grad.to_dtype(input.backprop().expect("tracked cast input").gradient.dtype)
                        .await?,
                ),
            )
            .await
        }
    }
}

fn dispatch(source: &Tensor, target: DType) -> Result<Allocation> {
    macro_rules! pairs {
        ($($s:ident : $S:ty => [$($d:ident : $D:ty),+ $(,)?]);+ $(;)?) => {
            match (source.dtype(), target) {
                $($( (from, to) if from == <$S as Scalar>::DTYPE && to == <$D as Scalar>::DTYPE => cast_typed::<$S, $D>(source), )+)+
                (from, to) => Err(TensorError::UnsupportedCast { from, to }.into()),
            }
        };
    }
    clumsy_kernels::data::cast_pairs!(pairs)
}
fn cast_typed<S: TensorElement + CastKernel<D>, D: TensorElement>(source: &Tensor) -> Result<Allocation> {
    let len = source.numel();
    let bytes = family::output_bytes(len, size_of::<D>())?;
    let metadata: Vec<u64> = if source.layout().is_contiguous() {
        Vec::new()
    } else {
        source
            .layout()
            .dims()
            .chain(source.layout().strides())
            .map(|n| n as u64)
            .collect()
    };
    let rank = metadata.len() / 2;
    family::launch(
        family::Family::Data,
        &[source],
        bytes,
        &metadata,
        <S as CastKernel<D>>::KERNEL,
        "to_dtype",
        |p, output, axes| CastArgs::new(p[0] as *const S, output as *mut D, len).with_strides(axes as *const u64, rank),
    )
}

/// The data family's cast entries on a dynamic device.
#[cfg(feature = "dynamic")]
async fn dispatch_dynamic(device: &crate::DynamicDevice, source: &Tensor, target: DType) -> Result<Allocation> {
    // The cotangent follows the cast result, not necessarily the source's
    // declared gradient. A filtered archive may contain only the forward pair.
    if crate::autograd::recording()
        && let Some(input) = source.backprop()
        && target != input.gradient.dtype
    {
        let reverse = match (target, input.gradient.dtype) {
            (DType::F32, DType::F64) => contiguous_cast_offered::<f32, f64>,
            (DType::F64, DType::F32) => contiguous_cast_offered::<f64, f32>,
            (DType::F32, DType::BF16) => contiguous_cast_offered::<f32, crate::BF16>,
            (DType::F64, DType::BF16) => contiguous_cast_offered::<f64, crate::BF16>,
            (DType::BF16, DType::F32) => contiguous_cast_offered::<crate::BF16, f32>,
            (DType::BF16, DType::F64) => contiguous_cast_offered::<crate::BF16, f64>,
            (from, to) => return Err(TensorError::UnsupportedCast { from, to }.into()),
        };
        reverse(device, 0, source.numel())?;
    }
    macro_rules! pairs {
        ($($s:ident : $S:ty => [$($d:ident : $D:ty),+ $(,)?]);+ $(;)?) => {
            match (source.dtype(), target) {
                $($( (from, to) if from == <$S as Scalar>::DTYPE && to == <$D as Scalar>::DTYPE => cast_dynamic::<$S, $D>(device, source).await, )+)+
                (from, to) => Err(TensorError::UnsupportedCast { from, to }.into()),
            }
        };
    }
    clumsy_kernels::data::cast_pairs!(pairs)
}

/// The dynamic cast reads consecutive elements after any packing. Its
/// destination is always fresh, including when the source has an offset.
#[cfg(feature = "dynamic")]
pub(crate) fn contiguous_cast_offered<S: TensorElement + CastKernel<D>, D: TensorElement>(
    device: &crate::DynamicDevice,
    origin: usize,
    len: usize,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    let args = CastArgs::new(core::ptr::null::<S>().wrapping_add(origin), core::ptr::null_mut(), len);
    crate::execution::dynamic::planned_kernel::<D, _>(
        device,
        &crate::data::DATA,
        <S as CastKernel<D>>::KERNEL,
        args,
        &[0, 1],
        len,
    )
}

/// The future keeps the packed source readable until submission.
#[cfg(feature = "dynamic")]
#[allow(clippy::await_holding_refcell_ref)]
async fn cast_dynamic<S: TensorElement + CastKernel<D>, D: TensorElement>(
    device: &crate::DynamicDevice,
    source: &Tensor,
) -> Result<Allocation> {
    let len = source.numel();
    family::output_bytes(len, size_of::<D>())?;
    // Only pack after validating the numerical signature. The cast packet
    // itself reads consecutive values and has no external axes binding.
    let packed = crate::data::packed(source).await?;
    let source = &packed;
    let owner = crate::Device::Dynamic(device.clone());
    let destination = crate::ValueSpec {
        layout: crate::DynLayout::contiguous(source.layout()).map_err(TensorError::from)?,
        offset: 0,
        format: crate::StorageFormat::Dense(D::DTYPE),
        dtype: D::DTYPE,
        owner: owner.clone(),
    };
    let read = source.storage().read()?;
    let entry = <S as CastKernel<D>>::KERNEL;
    // SAFETY: the read grant is held above and the output is fresh; the cast
    // entry writes every value from the contiguous source's validated span.
    let mut output = unsafe {
        crate::operation::kernel::Kernel::new(&owner, &crate::data::DATA, &entry)
            .built_in_fresh(device, &[source], &[&read], &[destination], |inputs, outputs, _| {
                Ok(CastArgs::new(inputs[0].dense::<S>()?, outputs[0].dense::<D>()?, len))
            })
            .await?
    };
    output
        .pop()
        .ok_or_else(|| anyhow::anyhow!("a cast launch returns its one output"))
}

fn decimal_dtype(dtype: DType) -> bool {
    matches!(
        dtype.complex_component().unwrap_or(dtype),
        DType::DECIMAL128 | DType::DECIMAL512
    )
}
async fn dispatch_decimal(source: &Tensor, target: DType) -> Result<Allocation> {
    macro_rules! pairs {
        (direct { $($s:ident: $S:ty => [$($d:ident: $D:ty),+];)+ }
         checked { $($cs:ident: $CS:ty => [$($cd:ident: $CD:ty),+];)+ }) => {
            match (source.dtype(), target) {
                $($((from, to) if from == <$S as Scalar>::DTYPE && to == <$D as Scalar>::DTYPE =>
                    cast_typed::<$S, $D>(source),)+)+
                $($((from, to) if from == <$CS as Scalar>::DTYPE && to == <$CD as Scalar>::DTYPE =>
                    checked_typed::<$CS, $CD>(source).await,)+)+
                (from, to) => Err(TensorError::UnsupportedCast { from, to }.into()),
            }
        };
    }
    clumsy_kernels::data::decimal_cast_pairs!(pairs)
}
fn expansion_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::FloatExpansion32 { .. } | DType::FloatExpansion64 { .. })
}
async fn dispatch_expansion(source: &Tensor, target: DType) -> Result<Allocation> {
    if expansion_dtype(target) {
        macro_rules! pairs {
            ($($s:ident:$S:ty=>[$($d:ident:$D:ty),+$(,)?]);+$(;)?)=>{
                match (source.dtype(),target) {
                    $($((from,to) if from==<$S as Scalar>::DTYPE && to==<$D as Scalar>::DTYPE=>checked_typed::<$S,$D>(source).await,)+)+
                    (from,to)=>Err(TensorError::UnsupportedCast {from,to}.into()),
                }
            };
        }
        clumsy_kernels::data::checked_cast_pairs!(pairs)
    } else {
        macro_rules! pairs {
            ($($s:ident:$S:ty=>[$($d:ident:$D:ty),+$(,)?]);+$(;)?)=>{
                match (source.dtype(),target) {
                    $($((from,to) if from==<$S as Scalar>::DTYPE && to==<$D as Scalar>::DTYPE=>cast_typed::<$S,$D>(source),)+)+
                    (from,to)=>Err(TensorError::UnsupportedCast {from,to}.into()),
                }
            };
        }
        clumsy_kernels::data::expansion_scalar_pairs!(pairs)
    }
}
async fn checked_typed<S: TensorElement + CheckedCastKernel<D>, D: TensorElement>(
    source: &Tensor,
) -> Result<Allocation> {
    let len = source.numel();
    let bytes = [
        family::output_bytes(len, size_of::<D>())?,
        family::output_bytes(len, 1)?,
    ];
    let metadata: Vec<u64> = if source.layout().is_contiguous() {
        Vec::new()
    } else {
        source
            .layout()
            .dims()
            .chain(source.layout().strides())
            .map(|n| n as u64)
            .collect()
    };
    let [output, status] = family::launch_pair(
        family::Family::Data,
        source,
        bytes,
        &metadata,
        <S as CheckedCastKernel<D>>::KERNEL,
        |input, [value, status], axes| {
            CheckedCastArgs::new(
                input as *const S,
                value as *mut D,
                status as *mut u8,
                len,
                axes as *const u64,
                metadata.len() / 2,
            )
        },
    )?;
    // The one-pass kernel initialized every flag and output, even on failure.
    // Keep numerical output private until its status readback succeeds.
    let flags = Tensor::from_storage(
        // SAFETY: the checked cast entry sets one status byte per logical element across this len-byte
        // allocation, inline on CPU or enqueued on the source owner's stream before this readback.
        unsafe { Storage::initialized(DType::U8, status) },
        DynLayout::contiguous(&[len])?,
        0,
    )?;
    let flags = flags.to_device(&crate::Device::Cpu).await?;
    if let Some((index, &code)) = flags.as_slice::<u8>()?.iter().enumerate().find(|(_, code)| **code != 0) {
        if decimal_dtype(S::DTYPE) || decimal_dtype(D::DTYPE) {
            let reason = clumsy_compute::DecimalCastError::from_code(code).ok_or_else(|| {
                anyhow::anyhow!("checked decimal conversion returned invalid status {code} at logical element {index}")
            })?;
            return Err(TensorError::DecimalCast {
                from: S::DTYPE,
                to: D::DTYPE,
                index,
                reason,
            }
            .into());
        }
        let reason = match code {
            1 => clumsy_compute::ExpansionCastError::NonFinite,
            2 => clumsy_compute::ExpansionCastError::Overflow,
            _ => anyhow::bail!("checked to_dtype returned invalid status {code} at logical element {index}"),
        };
        return Err(TensorError::ExpansionCast {
            from: S::DTYPE,
            to: D::DTYPE,
            index,
            reason,
        }
        .into());
    }
    Ok(output)
}
