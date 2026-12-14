//! Numerical prefix sharing with adjacent retained derivative histories.
use crate::{
    DType,
    DynLayout,
    Result,
    Tensor,
    TensorElement,
    ValueSpec,
};
use clumsy_compute::ops::{
    LogGammaCoefficient,
    ZetaCoefficient,
};
use clumsy_compute::{
    BigDecimal,
    DecimalCoefficientScratch,
    memory::Global,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_kernels::unary::special_prefix::PrefixArgs;
use clumsy_kernels::unary::special_prefix::PrefixKernel;

async fn execute<T: TensorElement + PrefixKernel>(
    input: &Tensor,
    first: u32,
    end: u32,
    zeta: Option<bool>,
    cpu: impl Fn(T, *mut T, usize, *mut u8) -> Result<()>,
) -> Result<Vec<Tensor>> {
    let shape = input.layout().dims().collect::<Vec<_>>();
    let len = input.numel();
    let count = (end - first + 1) as usize;
    let mut dimensions = vec![count];
    dimensions.extend_from_slice(&shape);
    let owner = input.device().to_owned();
    let spec = ValueSpec::dense::<T>(&dimensions, owner.clone())?;
    let scratch = len
        .checked_mul(end as usize + 1)
        .and_then(|n| n.checked_mul(T::SCRATCH_PER_DEGREE))
        .ok_or_else(|| anyhow::anyhow!("decimal prefix scratch extent overflow"))?;
    anyhow::ensure!(
        scratch <= isize::MAX as usize,
        "decimal prefix scratch exceeds addressable storage"
    );
    let packed = crate::no_grad(async {
        let source = input.contiguous().await?;
        if matches!(owner, crate::Device::Cpu) {
            use crate::storage::{
                Allocation,
                CpuAllocation,
            };
            let mut output = CpuAllocation::new(spec.layout.numel() * core::mem::size_of::<T>(), 64)?;
            let mut work = CpuAllocation::new(scratch, 64)?;
            for (at, &value) in source.as_slice::<T>()?.iter().enumerate() {
                // The same fallible numerical owner executes through Rust here;
                // the native kernel's non-unwinding ABI cannot carry DecimalError.
                // SAFETY: `at < len`, so both offsets stay inside `output` (`count * len` values) and `work`
                // (`len * (end + 1)` scratch entries); `cpu` touches only this element's strided outputs and scratch.
                unsafe {
                    cpu(
                        value,
                        output.as_mut_ptr().cast::<T>().add(at),
                        len,
                        work.as_mut_ptr().add(at * (end as usize + 1) * T::SCRATCH_PER_DEGREE),
                    )?;
                }
            }
            // SAFETY: every successful `cpu` call wrote all `count` strided outputs of its element, covering the whole
            // allocation; an error returned above before publication.
            return Tensor::from_storage(
                unsafe { crate::Storage::initialized(T::DTYPE, Allocation::Cpu(output)) },
                spec.layout,
                0,
            );
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        {
            let entry = if zeta.is_some() { T::ZETA } else { T::LOG_GAMMA };
            let kernel = crate::operation::kernel::Kernel::new(&owner, &clumsy_kernels::UNARY, &entry);
            // SAFETY: the prefix entry gets `len` inputs, `count * len` outputs and `len * (end + 1)` scratch entries,
            // matching its `# Safety` extents; the bind callback only builds PrefixArgs.
            let [output] = unsafe {
                kernel
                    .allocate(&[&source], [spec], &[scratch], &(), |a, b, s| {
                        Ok(PrefixArgs {
                            input: Global::new(a[0].dense::<T>()?),
                            output: Global::new_mut(b[0].dense::<T>()?),
                            scratch: Global::new_mut(s[0].pointer::<u8>()?),
                            len: len as u64,
                            first,
                            end,
                            deflated: u32::from(zeta.unwrap_or(false)),
                        })
                    })
                    .await?
            };
            Ok::<_, crate::Error>(output)
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        {
            let _ = zeta;
            unreachable!("CPU prefix returned above")
        }
    })
    .await?;
    let layout = DynLayout::contiguous(&shape)?;
    (0..count)
        .map(|n| packed.view_unrecorded(layout.clone(), n * len))
        .collect()
}

impl Tensor {
    /// Normalized log-Gamma coefficients first..=end, retaining the input history.
    /// Registered decimals share a numerical prefix and reuse the next requested
    /// coefficient during differentiation. CPU F32/F64 use ordinary coefficient
    /// leaves, with a maximum order of [`clumsy_compute::math::MAX_FLOAT_GAMMA_ORDER`].
    pub async fn log_gamma_coefficients(&self, first: u32, end: u32) -> Result<Vec<Self>> {
        self.special_coefficients(first, end, None).await
    }
    /// Joint normalized zeta coefficients, including the regular deflated form.
    pub async fn zeta_coefficients(&self, first: u32, end: u32, deflated: bool) -> Result<Vec<Self>> {
        self.special_coefficients(first, end, Some(deflated)).await
    }
    async fn special_coefficients(&self, first: u32, end: u32, zeta: Option<bool>) -> Result<Vec<Self>> {
        crate::reject_capture("joint special-function coefficient evaluation")?;
        let floating_gamma = zeta.is_none() && matches!(self.dtype(), DType::F32 | DType::F64);
        let maximum = if floating_gamma {
            clumsy_compute::math::MAX_FLOAT_GAMMA_ORDER
        } else {
            128
        };
        anyhow::ensure!(
            first <= end && end <= maximum,
            "special-function coefficient range must satisfy first<=end<={maximum}"
        );
        self.storage().require_dense("special-function coefficient prefix")?;
        if floating_gamma {
            if !matches!(self.device(), crate::DeviceRef::Cpu) {
                return Err(crate::TensorError::UnsupportedBackend {
                    operation: "floating log-Gamma coefficient prefix",
                }
                .into());
            }
            // Each ordinary unary leaf records the original input. No decimal
            // scratch or native-to-host transfer is involved in this CPU path.
            let mut values = Vec::with_capacity((end - first + 1) as usize);
            for order in first..=end {
                values.push(self.log_gamma_coefficient(order).await?);
            }
            return Ok(values);
        }
        macro_rules! run {
            ($ty:ty,$a:literal) => {{
                let gamma = if zeta.is_none() {
                    crate::autograd::unary_rule::<$ty, LogGammaCoefficient>(self)?
                } else {
                    None
                };
                let zeta_rule = if zeta.is_some() {
                    crate::autograd::unary_rule::<$ty, ZetaCoefficient>(self)?
                } else {
                    None
                };
                let values = execute::<$ty>(self, first, end, zeta, |input, output, stride, scratch| {
                    let context = <$ty>::default_context();
                    let output = Global::new_mut(output);
                    let scratch = Global::new_mut(scratch.cast::<DecimalCoefficientScratch<$a>>());
                    // SAFETY: `execute` passes this element's output with stride `len` for `count` values
                    // and its own disjoint, aligned `end + 1` scratch entries, as `*_coefficients_into` requires.
                    let result = unsafe {
                        if let Some(deflated) = zeta {
                            input.zeta_coefficients_into(first, end, deflated, &context, output, stride, scratch)
                        } else {
                            input.log_gamma_coefficients_into(first, end, &context, output, stride, scratch)
                        }
                    };
                    result.map_err(|error| anyhow::anyhow!("decimal coefficient prefix failed: {error:?}"))
                })
                .await?;
                let mut outputs: Vec<Tensor> = Vec::with_capacity(values.len());
                // A one-way chain of saved next-degree histories avoids cycles and
                // never evaluates end+1 merely to record a valid forward prefix.
                for (index, value) in values.into_iter().enumerate().rev() {
                    let order = first + index as u32;
                    if let Some(rule) = &gamma {
                        let value = if let Some(next) = outputs.last() {
                            crate::autograd::record_adjacent_coefficient(
                                self,
                                value,
                                next.clone(),
                                order,
                                None,
                                rule.output,
                            )?
                        } else {
                            (rule.record)(LogGammaCoefficient(order), self, value)?
                        };
                        outputs.push(value);
                        continue;
                    }
                    if let Some(rule) = &zeta_rule {
                        let value = if let Some(next) = outputs.last() {
                            crate::autograd::record_adjacent_coefficient(
                                self,
                                value,
                                next.clone(),
                                order,
                                zeta,
                                rule.output,
                            )?
                        } else {
                            (rule.record)(
                                ZetaCoefficient {
                                    order,
                                    deflated: zeta.unwrap(),
                                },
                                self,
                                value,
                            )?
                        };
                        outputs.push(value);
                        continue;
                    }
                    let _ = order;
                    outputs.push(value);
                }
                outputs.reverse();
                Ok(outputs)
            }};
        }
        macro_rules! dispatch {
            ($n:literal, $_e:literal, $_c:literal, $s:literal, $_tag:ident) => {
                if self.dtype() == <BigDecimal<$n> as clumsy_compute::Scalar>::DTYPE {
                    return run!(BigDecimal<$n>, $s);
                }
            };
        }
        clumsy_compute::registered_decimal_widths!(dispatch);
        anyhow::bail!("special-function prefixes require a registered decimal dtype")
    }
}
