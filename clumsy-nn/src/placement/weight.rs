//! Logical shape/representation survives absent payload. Acquisition is explicit.
use super::{
    ExecutionGroup,
    PreparedGroup,
};
use crate::{
    DType,
    Result,
    Tensor,
};
use anyhow::Context;
use clumsy_tensor::{
    DynLayout,
    QuantizedFormat,
};
use std::borrow::Cow;

#[derive(Clone, Debug)]
pub struct Weight {
    pub(super) inner: WeightValue,
}
#[derive(Clone, Debug)]
pub(super) enum WeightValue {
    Direct(Tensor),
    Logical {
        group: ExecutionGroup,
        entry: usize,
        dtype: DType,
        encoding: Option<QuantizedFormat>,
        layout: DynLayout,
        transforms: Vec<Transform>,
    },
}
#[derive(Clone, Debug)]
pub(super) enum Transform {
    Reshape(Vec<usize>),
    Permute(Vec<usize>),
}
impl From<Tensor> for Weight {
    fn from(value: Tensor) -> Self {
        Self {
            inner: WeightValue::Direct(value),
        }
    }
}
impl Weight {
    /// Bind the encoding for a pointwise Conv1d or Conv2d. Only a selected dense BF16 master or
    /// its packed deployment uses the encode/decode operand; ordinary loads
    /// keep their original convolution. Call before resolving placement.
    pub fn bind_pointwise_weight(&mut self, scope: &str) -> Result<Option<QuantizedFormat>> {
        #[cfg(feature = "ggml")]
        let selected = self.bind_qat_projection(scope)?.map(|(format, _)| format);
        #[cfg(not(feature = "ggml"))]
        let selected = None;
        let Some(format) = selected.or(self.quantization()) else {
            return Ok(None);
        };
        let dims = self.layout().dims().collect::<Vec<_>>();
        anyhow::ensure!(
            self.dtype() == DType::BF16
                && clumsy_tensor::QuantizedType::has_decoder(format, self.dtype())
                && format.pointwise_channel_row(&dims).is_some(),
            "{scope}: {} is incompatible with BF16 pointwise shape {dims:?}",
            format.name()
        );
        if self.is_quantized() {
            let offset = match &self.inner {
                WeightValue::Direct(t) => t.start_offset(),
                // Archive weights start at their own storage origin; reshape and permute preserve it.
                WeightValue::Logical { .. } => 0,
            };
            format.validate_pointwise_rows(&dims, offset)?;
            anyhow::ensure!(
                format.is_whole_block_view(self.layout(), offset),
                "{scope} requires a contiguous whole-block view of {}",
                format.name()
            );
        } else {
            format.bytes_for_shape(&dims)?;
        }
        Ok(Some(format))
    }
    #[cfg(feature = "ggml")]
    pub(crate) fn bind_qat_projection(&mut self, scope: &str) -> Result<Option<(QuantizedFormat, bool)>> {
        let WeightValue::Logical {
            group,
            entry,
            encoding,
            layout,
            ..
        } = &mut self.inner
        else {
            return Ok(None);
        };
        let mut runtime = group.placement.inner.runtime.borrow_mut();
        let Some(qat) = &runtime.qat else { return Ok(None) };
        let train = runtime.pending_qat_scopes.is_some();
        let name = &runtime.entries[*entry].info.name;
        if !train && !qat.selected.contains(name) {
            return Ok(None);
        }
        if let Some(pending) = &mut runtime.pending_qat_scopes
            && !pending.remove(scope)
        {
            return Ok(None);
        }
        // A replacement names a complete GGUF tensor, not a slice of a fused parent.
        anyhow::ensure!(
            !train || !runtime.regions.contains_key(&runtime.entries[*entry].info.name),
            "QAT target {scope} must bind a whole GGUF tensor"
        );
        let dense_format = runtime.dense_qat_format;
        let format = match dense_format {
            Some(format) => {
                anyhow::ensure!(
                    encoding.is_none(),
                    "QAT projection {scope} must have a dense source weight"
                );
                anyhow::ensure!(
                    !runtime
                        .aliases()
                        .any(|(_, target)| target == &runtime.entries[*entry].info.name),
                    "QAT projection {scope} must not share its deployment weight"
                );
                format
            }
            None => encoding.ok_or_else(|| anyhow::anyhow!("QAT projection {scope} is not packed"))?,
        };
        let selected = &mut runtime.entries[*entry];
        if train {
            let dtype = selected.info.dtype;
            clumsy_tensor::Direct::validate(format)?;
            anyhow::ensure!(
                dtype == DType::BF16 || (dense_format.is_some() && dtype == DType::F32),
                "QAT projection {scope} requires dense BF16/F32 or an encodable BF16 GGUF weight"
            );
            selected.master_bytes = Some(
                layout
                    .numel()
                    .checked_mul(dtype.size_in_bytes())
                    .ok_or_else(|| anyhow::anyhow!("QAT master extent overflow"))?,
            );
            // The projection consumes the dense master; forward and export use the same encoder.
            *encoding = None;
        }
        selected.qat_projection = true;
        if train {
            let name = selected.info.name.clone();
            runtime.qat.as_mut().unwrap().selected.insert(name);
        }
        Ok(Some((format, train)))
    }
    /// The resolved execution owner, without acquiring or loading the weight.
    /// Logical weights require placement resolution first.
    pub fn device(&self) -> Result<crate::Device> {
        match &self.inner {
            WeightValue::Direct(t) => Ok(t.device().to_owned()),
            WeightValue::Logical { group, .. } => group.owner(),
        }
    }
    pub fn dtype(&self) -> DType {
        match &self.inner {
            WeightValue::Direct(t) => t.dtype(),
            WeightValue::Logical { dtype, .. } => *dtype,
        }
    }
    pub fn layout(&self) -> &DynLayout {
        match &self.inner {
            WeightValue::Direct(t) => t.layout(),
            WeightValue::Logical { layout, .. } => layout,
        }
    }
    pub fn numel(&self) -> usize {
        self.layout().numel()
    }
    pub fn quantization(&self) -> Option<QuantizedFormat> {
        match &self.inner {
            WeightValue::Direct(t) => t.quantization(),
            WeightValue::Logical { encoding, .. } => *encoding,
        }
    }
    pub fn is_quantized(&self) -> bool {
        self.quantization().is_some()
    }
    pub fn is_logical(&self) -> bool {
        self.direct().is_none()
    }
    pub(crate) fn direct(&self) -> Option<&Tensor> {
        match &self.inner {
            WeightValue::Direct(t) => Some(t),
            WeightValue::Logical { .. } => None,
        }
    }
    /// Borrow a directly owned Tensor only. Logical weights never expose a stale
    /// CPU/device copy as a permanently borrowed Tensor; use acquire instead.
    pub fn as_tensor(&self) -> Result<&Tensor> {
        self.direct()
            .context("logical weight has no permanent Tensor; acquire its group")
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        Ok(match &self.inner {
            WeightValue::Direct(t) => t.reshape(shape)?.into(),
            WeightValue::Logical {
                group,
                entry,
                dtype,
                encoding,
                layout,
                transforms,
            } => Self {
                inner: WeightValue::Logical {
                    group: group.clone(),
                    entry: *entry,
                    dtype: *dtype,
                    encoding: *encoding,
                    layout: layout.reshape(shape)?,
                    transforms: transforms
                        .iter()
                        .cloned()
                        .chain([Transform::Reshape(shape.to_vec())])
                        .collect(),
                },
            },
        })
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        Ok(match &self.inner {
            WeightValue::Direct(t) => t.permute(axes)?.into(),
            WeightValue::Logical {
                group,
                entry,
                dtype,
                encoding,
                layout,
                transforms,
            } => Self {
                inner: WeightValue::Logical {
                    group: group.clone(),
                    entry: *entry,
                    dtype: *dtype,
                    encoding: *encoding,
                    layout: layout.permute(axes)?,
                    transforms: transforms
                        .iter()
                        .cloned()
                        .chain([Transform::Permute(axes.to_vec())])
                        .collect(),
                },
            },
        })
    }
    /// Acquire the whole indivisible group, not just this member. Holding/forgetting
    /// the lease retains its owner until explicit completion or drop cleanup.
    pub async fn acquire(&self) -> Result<WeightLease> {
        let lease = match &self.inner {
            WeightValue::Direct(_) => None,
            WeightValue::Logical { group, .. } => Some(group.acquire().await?),
        };
        Ok(WeightLease {
            tensor: self.prepared()?.into_owned(),
            lease,
        })
    }
    pub(crate) fn prepared(&self) -> Result<Cow<'_, Tensor>> {
        match &self.inner {
            WeightValue::Direct(t) => Ok(Cow::Borrowed(t)),
            WeightValue::Logical {
                group,
                entry,
                layout,
                transforms,
                ..
            } => {
                let tensor = group.tensor(*entry)?;
                let value = if tensor.layout() == layout {
                    tensor
                } else if tensor.requires_grad() {
                    let mut value = tensor;
                    for transform in transforms {
                        value = match transform {
                            Transform::Reshape(shape) => value.reshape(shape)?,
                            Transform::Permute(axes) => value.permute(axes)?,
                        };
                    }
                    value
                } else {
                    tensor.view(layout.clone(), tensor.start_offset())?
                };
                Ok(Cow::Owned(value))
            }
        }
    }
}
/// Temporary prepared Tensor plus the completion lifetime of its whole group.
/// Cloning the Tensor explicitly retains its allocation; it is not an eviction API.
pub struct WeightLease {
    pub(super) tensor: Tensor,
    pub(super) lease: Option<PreparedGroup>,
}
impl std::ops::Deref for WeightLease {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        &self.tensor
    }
}
impl WeightLease {
    /// Complete the group's submitted work before releasing its protection.
    pub async fn finish(mut self) -> Result<()> {
        if let Some(lease) = self.lease.take() {
            lease.finish().await?;
        }
        Ok(())
    }
}
