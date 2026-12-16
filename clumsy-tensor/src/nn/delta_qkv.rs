use crate::{
    DType,
    Result,
    StorageFormat,
    Tensor,
    ValueSpec,
    operation::kernel::Kernel,
};
use clumsy_compute::{
    BF16,
    memory::Global,
    ops::Silu,
};
use clumsy_kernels::{
    TRANSFORMER,
    transformer::delta_qkv::{
        DeltaQkvArgs,
        clumsy_delta_silu_qkv_bf16,
    },
};

impl Tensor {
    /// Apply the configured BF16 SiLU to packed `[1, tokens, Q | K | V]` rows.
    /// Q and K each have shape `[groups, heads_per_group, key_dim]` per token.
    /// Repeat each group intact to reach `value_heads`, preserving V's order.
    /// Returns fresh contiguous `[1, tokens, value_heads, dim]` Q, K and V.
    ///
    /// Requires a nonempty, dense contiguous untracked BF16 tensor on CPU, CUDA
    /// or HIP. Unsupported layouts, forward capture and missing transformer
    /// images or entries return `None`. Invalid images and launch errors propagate.
    pub async fn try_delta_silu_qkv(
        &self,
        [groups, heads_per_group, key_dim]: [usize; 3],
        [value_heads, value_dim]: [usize; 2],
    ) -> Result<Option<(Self, Self, Self)>> {
        #[cfg(feature = "dynamic")]
        if matches!(self.device(), crate::DeviceRef::Dynamic(_)) {
            return Ok(None);
        }
        if self.format() != StorageFormat::Dense(DType::BF16)
            || !self.layout().is_contiguous()
            || self.requires_grad()
            || self.layout().rank() != 3
            || self.layout().dim(0) != 1
            || crate::capture::if_capture(|| Ok(()))?.is_some()
        {
            return Ok(None);
        }
        let n = self.layout().dim(1);
        let Some(heads) = groups.checked_mul(heads_per_group) else {
            return Ok(None);
        };
        if n == 0
            || heads == 0
            || key_dim == 0
            || value_dim == 0
            || value_heads == 0
            || !value_heads.is_multiple_of(heads)
        {
            return Ok(None);
        }
        let (Some(k), Some(v)) = (heads.checked_mul(key_dim), value_heads.checked_mul(value_dim)) else {
            return Ok(None);
        };
        let width = self.layout().dim(2);
        if k.checked_mul(2).and_then(|x| x.checked_add(v)) != Some(width) {
            return Ok(None);
        }
        let [Ok(tokens), Ok(key_width), Ok(width), Ok(copies)] = [n, k, width, value_heads / heads].map(u32::try_from)
        else {
            return Ok(None);
        };
        let owner = self.device().to_owned();
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_silu_qkv_bf16::TYPED);
        let qk = ValueSpec::dense::<BF16>(&[1, n, value_heads, key_dim], owner.clone())?;
        let value = ValueSpec::dense::<BF16>(&[1, n, value_heads, value_dim], owner.clone())?;
        // SAFETY: each packed row splits exactly into Q, K and V channels.
        // The group width is a positive divisor of k, so repeating each group
        // fills every Q/K output position once. All three outputs are fresh.
        let result = unsafe {
            kernel
                .allocate(&[self], [qk.clone(), qk, value], &[], &(), |i, o, _| {
                    Ok(DeltaQkvArgs {
                        input: Global::new(i[0].dense::<BF16>()?),
                        query: Global::new_mut(o[0].dense::<BF16>()?),
                        key: Global::new_mut(o[1].dense::<BF16>()?),
                        value: Global::new_mut(o[2].dense::<BF16>()?),
                        tokens,
                        key_width,
                        width,
                        group_width: (k / groups) as u32,
                        copies,
                        silu: Silu::default(),
                    })
                })
                .await
        };
        match result {
            Ok([q, k, v]) => Ok(Some((q, k, v))),
            Err(error) if kernel.entry_missing(&error) => Ok(None),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Err(error) if matches!(error.downcast_ref::<clumsy_kernels::MissingImage>(), Some(e) if e.0 == TRANSFORMER.name()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
}
