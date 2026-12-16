//! Single-token writes to paired recurrent slots. The decoder owns publication.
use crate::{
    DType,
    Device,
    Result,
    StorageFormat,
    Tensor,
    TensorMut,
    operation::kernel::Kernel,
};
use anyhow::ensure;
use clumsy_compute::{
    BF16,
    memory::Global,
};
use clumsy_kernels::{
    TRANSFORMER,
    transformer::{
        delta_conv::{
            DeltaConvSlotsArgs,
            clumsy_delta_conv4_slots_bf16,
        },
        gated_delta::{
            GatedDeltaSlotsArgs,
            clumsy_gated_delta_slots128_f32,
        },
    },
};

impl Device {
    /// Whether both paired-slot DeltaNet entries are present. Check before
    /// choosing the graph's fixed bindings, not halfway through capture.
    pub fn has_delta_slots(&self) -> Result<bool> {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        macro_rules! available {
            ($device:expr) => {{
                let mut modules = $device.modules().borrow_mut();
                let conv = &clumsy_delta_conv4_slots_bf16::TYPED;
                let step = &clumsy_gated_delta_slots128_f32::TYPED;
                let result = modules
                    .resources(&TRANSFORMER, conv)
                    .and_then(|_| modules.resources(&TRANSFORMER, step));
                match result {
                    Ok(_) => Ok(true),
                    Err(e)
                        if e.is::<clumsy_kernels::MissingImage>()
                            || Kernel::new(self, &TRANSFORMER, conv).entry_missing(&e)
                            || Kernel::new(self, &TRANSFORMER, step).entry_missing(&e) =>
                    {
                        Ok(false)
                    }
                    Err(e) => Err(e),
                }
            }};
        }
        match self {
            Device::Cpu => Ok(true),
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => available!(device),
            #[cfg(feature = "hip")]
            Device::Hip(device) => available!(device),
            #[cfg(feature = "dynamic")]
            Device::Dynamic(_) => Ok(false),
        }
    }
}

fn dense(t: &Tensor, dtype: DType, dims: &[usize]) -> bool {
    t.format() == StorageFormat::Dense(dtype)
        && t.layout().is_contiguous()
        && t.layout().dims().eq(dims.iter().copied())
        && !t.requires_grad()
}

impl TensorMut {
    fn slot_count(&self, index: &Tensor, dtype: DType, width: usize) -> Result<u32> {
        ensure!(
            self.layout().rank() == 2 && dense(index, DType::U32, &[1]),
            "expected paired rows and one U32 index"
        );
        let count = self.layout().dim(0);
        ensure!(
            count > 0 && count.is_multiple_of(2) && dense(self, dtype, &[count, width]),
            "invalid recurrent slab"
        );
        Ok(u32::try_from(count)?)
    }

    /// Apply the four-tap convolution for one BF16 `[1,1,C]` input with F32
    /// `[C,1,4]` weights. In the `[2*lanes,4*C]` BF16 slab, read the row
    /// selected by `index` (one U32 modulo the row count) and write its
    /// partner (low bit flipped). Returns the pre-activation, not the history.
    pub async fn delta_conv4_slots(&mut self, index: &Tensor, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
        let width = input.numel();
        ensure!(
            width > 0 && dense(input, DType::BF16, &[1, 1, width]) && dense(weight, DType::F32, &[width, 1, 4]),
            "invalid one-token convolution"
        );
        let channels = u32::try_from(width)?;
        let slots = self.slot_count(
            index,
            DType::BF16,
            width
                .checked_mul(4)
                .ok_or_else(|| anyhow::anyhow!("history overflow"))?,
        )?;
        let owner = self.device().to_owned();
        let mut output = TensorMut::full(BF16::from_f32(0.), &[1, 1, width], &owner).await?;
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_delta_conv4_slots_bf16::TYPED);
        // SAFETY: the checked even slab contains both disjoint rows for every
        // possible selector. The write guard covers both, including the read.
        unsafe {
            kernel
                .write_into(
                    &[index, input, weight],
                    &mut [self, &mut output],
                    &[],
                    &(),
                    |i, o, _| {
                        Ok(DeltaConvSlotsArgs {
                            slot: Global::new(i[0].dense::<u32>()?),
                            input: Global::new(i[1].dense::<BF16>()?),
                            weight: Global::new(i[2].dense::<f32>()?),
                            history: Global::new_mut(o[0].dense::<BF16>()?),
                            output: Global::new_mut(o[1].dense::<BF16>()?),
                            channels,
                            slots,
                        })
                    },
                )
                .await?;
        }
        Ok(output.into_tensor())
    }

    /// One F32 `[1,H,1,128]` readout using the same operands and arithmetic
    /// as [`Tensor::try_cached_gated_delta_step`]. The `[2*lanes,H*128*128]`
    /// slab uses the same U32 selector and partner as [`Self::delta_conv4_slots`].
    pub async fn gated_delta_slots128(
        &mut self,
        index: &Tensor,
        key: &Tensor,
        query: &Tensor,
        value: &Tensor,
        decay: &Tensor,
        beta: &Tensor,
    ) -> Result<Tensor> {
        ensure!(key.layout().rank() == 4, "expected a gated-delta key");
        let h = key.layout().dim(1);
        let k = [1, h, 128, 1];
        let v = [1, h, 1, 128];
        let f = [1, h, 1, 1];
        ensure!(
            h > 0
                && [key, query, value, decay, beta]
                    .into_iter()
                    .zip([k, k, v, f, f])
                    .all(|(t, dims)| dense(t, DType::F32, &dims)),
            "invalid one-token recurrence"
        );
        let heads = u32::try_from(h)?;
        let slots = self.slot_count(
            index,
            DType::F32,
            h.checked_mul(128 * 128)
                .ok_or_else(|| anyhow::anyhow!("state overflow"))?,
        )?;
        let owner = self.device().to_owned();
        let mut output = TensorMut::full(0f32, &v, &owner).await?;
        let kernel = Kernel::new(&owner, &TRANSFORMER, &clumsy_gated_delta_slots128_f32::TYPED);
        // SAFETY: all inputs are dense, initialized and shape-checked. The slab
        // write guard is exclusive and only the disjoint partner is updated.
        unsafe {
            kernel
                .write_into(
                    &[index, key, query, value, decay, beta],
                    &mut [self, &mut output],
                    &[],
                    &(),
                    |i, o, _| {
                        Ok(GatedDeltaSlotsArgs {
                            slot: Global::new(i[0].dense::<u32>()?),
                            key: Global::new(i[1].dense::<f32>()?),
                            query: Global::new(i[2].dense::<f32>()?),
                            value: Global::new(i[3].dense::<f32>()?),
                            decay: Global::new(i[4].dense::<f32>()?),
                            beta: Global::new(i[5].dense::<f32>()?),
                            state: Global::new_mut(o[0].dense::<f32>()?),
                            output: Global::new_mut(o[1].dense::<f32>()?),
                            heads,
                            slots,
                        })
                    },
                )
                .await?;
        }
        Ok(output.into_tensor())
    }
}
