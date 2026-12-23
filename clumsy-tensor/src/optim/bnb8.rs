//! Physical moment storage remains encoded during the native update.
use super::{
    AdamWCoefficients,
    AdamWConfig,
    OptimizerScalar,
};
use crate::operation::kernel::Kernel;
use crate::{
    DType,
    DTypeCapabilities,
    Device,
    Result,
    Tensor,
    TensorElement,
    TensorMut,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::{
    CastImpl,
    memory::Global,
};
use clumsy_kernels::optim::bnb8::{
    self,
    Bnb8Args,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;

/// Four independently named physical buffers. Codes are flattened canonical
/// row-major values; scales cover consecutive blocks of 256. Decode is an
/// explicit inspection operation, never a temporary used by optimizer steps.
///
/// For `N` elements, two U8 code arrays and two F32 scale arrays retain
/// `2*N + 8*ceil(N/256)` payload bytes, compared with `8*N` for dense F32 moments.
/// At 4,096 elements these are 8,320 and 32,768 bytes. These counts exclude
/// allocator overhead, parameters, gradients and any independent master weight.
/// Updates decode and re-encode each block without full-size decoded moments.
/// See <https://arxiv.org/abs/2110.02861> and the crate's third-party notices for
/// the method and codebook attribution.
#[derive(Clone, Debug)]
pub struct Bnb8Moments {
    pub first: TensorMut,
    pub second: TensorMut,
    pub first_scale: TensorMut,
    pub second_scale: TensorMut,
}
impl Bnb8Moments {
    pub const BLOCK: usize = bnb8::BLOCK;
    pub const CODEBOOK_SHA256: &'static str = bnb8::CODEBOOK_SHA256;
    pub async fn zeros(numel: usize, device: &Device) -> Result<Self> {
        let blocks = numel.div_ceil(Self::BLOCK);
        Ok(Self {
            first: TensorMut::full(127u8, &[numel], device).await?,
            second: TensorMut::full(0u8, &[numel], device).await?,
            first_scale: TensorMut::full(0f32, &[blocks], device).await?,
            second_scale: TensorMut::full(0f32, &[blocks], device).await?,
        })
    }
    pub fn components(&self) -> [&Tensor; 4] {
        [
            self.first.as_tensor(),
            self.second.as_tensor(),
            self.first_scale.as_tensor(),
            self.second_scale.as_tensor(),
        ]
    }
    pub async fn decode(&self) -> Result<(Tensor, Tensor)> {
        let numel = self.first.numel();
        self.validate(numel, &self.first.device().to_owned())?;
        let first = self.first.to_device(&Device::Cpu).await?;
        let second = self.second.to_device(&Device::Cpu).await?;
        let sm = self.first_scale.to_device(&Device::Cpu).await?;
        let sv = self.second_scale.to_device(&Device::Cpu).await?;
        let first = first.as_slice::<u8>()?;
        let second = second.as_slice::<u8>()?;
        let sm = sm.as_slice::<f32>()?;
        let sv = sv.as_slice::<f32>()?;
        ensure!(
            sm.iter()
                .chain(sv.iter())
                .all(|value| value.is_finite() && *value >= 0.),
            "invalid BNB8 inspection scale"
        );
        let m: Vec<_> = (0..numel)
            .map(|i| bnb8::decode_signed(first[i], sm[i / Self::BLOCK]))
            .collect();
        let v: Vec<_> = (0..numel)
            .map(|i| bnb8::decode_unsigned(second[i], sv[i / Self::BLOCK]))
            .collect();
        Ok((Tensor::from_slice(&m, &[numel])?, Tensor::from_slice(&v, &[numel])?))
    }
    fn validate(&self, numel: usize, device: &Device) -> Result<()> {
        for (i, value) in self.components().into_iter().enumerate() {
            let (dtype, len) = if i < 2 {
                (DType::U8, numel)
            } else {
                (DType::F32, numel.div_ceil(Self::BLOCK))
            };
            ensure!(
                value.dtype() == dtype && value.layout().dims().eq([len]),
                "BNB8 physical state dtype/extent mismatch"
            );
            ensure!(
                value.device().same_device(&device.as_ref()) && !value.requires_grad(),
                "BNB8 state owner/tracking mismatch"
            );
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Bnb8AdamWUpdate {
    coefficients: AdamWCoefficients,
}
impl Bnb8AdamWUpdate {
    pub fn new<T: OptimizerScalar>(config: &AdamWConfig<T>, count: u64) -> Result<Self> {
        Ok(Self {
            coefficients: T::fused_adamw(config, count).context("BNB8 moments require F32 optimizer arithmetic")??,
        })
    }
    /// Validate every physical buffer and original gradient before any copies.
    pub fn validate(
        &self,
        parameter: &TensorMut,
        master: Option<&TensorMut>,
        moments: &Bnb8Moments,
        gradient: &Tensor,
    ) -> Result<()> {
        crate::reject_capture("BNB8 optimizer mutation")?;
        ensure!(
            parameter
                .format()
                .supports_optimizer_state(DType::F32, crate::OptimizerStateFormat::Bnb8),
            "BNB8 native weights require a registered parameter kernel"
        );
        ensure!(
            matches!(gradient.dtype(), DType::F32 | DType::BF16),
            "BNB8 native gradients require F32 or BF16 storage"
        );
        ensure!(
            gradient.layout().dims().eq(parameter.layout().dims()),
            "BNB8 gradient shape mismatch"
        );
        moments.validate(parameter.numel(), &parameter.device().to_owned())?;
        if let Some(master) = master {
            ensure!(
                master.dtype() == DType::F32
                    && master.layout().dims().eq(parameter.layout().dims())
                    && !master.requires_grad(),
                "BNB8 master shape/dtype/tracking mismatch"
            );
        }
        let mut values = vec![parameter.as_tensor()];
        values.extend(moments.components());
        if let Some(master) = master {
            values.push(master.as_tensor());
        }
        values.push(gradient);
        for (i, value) in values.iter().enumerate() {
            value.storage().require_dense("BNB8 optimizer")?;
            ensure!(
                value.device().same_device(&parameter.device()) && value.layout().is_contiguous(),
                "BNB8 owner/layout mismatch"
            );
            ensure!(
                i + 1 == values.len() || value.start_offset() == 0,
                "BNB8 writable state must have zero origin"
            );
            ensure!(
                !values[..i].iter().any(|old| old.shares_storage(value)),
                "BNB8 state/gradient alias"
            );
        }
        let _writes = values[..values.len() - 1]
            .iter()
            .map(|value| value.storage().write())
            .collect::<Result<Vec<_>>>()?;
        let _read = gradient.storage().read()?;
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = parameter.device()
            && parameter.numel() != 0
        {
            macro_rules! offer {($($dtype:pat=>$ty:ty),+ $(,)?)=>{match parameter.dtype() {
                $($dtype=><$ty as RegisteredLaunch>::offer(device, gradient, master.is_some(), self.coefficients),)+
                _=>anyhow::bail!("BNB8 parameter dtype is not registered"),
            }};}
            crate::capabilities::runtime_scalars!(offer)?;
            let blocks = gradient.numel().div_ceil(bnb8::BLOCK);
            let status = clumsy_kernels::data::arguments::FillArgs::new(core::ptr::null_mut(), blocks, 0u8);
            crate::execution::dynamic::planned_kernel::<u8, _>(
                device,
                &crate::data::DATA,
                status.kernel(),
                status,
                &[0],
                blocks,
            )?;
        }
        Ok(())
    }
    /// Native update with O(ceil(n/256)) status storage, no decoded moment arrays.
    /// Status is always checked before success. Failure can leave partial state;
    /// checkpoint coordinators must retain their incomplete-update marker.
    pub async fn apply(
        &self,
        parameter: &mut TensorMut,
        master: Option<&mut TensorMut>,
        moments: &mut Bnb8Moments,
        gradient: &Tensor,
    ) -> Result<()> {
        self.validate(parameter, master.as_deref(), moments, gradient)?;
        if parameter.numel() == 0 {
            return Ok(());
        }
        let mut status = TensorMut::full(
            0u8,
            &[parameter.numel().div_ceil(bnb8::BLOCK)],
            &parameter.device().to_owned(),
        )
        .await?;
        {
            let mut writable = parameter.untracked_alias();
            let gradient = gradient.detach();
            let mut writes = vec![
                &mut writable,
                &mut moments.first,
                &mut moments.second,
                &mut moments.first_scale,
                &mut moments.second_scale,
                &mut status,
            ];
            writes.extend(master);
            macro_rules! dispatch {($($dtype:pat=>$ty:ty),+ $(,)?)=>{match parameter.dtype() {
                $($dtype=><$ty as RegisteredLaunch>::run(&mut writes, &gradient, self.coefficients),)+
                _=>anyhow::bail!("BNB8 parameter dtype is not registered"),
            }};}
            crate::capabilities::runtime_scalars!(dispatch).await?;
        }
        let status = status.to_device(&Device::Cpu).await?;
        ensure!(
            status.as_slice::<u8>()?.iter().all(|&value| value == 0),
            "BNB8 update encountered nonfinite values or an invalid scale; restore a complete checkpoint"
        );
        Ok(())
    }
}
// Admission and execution both specialize on Bnb8Args<T>: Entry through the same
// runtime scalar list. A new parameter kernel needs no second dtype switch.
trait RegisteredLaunch {
    #[cfg(feature = "dynamic")]
    fn offer(
        device: &crate::DynamicDevice,
        gradient: &Tensor,
        master: bool,
        coefficients: AdamWCoefficients,
    ) -> Result<()>;
    fn run<'a>(
        writes: &'a mut [&mut TensorMut],
        gradient: &'a Tensor,
        coefficients: AdamWCoefficients,
    ) -> LocalBoxFuture<'a, Result<()>>;
}
impl<T> RegisteredLaunch for T {
    #[cfg(feature = "dynamic")]
    default fn offer(_: &crate::DynamicDevice, _: &Tensor, _: bool, _: AdamWCoefficients) -> Result<()> {
        anyhow::bail!("BNB8 parameter dtype has no registered kernel")
    }
    default fn run<'a>(
        _: &'a mut [&mut TensorMut],
        _: &'a Tensor,
        _: AdamWCoefficients,
    ) -> LocalBoxFuture<'a, Result<()>> {
        async { anyhow::bail!("BNB8 parameter dtype has no registered kernel") }.boxed_local()
    }
}
impl<T: TensorElement> RegisteredLaunch for T
where
    Bnb8Args<T>: clumsy_compute::Entry,
    f32: CastImpl<T>,
{
    #[cfg(feature = "dynamic")]
    fn offer(
        device: &crate::DynamicDevice,
        gradient: &Tensor,
        master: bool,
        coefficients: AdamWCoefficients,
    ) -> Result<()> {
        let offset = gradient.start_offset() * gradient.dtype().size_in_bytes();
        let args = packet::<T>([0; 7], offset, gradient, master, coefficients);
        crate::execution::dynamic::planned_kernel::<T, _>(
            device,
            &clumsy_kernels::OPTIM,
            args.kernel(),
            args,
            &[1, 7, 0, 2, 3, 4, 5, 6],
            gradient.numel(),
        )
    }
    fn run<'a>(
        writes: &'a mut [&mut TensorMut],
        gradient: &'a Tensor,
        coefficients: AdamWCoefficients,
    ) -> LocalBoxFuture<'a, Result<()>> {
        async move {
            let owner = gradient.device().to_owned();
            let entry = <Bnb8Args<T> as clumsy_compute::Entry>::KERNEL;
            let kernel = Kernel::new(&owner, &clumsy_kernels::OPTIM, &entry);
            let master = writes.len() == 7;
            // Shader bindings cannot be null or alias another writable buffer.
            // When use_master is clear the kernel never touches this word.
            let scratch: &[usize] = match &owner {
                #[cfg(feature = "dynamic")]
                Device::Dynamic(_) if !master => &[size_of::<f32>()],
                _ => &[],
            };
            // SAFETY: validate checked initialized, disjoint dense state and the
            // gradient's actual dtype. dense() applies its origin before erasure.
            // Status is a fresh initialized byte per block, including the tail.
            unsafe {
                kernel
                    .write_into(&[gradient], writes, scratch, &(), |inputs, outputs, scratch| {
                        let source = if gradient.dtype() == DType::BF16 {
                            inputs[0].dense::<crate::BF16>()? as usize
                        } else {
                            inputs[0].dense::<f32>()? as usize
                        };
                        let addresses = [
                            outputs[0].dense::<T>()? as usize,
                            outputs[1].dense::<u8>()? as usize,
                            outputs[2].dense::<u8>()? as usize,
                            outputs[3].dense::<f32>()? as usize,
                            outputs[4].dense::<f32>()? as usize,
                            outputs[5].dense::<u8>()? as usize,
                            if master {
                                outputs[6].dense::<f32>()? as usize
                            } else if let Some(word) = scratch.first() {
                                word.pointer::<f32>()? as usize
                            } else {
                                0
                            },
                        ];
                        Ok(packet(addresses, source, gradient, master, coefficients))
                    })
                    .await
            }
        }
        .boxed_local()
    }
}
fn packet<T>(
    [parameter, first, second, first_scale, second_scale, status, master]: [usize; 7],
    source: usize,
    gradient: &Tensor,
    use_master: bool,
    coefficients: AdamWCoefficients,
) -> Bnb8Args<T> {
    Bnb8Args {
        parameter: Global::new_mut(parameter as *mut T),
        master: Global::new_mut(master as *mut f32),
        gradient: Global::new(source as *const u8),
        first: Global::new_mut(first as *mut u8),
        second: Global::new_mut(second as *mut u8),
        first_scale: Global::new_mut(first_scale as *mut f32),
        second_scale: Global::new_mut(second_scale as *mut f32),
        status: Global::new_mut(status as *mut u8),
        len: gradient.numel() as u64,
        use_master: u32::from(use_master),
        gradient_bf16: u32::from(gradient.dtype() == DType::BF16),
        coefficients,
    }
}
