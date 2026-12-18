//! Physical moment storage remains encoded during the native update.
use super::{
    AdamWCoefficients,
    AdamWConfig,
    OptimizerScalar,
};
use crate::storage::Allocation;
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
        let status = TensorMut::full(
            0u8,
            &[parameter.numel().div_ceil(bnb8::BLOCK)],
            &parameter.device().to_owned(),
        )
        .await?;
        {
            let mut values = vec![parameter.as_tensor()];
            values.extend(moments.components());
            values.push(status.as_tensor());
            if let Some(master) = master.as_deref() {
                values.push(master.as_tensor());
            }
            let mut writes = values
                .iter()
                .map(|value| value.storage().write())
                .collect::<Result<Vec<_>>>()?;
            let source = gradient.storage().read()?;
            let len = parameter.numel() as u64;
            let use_master = u32::from(master.is_some());
            let gradient_bf16 = u32::from(gradient.dtype() == DType::BF16);
            let offset = (gradient.start_offset() * gradient.dtype().size_in_bytes()) as u64;
            macro_rules! dispatch {($($dtype:pat=>$ty:ty),+ $(,)?)=>{match parameter.dtype() {
                $($dtype=><$ty as RegisteredLaunch>::run(&mut writes,&source,len,use_master,gradient_bf16,offset,self.coefficients),)+
                _=>anyhow::bail!("BNB8 parameter dtype is not registered"),
            }};}
            crate::capabilities::runtime_scalars!(dispatch)?;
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
    fn run(
        writes: &mut [std::cell::RefMut<'_, Allocation>],
        source: &Allocation,
        len: u64,
        use_master: u32,
        gradient_bf16: u32,
        offset: u64,
        coefficients: AdamWCoefficients,
    ) -> Result<()>;
}
impl<T> RegisteredLaunch for T {
    default fn run(
        _writes: &mut [std::cell::RefMut<'_, Allocation>],
        _source: &Allocation,
        _len: u64,
        _use_master: u32,
        _gradient_bf16: u32,
        _offset: u64,
        _coefficients: AdamWCoefficients,
    ) -> Result<()> {
        anyhow::bail!("BNB8 parameter dtype has no registered native kernel")
    }
}
impl<T: TensorElement> RegisteredLaunch for T
where
    Bnb8Args<T>: clumsy_compute::Entry,
    f32: CastImpl<T>,
{
    fn run(
        writes: &mut [std::cell::RefMut<'_, Allocation>],
        source: &Allocation,
        len: u64,
        use_master: u32,
        gradient_bf16: u32,
        offset: u64,
        coefficients: AdamWCoefficients,
    ) -> Result<()> {
        launch::<T>(writes, source, len, use_master, gradient_bf16, offset, coefficients)
    }
}
fn packet<T>(
    p: &[u64],
    gradient: u64,
    len: u64,
    use_master: u32,
    gradient_bf16: u32,
    coefficients: AdamWCoefficients,
) -> Bnb8Args<T> {
    Bnb8Args {
        parameter: Global::new_mut(p[0] as *mut T),
        first: Global::new_mut(p[1] as *mut u8),
        second: Global::new_mut(p[2] as *mut u8),
        first_scale: Global::new_mut(p[3] as *mut f32),
        second_scale: Global::new_mut(p[4] as *mut f32),
        status: Global::new_mut(p[5] as *mut u8),
        master: Global::new_mut(if use_master != 0 {
            p[6] as *mut f32
        } else {
            core::ptr::null_mut()
        }),
        gradient: Global::new(gradient as *const u8),
        len,
        use_master,
        gradient_bf16,
        coefficients,
    }
}
fn launch<T: TensorElement>(
    writes: &mut [std::cell::RefMut<'_, Allocation>],
    source: &Allocation,
    len: u64,
    use_master: u32,
    gradient_bf16: u32,
    offset: u64,
    coefficients: AdamWCoefficients,
) -> Result<()>
where
    Bnb8Args<T>: clumsy_compute::Entry,
    f32: CastImpl<T>,
{
    match source {
        #[cfg(feature = "dynamic")]
        Allocation::Dynamic(_) => anyhow::bail!("dynamic backend does not provide BNB8 optimization"),
        Allocation::Cpu(source) => {
            let pointers = writes
                .iter_mut()
                .map(|value| match &mut **value {
                    Allocation::Cpu(value) => Ok(value.as_mut_ptr() as u64),
                    #[allow(unreachable_patterns)]
                    _ => anyhow::bail!("BNB8 backend mismatch"),
                })
                .collect::<Result<Vec<_>>>()?;
            // SAFETY: `validate` checked dtypes/shapes, contiguity, zero-origin writable state and no aliasing;
            // `writes` follows `packet`'s order (status is a fresh zero-filled grid) and the gradient offset is
            // applied.
            unsafe {
                packet::<T>(
                    &pointers,
                    source.as_ptr() as u64 + offset,
                    len,
                    use_master,
                    gradient_bf16,
                    coefficients,
                )
                .dispatch();
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Allocation::Cuda(source) => {
            let device = source.device.clone();
            device.context().bind_to_thread()?;
            let stream = device.stream();
            let mut guards = Vec::with_capacity(writes.len());
            let mut pointers = Vec::with_capacity(writes.len());
            for value in writes {
                let Allocation::Cuda(value) = &mut **value else {
                    anyhow::bail!("BNB8 backend mismatch")
                };
                let (pointer, guard) = value.write();
                pointers.push(pointer);
                guards.push(guard);
            }
            let (source, _source) = source.read();
            let args = packet::<T>(&pointers, source + offset, len, use_master, gradient_bf16, coefficients);
            // SAFETY: `validate` checked dtypes/shapes, contiguity, zero-origin writable state and no aliasing on this
            // device; `pointers` follows `packet`'s order (status is fresh and zero-filled) and guards outlive the
            // enqueue.
            unsafe {
                device
                    .modules()
                    .borrow_mut()
                    .launch(&clumsy_kernels::OPTIM, stream, &args.kernel(), &args, &())?;
            }
            device.context().check_err()?;
            Ok(())
        }
        #[cfg(feature = "hip")]
        Allocation::Hip(source) => {
            let device = source.device.clone();
            device.context().bind_to_thread()?;
            let stream = device.stream();
            let mut guards = Vec::with_capacity(writes.len());
            let mut pointers = Vec::with_capacity(writes.len());
            for value in writes {
                let Allocation::Hip(value) = &mut **value else {
                    anyhow::bail!("BNB8 backend mismatch")
                };
                let (pointer, guard) = value.write();
                pointers.push(pointer);
                guards.push(guard);
            }
            let (source, _source) = source.read();
            let args = packet::<T>(&pointers, source + offset, len, use_master, gradient_bf16, coefficients);
            // SAFETY: `validate` checked dtypes/shapes, contiguity, zero-origin writable state and no aliasing on this
            // device; `pointers` follows `packet`'s order (status is fresh and zero-filled) and guards outlive the
            // enqueue.
            unsafe {
                device
                    .modules()
                    .borrow_mut()
                    .launch(&clumsy_kernels::OPTIM, stream, &args.kernel(), &args, &())?;
            }
            device.context().check_err()?;
            Ok(())
        }
    }
}
