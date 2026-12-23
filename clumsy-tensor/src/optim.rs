//! Validated, nondifferentiable mutation over existing TensorMut owners.
use crate::storage::Allocation;
use crate::{
    DType,
    Result,
    Tensor,
    TensorError,
    TensorMut,
};
use clumsy_compute::memory::Global;
use clumsy_kernels::optim::AdamWCoefficients;
pub use clumsy_kernels::optim::AdamWConfig;
use clumsy_kernels::optim::arguments::AdamWArgs;
mod bnb8;
pub mod newton_cg;
mod typed;
pub use bnb8::{
    Bnb8AdamWUpdate,
    Bnb8Moments,
};
pub use clumsy_kernels::optim::{
    OptimizerScalar,
    SgdConfig,
};
pub use typed::{
    OptimizerElement,
    SgdUpdate,
    TypedAdamWUpdate,
    prepare_gradient,
    validate_dense_state,
};

/// AdamW over an explicit parameter list, owning both moment buffers and the update
/// count. Each `step` takes gradients aligned with the parameters, in any dense view;
/// finish every backward that reads the old parameter values before calling it.
pub struct AdamWOptimizer<T: OptimizerElement> {
    config: AdamWConfig<T>,
    moments: Vec<(TensorMut, TensorMut)>,
    updates: u64,
}
impl<T: OptimizerElement> AdamWOptimizer<T> {
    /// Validate the configuration and allocate zero moments beside every parameter.
    pub async fn new(config: AdamWConfig<T>, parameters: &[TensorMut]) -> Result<Self> {
        use crate::DTypeCapabilities;
        TypedAdamWUpdate::<T>::new(&config, 1)?;
        let mut moments = Vec::with_capacity(parameters.len());
        for parameter in parameters {
            anyhow::ensure!(
                parameter.format().supports_optimizer_dtype(T::DTYPE),
                "unsupported AdamW parameter/working dtype pair {:?}/{:?}",
                parameter.dtype(),
                T::DTYPE
            );
            let dims = parameter.layout().dims().collect::<Vec<_>>();
            let device = parameter.device().to_owned();
            moments.push((
                zero_state(T::DTYPE, &dims, &device).await?,
                zero_state(T::DTYPE, &dims, &device).await?,
            ));
        }
        Ok(Self {
            config,
            moments,
            updates: 0,
        })
    }
    pub fn updates(&self) -> u64 {
        self.updates
    }
    pub fn config(&self) -> &AdamWConfig<T> {
        &self.config
    }
    /// Change the step size for subsequent updates without resetting the moments.
    pub fn set_learning_rate(&mut self, learning_rate: T) {
        self.config.learning_rate = learning_rate;
    }
    /// One bias-corrected update of every parameter in place. A failure leaves the
    /// update count unchanged; parameters updated before the failure keep their new values.
    pub async fn step(&mut self, parameters: &mut [TensorMut], gradients: &[Tensor]) -> Result<()> {
        anyhow::ensure!(
            parameters.len() == self.moments.len() && gradients.len() == self.moments.len(),
            "AdamW step requires one parameter and one gradient per optimizer slot"
        );
        let update = TypedAdamWUpdate::<T>::new(&self.config, self.updates + 1)?;
        for ((parameter, (first, second)), gradient) in
            parameters.iter_mut().zip(self.moments.iter_mut()).zip(gradients)
        {
            let gradient = prepare_gradient::<T>(parameter.as_tensor(), gradient).await?;
            update.apply(parameter, first, second, &gradient).await?;
        }
        self.updates += 1;
        Ok(())
    }
}

/// Allocate an initialized, untracked buffer in a registered working dtype.
pub async fn zero_state(dtype: DType, shape: &[usize], device: &crate::Device) -> Result<TensorMut> {
    use crate::DTypeCapabilities;
    anyhow::ensure!(
        dtype.default_optimizer_dtype() == Some(dtype),
        "unsupported optimizer state dtype {dtype:?}"
    );
    let services = crate::capabilities::working_services(dtype).expect("registered working dtype");
    services
        .zeros_on(&crate::DynLayout::contiguous(shape)?, device, None)
        .await
}

/// Prepared F32 AdamW coefficients for one parameter's next update. State and
/// gradient use exact matching shapes/devices; writable owners remain dense.
/// Gradient must be contiguous (a nonzero readable offset is allowed). All
/// four roles must use disjoint storage. Numerical values are not finite-checked.
#[derive(Clone, Copy, Debug)]
pub struct AdamWUpdate {
    coefficients: AdamWCoefficients,
}
impl AdamWUpdate {
    pub fn new(config: &AdamWConfig, update_count: u64) -> Result<Self> {
        Ok(Self {
            coefficients: config.prepare(update_count)?,
        })
    }
    /// Preflight storage contracts and borrow availability without changing values.
    /// An optimizer can validate every parameter before beginning any updates.
    pub fn validate(
        &self,
        parameter: &TensorMut,
        first: &TensorMut,
        second: &TensorMut,
        gradient: &Tensor,
    ) -> Result<()> {
        crate::capture::reject("AdamW mutation")?;
        let values = [parameter.as_tensor(), first.as_tensor(), second.as_tensor(), gradient];
        for (i, value) in values.iter().enumerate() {
            if value.dtype() != DType::F32 {
                return Err(TensorError::DType {
                    expected: DType::F32,
                    actual: value.dtype(),
                }
                .into());
            }
            if !value.device().same_device(&parameter.device()) {
                return Err(TensorError::BackendMismatch.into());
            }
            if !value.layout().dims().eq(parameter.layout().dims()) {
                return Err(TensorError::ShapeMismatch.into());
            }
            if !value.layout().is_contiguous() {
                return Err(TensorError::NonContiguous.into());
            }
            if values[..i].iter().any(|old| old.shares_storage(value)) {
                return Err(TensorError::AliasedMutation.into());
            }
        }
        anyhow::ensure!(
            !first.requires_grad() && !second.requires_grad(),
            "AdamW moments must be untracked"
        );
        let _parameter = parameter.storage().write()?;
        let _first = first.storage().write()?;
        let _second = second.storage().write()?;
        let _gradient = gradient.storage().read()?;
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(device) = parameter.device()
            && parameter.numel() != 0
        {
            let args = AdamWArgs {
                parameter: Global::new_mut(core::ptr::null_mut()),
                first: Global::new_mut(core::ptr::null_mut()),
                second: Global::new_mut(core::ptr::null_mut()),
                gradient: Global::new(core::ptr::null::<f32>().wrapping_add(gradient.start_offset())),
                len: gradient.numel() as u64,
                coefficients: self.coefficients,
            };
            crate::execution::dynamic::planned_kernel::<f32, _>(
                device,
                &clumsy_kernels::OPTIM,
                args.kernel(),
                args,
                &[1, 2, 3, 0],
                gradient.numel(),
            )?;
        }
        Ok(())
    }
    /// Update parameter/moments in place on supported CPU/GPU owners. Existing aliases and
    /// TensorIds survive. Complete any backward using old values before calling.
    /// GPU submission follows the owner stream/queue; backend failures do not promise rollback.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "clumsy_tensor::optim::apply"))]
    pub async fn apply(
        &self,
        parameter: &mut TensorMut,
        first: &mut TensorMut,
        second: &mut TensorMut,
        gradient: &Tensor,
    ) -> Result<()> {
        self.validate(parameter, first, second, gradient)?;
        #[cfg(feature = "dynamic")]
        if let crate::DeviceRef::Dynamic(_) = parameter.device() {
            use crate::operation::kernel::Kernel;
            let owner = parameter.device().to_owned();
            let entry = clumsy_kernels::optim::exports::clumsy_adamw_f32::TYPED;
            let kernel = Kernel::new(&owner, &clumsy_kernels::OPTIM, &entry);
            let mut writable = parameter.untracked_alias();
            let gradient = gradient.detach();
            // SAFETY: validate checked four disjoint contiguous F32 arrays. Each
            // job updates its own three initialized values. The read binding
            // applies the gradient origin and all leases cover submission.
            return unsafe {
                kernel
                    .write_into(
                        &[&gradient],
                        &mut [&mut writable, first, second],
                        &[],
                        &(),
                        |inputs, outputs, _| {
                            Ok(AdamWArgs {
                                parameter: Global::new_mut(outputs[0].dense()?),
                                first: Global::new_mut(outputs[1].dense()?),
                                second: Global::new_mut(outputs[2].dense()?),
                                gradient: Global::new(inputs[0].dense()?),
                                len: gradient.numel() as u64,
                                coefficients: self.coefficients,
                            })
                        },
                    )
                    .await
            };
        }
        crate::profiling::range(c"clumsy.optim.adamw", parameter.numel() as u64, || {
            let mut p = parameter.storage().write()?;
            let mut m = first.storage().write()?;
            let mut v = second.storage().write()?;
            let g = gradient.storage().read()?;
            let len = parameter.numel() as u64;
            match (&mut *p, &mut *m, &mut *v, &*g) {
                (Allocation::Cpu(p), Allocation::Cpu(m), Allocation::Cpu(v), Allocation::Cpu(g)) => {
                    let args = AdamWArgs {
                        parameter: Global::new_mut(p.as_mut_ptr().cast()),
                        first: Global::new_mut(m.as_mut_ptr().cast()),
                        second: Global::new_mut(v.as_mut_ptr().cast()),
                        gradient: Global::new(g.as_ptr().cast::<f32>().wrapping_add(gradient.start_offset())),
                        len,
                        coefficients: self.coefficients,
                    };
                    // SAFETY: `validate` checked four F32, contiguous, equally shaped and non-aliased storages;
                    // TensorMut values are zero-origin, the gradient offset is applied, and the write/read guards are
                    // held.
                    unsafe {
                        args.dispatch();
                    }
                    Ok(())
                }
                #[cfg(feature = "cuda")]
                (Allocation::Cuda(p), Allocation::Cuda(m), Allocation::Cuda(v), Allocation::Cuda(g)) => {
                    if len == 0 {
                        return Ok(());
                    }
                    let device = p.device.clone();
                    let stream = device.stream();
                    device.context().bind_to_thread()?;
                    {
                        let (parameter, _p_guard) = p.write();
                        let (first, _m_guard) = m.write();
                        let (second, _v_guard) = v.write();
                        let (source, _g_guard) = g.read();
                        let args = AdamWArgs {
                            parameter: Global::new_mut(parameter as *mut f32),
                            first: Global::new_mut(first as *mut f32),
                            second: Global::new_mut(second as *mut f32),
                            gradient: Global::new(
                                (source + (gradient.start_offset() * size_of::<f32>()) as u64) as *const f32,
                            ),
                            len,
                            coefficients: self.coefficients,
                        };
                        // SAFETY: `validate` checked four F32, contiguous, equally shaped and non-aliased storages on
                        // this device; TensorMut values are zero-origin, the gradient offset is applied, and guards
                        // outlive the enqueue.
                        unsafe {
                            device.modules().borrow_mut().launch(
                                &clumsy_kernels::OPTIM,
                                stream,
                                &args.kernel(),
                                &args,
                                &(),
                            )?;
                        }
                    }
                    device.context().check_err()?;
                    Ok(())
                }
                #[cfg(feature = "hip")]
                (Allocation::Hip(p), Allocation::Hip(m), Allocation::Hip(v), Allocation::Hip(g)) => {
                    if len == 0 {
                        return Ok(());
                    }
                    let device = p.device.clone();
                    let stream = device.stream();
                    device.context().bind_to_thread()?;
                    {
                        let (parameter, _p_guard) = p.write();
                        let (first, _m_guard) = m.write();
                        let (second, _v_guard) = v.write();
                        let (source, _g_guard) = g.read();
                        let args = AdamWArgs {
                            parameter: Global::new_mut(parameter as *mut f32),
                            first: Global::new_mut(first as *mut f32),
                            second: Global::new_mut(second as *mut f32),
                            gradient: Global::new(
                                (source + (gradient.start_offset() * size_of::<f32>()) as u64) as *const f32,
                            ),
                            len,
                            coefficients: self.coefficients,
                        };
                        // SAFETY: `validate` checked four F32, contiguous, equally shaped and non-aliased storages on
                        // this device; TensorMut values are zero-origin, the gradient offset is applied, and guards
                        // outlive the enqueue.
                        unsafe {
                            device.modules().borrow_mut().launch(
                                &clumsy_kernels::OPTIM,
                                stream,
                                &args.kernel(),
                                &args,
                                &(),
                            )?;
                        }
                    }
                    device.context().check_err()?;
                    Ok(())
                }
                #[cfg(any(feature = "cuda", feature = "hip", feature = "dynamic"))]
                _ => Err(TensorError::BackendMismatch.into()),
            }
        })
    }
}
