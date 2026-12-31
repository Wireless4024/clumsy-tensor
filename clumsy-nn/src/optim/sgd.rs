use super::*;
use clumsy_tensor::optim::SgdUpdate;

binding!(velocity: Option<Rc<str>>);

/// Momentum SGD with coupled weight decay, exact typed configuration, and named
/// velocity buffers. Missing gradients skip all state and decay; present zeros
/// update normally. State/counters restore into retained owners just as in AdamW.
/// Momentum zero is ordinary SGD; dampening and Nesterov are not part of this API.
pub struct Sgd<T = f32>(State<T, SgdConfig<T>, Binding, TensorMut>);
optimizer!(Sgd, SgdConfig);

impl<T: OptimizerElement + Serialize + DeserializeOwned> Sgd<T> {
    pub fn velocity(&self, name: &str) -> Result<&Tensor> {
        Ok(self.0.buffers(name)?.as_tensor())
    }
}

impl<T: OptimizerElement + Serialize + DeserializeOwned> Algorithm<T> for SgdConfig<T> {
    const KEY: &'static str = "sgd";
    const NAME: &'static str = "SGD";
    const ID: &'static str = "clumsy.optim.sgd";
    const VERSION: u32 = 2;
    type Update = (Tensor, SgdUpdate<T>);
    single_buffer!(velocity);

    async fn prepare(&self, slot: &Slot<TensorMut>, value: &Tensor, _: u64) -> Result<Self::Update> {
        let value = clumsy_tensor::optim::prepare_gradient::<T>(slot.variable.tensor(), value).await?;
        let update = SgdUpdate::new(self)?;
        update.validate(&slot.variable.mutable(), &slot.state, &value)?;
        Ok((value, update))
    }

    async fn apply(
        slot: &mut Slot<TensorMut>,
        (gradient, update): Self::Update,
        _: Option<&TransferQueue>,
        _: Option<state::MeshStep<'_>>,
    ) -> Result<()> {
        update
            .apply(&mut slot.variable.mutable(), &mut slot.state, &gradient)
            .await
    }
}
