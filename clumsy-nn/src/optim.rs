//! Typed optimizers over frozen selections of canonical parameter handles.
use crate::{
    DType,
    DTypeCapabilities,
    Held,
    Init,
    NamedVar,
    ParameterPolicy,
    Parameters,
    Result,
    Tensor,
    TensorMut,
    TransferQueue,
    VarBuilder,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::mesh::{
    GradientPlacement,
    MeshCoord,
    SemanticPlan,
    World,
};
pub use clumsy_tensor::optim::{
    AdamWConfig,
    SgdConfig,
};
use clumsy_tensor::optim::{
    Bnb8AdamWUpdate,
    Bnb8Moments,
    OptimizerElement,
    TypedAdamWUpdate as AdamWUpdate,
};
use serde::de::DeserializeOwned;
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    collections::BTreeMap,
    marker::PhantomData,
    rc::Rc,
};
mod state;
use state::{
    Algorithm,
    Slot,
    State,
    UpdateShard,
};

// The state fields are siblings of the parameter fields on disk. Keep
// deny_unknown_fields on the entire object (serde flatten cannot do that).
macro_rules! binding {
    ($($field:ident: $ty:ty),+ $(,)?) => {
        #[derive(Clone, PartialEq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub(super) struct Binding {
            name: Rc<str>,
            shape: Box<[usize]>,
            dtype: DType,
            gradient_dtype: Option<DType>,
            policy: ParameterPolicy,
            $($field: $ty,)+
        }
        impl state::Binding for Binding {
            fn name(&self) -> &str { &self.name }
            fn policy(&self) -> &ParameterPolicy { &self.policy }
            fn gradient_dtype(&self) -> Option<DType> { self.gradient_dtype }
        }
    };
}

macro_rules! controls {
    () => {
        fn controls(&self) -> StepControls<T> {
            StepControls {
                learning_rate: self.learning_rate,
                weight_decay: self.weight_decay,
            }
        }
        fn configured(mut self, controls: StepControls<T>) -> Result<Self> {
            self.learning_rate = controls.learning_rate;
            self.weight_decay = controls.weight_decay;
            self.validate()?;
            Ok(self)
        }
    };
}

// Expose the same operations without exposing the storage types or a public
// extension trait. Only the optimizer that owns a buffer offers its accessor.
macro_rules! optimizer {
    ($name:ident, $config:ident) => {
        impl $name<f32> {
            /// Construct with F32 working precision.
            pub fn new(
                parameters: Parameters,
                config: $config,
                variables: VarBuilder,
            ) -> impl Future<Output = Result<Self>> {
                Self::new_typed(parameters, config, variables)
            }
        }
        impl<T: OptimizerElement + Serialize + DeserializeOwned> $name<T> {
            /// Fresh state needs an initializing builder and no partial state. Existing
            /// metadata forces strict lookup, retaining the saved storage options.
            /// Resume checks precision, configuration, schedules, names, aliases,
            /// policies, shapes, physical bindings and the incomplete-update marker.
            /// Old schemas are not migrated. Restore model and optimizer together.
            pub fn new_typed(
                parameters: Parameters,
                config: $config<T>,
                variables: VarBuilder,
            ) -> impl Future<Output = Result<Self>> {
                Self::new_scheduled(parameters, config, StepSchedules::default(), variables)
            }
            pub async fn new_scheduled(
                parameters: Parameters,
                config: $config<T>,
                schedules: StepSchedules<T>,
                variables: VarBuilder,
            ) -> Result<Self> {
                State::new(parameters, config, schedules, variables, None, None)
                    .await
                    .map(Self)
            }
            pub fn parameters(&self) -> &Parameters {
                &self.0.parameters
            }
            pub fn config(&self) -> Result<$config<T>> {
                Ok(self.0.record()?.config)
            }
            pub fn schedules(&self) -> Result<StepSchedules<T>> {
                Ok(self.0.record()?.schedules)
            }
            pub fn last_controls(&self) -> Result<Option<StepControls<T>>> {
                Ok(self.0.record()?.last_controls)
            }
            pub async fn next_controls(&self) -> Result<StepControls<T>> {
                self.0.record()?.next_controls().await
            }
            pub fn step_count(&self) -> Result<u64> {
                Ok(self.0.record()?.step)
            }
            pub fn parameter_update_count(&self, name: &str) -> Result<u64> {
                let index = self.0.index(name)?;
                Ok(self.0.record()?.updates[index])
            }
            pub fn set_schedules(&mut self, schedules: StepSchedules<T>) -> Result<()> {
                self.0.change(|record| {
                    record.schedules = schedules;
                    Ok(())
                })
            }
            pub fn set_learning_rate(&mut self, learning_rate: T) -> Result<()> {
                self.0.change(|record| {
                    ensure!(
                        record.schedules.learning_rate.is_none(),
                        "learning rate is scheduled; replace or clear its schedule"
                    );
                    record.config.learning_rate = learning_rate;
                    Ok(())
                })
            }
            pub fn set_weight_decay(&mut self, weight_decay: T) -> Result<()> {
                self.0.change(|record| {
                    ensure!(
                        record.schedules.weight_decay.is_none(),
                        "weight decay is scheduled; replace or clear its schedule"
                    );
                    record.config.weight_decay = weight_decay;
                    Ok(())
                })
            }
            /// Look up gradients by the retained parameters' actual TensorIds. This does
            /// not clear GradStore; call reset explicitly between accumulation windows.
            pub async fn step(&mut self, gradients: &clumsy_tensor::GradStore) -> Result<usize> {
                gradients.check_valid()?;
                self.step_with(async |parameter| Ok(gradients.get(parameter.tensor())?.cloned()))
                    .await
            }
            /// Supply gradients explicitly on the selected execution owner.
            /// The callback is called once for each active parameter during preflight.
            /// Shape/type/device/alias/borrow/count errors precede all parameter writes.
            /// Strided gradients are explicitly copied to dense temporary storage; dense
            /// gradients retain their existing backing. Returns parameters updated.
            pub fn step_with(
                &mut self,
                gradient: impl AsyncFnMut(&NamedVar) -> Result<Option<Tensor>>,
            ) -> impl Future<Output = Result<usize>> {
                self.0.step_with(gradient)
            }
        }
    };
}

// SGD and Muon each own one working-precision buffer per whole parameter.
macro_rules! single_buffer {
    ($field:ident) => {
        const SUFFIXES: &'static [&'static str] = &[stringify!($field)];
        type Binding = Binding;
        type Plan = ();
        type Buffers = TensorMut;
        controls!();

        fn bind(
            p: &crate::SelectedParameter,
            variables: &VarBuilder,
            _: Option<AdamWOptions>,
            _: Option<UpdateShard>,
        ) -> Result<(Binding, ())> {
            let variable = p.variable();
            ensure!(
                !variable.held().is_some_and(Held::is_cut),
                "{} parameter {} holds a part of a larger value, but the optimizer requires the whole value",
                Self::NAME,
                p.name()
            );
            let policy = p.resolved_policy();
            let $field = policy
                .enabled
                .then(|| variables.resolve(&moment(p.name(), stringify!($field))))
                .transpose()?;
            Ok((
                Binding {
                    name: variable.shared_name(),
                    shape: variable.tensor().layout().dims().collect(),
                    dtype: variable.tensor().dtype(),
                    gradient_dtype: p.resolved_gradient_dtype()?,
                    policy,
                    $field,
                },
                (),
            ))
        }
        async fn load(
            _: &NamedVar,
            binding: &Binding,
            (): (),
            variables: &VarBuilder,
            fresh: bool,
        ) -> Result<TensorMut> {
            variables
                .request_buffer_mut(
                    &binding.shape,
                    &moment(&binding.name, stringify!($field)),
                    fresh.then_some(Init::Zeros),
                )
                .await
        }
        fn buffers(state: &TensorMut) -> impl Iterator<Item = &Tensor> {
            std::iter::once(state.as_tensor())
        }
    };
}

mod adamw;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use adamw::PreparedStep;
pub use adamw::{
    AdamW,
    GradientBytes,
};
mod sgd;
pub use sgd::Sgd;
mod newton;
pub use clumsy_tensor::optim::newton_cg::{
    NewtonCgConfig,
    NewtonCgReport,
    NewtonCgStatus,
};
pub use newton::NewtonCg;
mod schedule;
pub use schedule::{
    Schedule,
    SchedulePoint,
    StepControls,
    StepSchedules,
};
mod muon;
pub use muon::{
    Muon,
    MuonConfig,
};
mod policy;
pub use policy::{
    AdamWOptions,
    MasterWeights,
    MomentFormat,
    MomentPolicy,
};
mod gradients;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gradients::all_finite;
pub use gradients::{
    ClippedGradients,
    clip_grad_norm,
};

fn moment(name: &str, suffix: &str) -> String {
    format!("parameters.{name}.{suffix}")
}
fn reject_capture() -> Result<()> {
    clumsy_tensor::capture::reject("optimizer state mutation")?;
    Ok(())
}
