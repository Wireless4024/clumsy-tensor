//! Generic Tensor bindings. Compute owns arithmetic identity, scalar config and reconstruction.
use crate::{
    DynModule,
    Literal,
    Module,
    ModuleImpl,
    ModuleRegistry,
    ModuleSpec,
    Result,
    SerializableModule,
    Signature,
    Tensor,
    VarBuilder,
};
use anyhow::ensure;
use clumsy_compute::ops::{
    self,
    OperationConfig,
    OperationConfigVisitor,
    ScalarConfigFamily,
};
use clumsy_tensor::operation::reduction;
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;
pub use ops::{
    EmptyConfig as Empty,
    PowiConfig,
    ScalarConfig,
};
use serde::{
    Deserialize,
    Serialize,
};

// These reusable numerical bindings pass their stored value by copy on each
// invocation. Copy belongs here, not on the metadata identity or owned contexts.
macro_rules! adapter {
    ($name:ident, $arity:expr, $input:ident, $op:ident, $body:expr) => {
        pub struct $name<Op: OperationConfig> {
            op: Op,
            config: Op::Config,
        }
        impl<Op: OperationConfig> $name<Op> {
            pub fn new(op: Op) -> Self {
                let config = op.config();
                Self { op, config }
            }
        }
        impl<Op: OperationConfig + Default> Default for $name<Op> {
            fn default() -> Self {
                Self::new(Op::default())
            }
        }
        impl<Op: OperationConfig + Copy> ModuleImpl for $name<Op> {
            type Parameters = [Tensor; $arity];
            type Output = Tensor;
            fn parameter_names() -> &'static [&'static str] {
                Op::INPUTS
            }
            fn output_names() -> &'static [&'static str] {
                Op::OUTPUTS
            }
            async fn forward_impl_t(&self, $input: &Self::Parameters, _train: bool) -> Result<Tensor> {
                ensure!(
                    Op::INPUTS.len() == $arity && Op::OUTPUTS.len() == 1,
                    "operation signature does not match Tensor adapter"
                );
                let $op = self.op;
                Ok($body)
            }
        }
        impl<Op: OperationConfig + Copy> SerializableModule for $name<Op>
        where
            Op::Config: Clone,
        {
            type Config = Op::Config;
            const KEY: &'static str = Op::KEY;
            const VERSION: u32 = Op::VERSION;
            fn config(&self) -> &Self::Config {
                &self.config
            }
            async fn load(config: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
                ensure!(
                    Op::INPUTS.len() == $arity && Op::OUTPUTS.len() == 1,
                    "operation arity does not match Tensor adapter"
                );
                Ok(Self {
                    op: Op::from_config(config.clone())?,
                    config,
                })
            }
        }
    };
}
adapter!(Unary, 1, x, op, x[0].apply(op).await?);
adapter!(Binary, 2, x, op, x[0].map_binary(&x[1], &op).await?);

/// Bind a parameter-explicit TensorOperation without adding a Tensor method or
/// a module-specific dispatcher. The operation owns its signature and config.
pub struct TensorOp<Op: OperationConfig, const N: usize> {
    op: Op,
    config: Op::Config,
}
impl<Op: OperationConfig, const N: usize> TensorOp<Op, N> {
    pub fn new(op: Op) -> Self {
        let config = op.config();
        Self { op, config }
    }
}
impl<Op, const N: usize> ModuleImpl for TensorOp<Op, N>
where
    Op: OperationConfig + Copy + clumsy_tensor::operation::TensorOperation<N, 1, Output = Tensor>,
{
    type Parameters = [Tensor; N];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        Op::INPUTS
    }
    fn output_names() -> &'static [&'static str] {
        Op::OUTPUTS
    }
    async fn forward_impl_t(&self, inputs: &Self::Parameters, _train: bool) -> Result<Tensor> {
        clumsy_tensor::operation::invoke(self.op, inputs).await
    }
}
impl<Op, const N: usize> SerializableModule for TensorOp<Op, N>
where
    Op: OperationConfig + Copy + clumsy_tensor::operation::TensorOperation<N, 1, Output = Tensor>,
    Op::Config: Clone,
{
    type Config = Op::Config;
    const KEY: &'static str = Op::KEY;
    const VERSION: u32 = Op::VERSION;
    fn config(&self) -> &Self::Config {
        &self.config
    }
    async fn load(config: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self {
            op: Op::from_config(config.clone())?,
            config,
        })
    }
}

/// Serialize a concrete compute operation without an NN-specific config type.
pub fn unary<Op: OperationConfig + Copy>(op: Op) -> Result<ModuleSpec>
where
    Op::Config: Clone,
{
    ensure!(
        Op::INPUTS.len() == 1 && Op::OUTPUTS.len() == 1,
        "unary binding requires one input and output"
    );
    ModuleSpec::typed::<Unary<Op>>(op.config())
}
pub fn binary<Op: OperationConfig + Copy>(op: Op) -> Result<ModuleSpec>
where
    Op::Config: Clone,
{
    ensure!(
        Op::INPUTS.len() == 2 && Op::OUTPUTS.len() == 1,
        "binary binding requires two inputs and one output"
    );
    ModuleSpec::typed::<Binary<Op>>(op.config())
}
// This catalogue selects Tensor-executable bindings, not another definition of
// the operations, their keys, numerical policy, or configuration layouts.
macro_rules! math_bindings {
    ($($adapter:ident: [$($op:ident),+]),+ $(,)?) => {
        $($(pub type $op = $adapter<ops::$op>;)+)+
        fn register_math(registry: &mut ModuleRegistry) -> Result<()> {
            $($(registry.register::<$op>()?;)+)+ Ok(())
        }
    };
}
math_bindings!(Binary:[Add,Sub,Mul,Div], Unary:[Neg,Abs,Sqr,Cube,Relu,Sign,Ceil,Floor,Round,
    Sqrt,Rsqrt,Recip,Exp,Log,Sigmoid,Silu,Tanh,Gelu,Sin,Cos]);

// Tensor-level contracts have their own replay identity. They must not fall
// through the generic pointwise Binary adapter and lose shape validation.
macro_rules! tensor_binary_bindings {
    ($($name:ident => $method:ident $(($option:expr))?, $key:literal);+ $(;)?) => { $(
        pub struct $name;
        impl ModuleImpl for $name {
            type Parameters = [Tensor; 2];
            type Output = Tensor;
            fn parameter_names() -> &'static [&'static str] { &["lhs", "rhs"] }
            async fn forward_impl_t(&self, [lhs, rhs]: &Self::Parameters, _train: bool) -> Result<Tensor> { lhs.$method(rhs $(, $option)?).await }
        }
        impl SerializableModule for $name {
            type Config = Empty;
            const KEY: &'static str = $key;
            fn config(&self) -> &Self::Config { &Empty {} }
            async fn load(_: Empty, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> { Ok(Self) }
        }
    )+
        fn register_tensor_binary(registry: &mut ModuleRegistry) -> Result<()> {
            $(registry.register::<$name>()?;)+ Ok(())
        }
    };
}
tensor_binary_bindings!(
    AddSameShape => add_same_shape, "clumsy.math.add_same_shape";
    SubSameShape => sub_same_shape, "clumsy.math.sub_same_shape";
    MulSameShape => mul_same_shape, "clumsy.math.mul_same_shape";
    DivSameShape => div_same_shape, "clumsy.math.div_same_shape";
    Matmul => matmul(None), "clumsy.nn.matmul";
);

struct BiasedMatmul;
impl ModuleImpl for BiasedMatmul {
    type Parameters = [Tensor; 3];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["lhs", "rhs", "bias"]
    }
    async fn forward_impl_t(&self, [lhs, rhs, bias]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        lhs.matmul(rhs, Some(bias)).await
    }
}
impl SerializableModule for BiasedMatmul {
    type Config = Empty;
    const KEY: &'static str = "clumsy.nn.matmul_bias";
    fn config(&self) -> &Self::Config {
        &Empty {}
    }
    async fn load(_: Empty, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self)
    }
}

pub struct Identity;
impl ModuleImpl for Identity {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        Ok(input.clone())
    }
}
impl SerializableModule for Identity {
    type Config = Empty;
    const KEY: &'static str = "clumsy.identity";
    fn config(&self) -> &Self::Config {
        &Empty {}
    }
    async fn load(_: Empty, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self)
    }
}

struct BoundModule(ScalarConfig);
impl OperationConfigVisitor for BoundModule {
    type Output = DynModule;
    fn visit<Op: OperationConfig<Config = ScalarConfig> + Copy>(self, op: Op) -> Self::Output {
        DynModule::new(Unary { op, config: self.0 })
    }
}
struct BoundSpec;
impl OperationConfigVisitor for BoundSpec {
    type Output = Result<ModuleSpec>;
    fn visit<Op: OperationConfig<Config = ScalarConfig> + Copy>(self, op: Op) -> Self::Output {
        unary(op)
    }
}
fn scalar_spec<Op: ScalarConfigFamily>(value: impl Into<Literal>) -> Result<ModuleSpec> {
    Op::from_scalar_config(ScalarConfig { value: value.into() }, BoundSpec)?
}
fn load_bound<Op: ScalarConfigFamily>(
    config: serde_json::Value,
    _: &ModuleRegistry,
    _: VarBuilder,
) -> LocalBoxFuture<'_, Result<DynModule>> {
    async move {
        let config = serde_json::from_value(config)?;
        Ok(Op::from_scalar_config(config, BoundModule(config))?)
    }
    .boxed_local()
}
fn register_bound<Op: ScalarConfigFamily>(registry: &mut ModuleRegistry) -> Result<()> {
    registry.register_factory(Op::KEY, Op::VERSION, load_bound::<Op>)
}
macro_rules! bound_functions {
    ($($function:ident => $op:ident),+ $(,)?) => {$(
        pub fn $function(value: impl Into<Literal>) -> Result<ModuleSpec> { scalar_spec::<ops::$op<f32>>(value) }
    )+};
}
bound_functions!(uadd=>UAdd,usub=>USub,umul=>UMul,udiv=>UDiv,upowf=>UPowf);
pub fn upowi(exponent: u32) -> Result<ModuleSpec> {
    unary(ops::UPowi(exponent))
}

/// A one-input clamp recipe with validated, same-dtype scalar bounds.
pub fn clamp<T: clumsy_compute::LiteralValue + PartialOrd>(min: T, max: T) -> Result<ModuleSpec>
where
    ops::Clamp<T>: ops::UnaryOp<T, Output = T>,
{
    unary(ops::Clamp::new(min, max)?)
}

fn load_clamp(config: serde_json::Value, _: &ModuleRegistry, _: VarBuilder) -> LocalBoxFuture<'_, Result<DynModule>> {
    async move {
        let config: ops::ClampConfig = serde_json::from_value(config)?;
        macro_rules! typed {
            ($ty:ty) => {
                DynModule::new(Unary::new(ops::Clamp::<$ty>::from_config(config)?))
            };
        }
        Ok(match config.min.dtype {
            crate::DType::F32 => typed!(f32),
            crate::DType::F64 => typed!(f64),
            crate::DType::F16 => typed!(clumsy_compute::F16),
            crate::DType::BF16 => typed!(clumsy_compute::BF16),
            dtype => anyhow::bail!("clamp does not support scalar bounds with dtype {dtype:?}"),
        })
    }
    .boxed_local()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeConfig {
    pub dims: Vec<usize>,
}
/// Reshape logical values for graph replay, materializing noncontiguous inputs.
/// Contiguous inputs share their storage. [`Tensor::reshape`] remains the strict
/// view operation; replay can encounter canonicalized external constant layouts.
pub struct Reshape(ShapeConfig);
impl ModuleImpl for Reshape {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["input"]
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        input.contiguous().await?.reshape(&self.0.dims)
    }
}
impl SerializableModule for Reshape {
    type Config = ShapeConfig;
    const KEY: &'static str = "clumsy.view.reshape";
    fn config(&self) -> &Self::Config {
        &self.0
    }
    async fn load(config: ShapeConfig, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self(config))
    }
}

pub(crate) fn register(registry: &mut ModuleRegistry) -> Result<()> {
    registry.register::<Identity>()?;
    registry.register::<Reshape>()?;
    register_math(registry)?;
    registry.register::<Unary<ops::Identity>>()?;
    register_tensor_binary(registry)?;
    registry.register::<BiasedMatmul>()?;
    registry.register::<crate::Linear>()?;
    registry.register::<crate::RmsNorm>()?;
    registry.register::<crate::LayerNorm>()?;
    registry.register::<crate::Embedding>()?;
    registry.register::<TensorOp<clumsy_tensor::operation::normalization::RmsNorm, 2>>()?;
    registry.register::<TensorOp<clumsy_tensor::operation::normalization::LayerNorm, 3>>()?;
    register_bound::<ops::UAdd<f32>>(registry)?;
    register_bound::<ops::USub<f32>>(registry)?;
    register_bound::<ops::UMul<f32>>(registry)?;
    register_bound::<ops::UDiv<f32>>(registry)?;
    register_bound::<ops::UPowf<f32>>(registry)?;
    registry.register::<Unary<ops::UPowi>>()?;
    registry.register_factory(
        <ops::Clamp<f32> as ops::Operation>::KEY,
        <ops::Clamp<f32> as ops::Operation>::VERSION,
        load_clamp,
    )?;
    registry.register::<Permute>()?;
    registry.register::<CopyValue>()?;
    registry.register::<Detach>()?;
    registry.register::<WithoutGrad>()?;
    registry.register::<Broadcast>()?;
    registry.register::<SumTo>()?;
    Ok(())
}

macro_rules! view_module {
    ($name:ident, $key:literal, $config:ty, $value:ident, $this:ident, $body:expr) => {
        pub struct $name($config);
        impl ModuleImpl for $name {
            type Parameters = [Tensor; 1];
            type Output = Tensor;
            fn parameter_names() -> &'static [&'static str] {
                &["input"]
            }
            async fn forward_impl_t(&self, inputs: &Self::Parameters, _train: bool) -> Result<Tensor> {
                let $value = &inputs[0];
                let $this = &self.0;
                Ok($body)
            }
        }
        impl SerializableModule for $name {
            type Config = $config;
            const KEY: &'static str = $key;
            fn config(&self) -> &Self::Config {
                &self.0
            }
            async fn load(config: Self::Config, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
                Ok(Self(config))
            }
        }
    };
}
view_module!(
    Permute,
    "clumsy.view.permute",
    ShapeConfig,
    x,
    config,
    x.permute(&config.dims)?
);
view_module!(CopyValue, "clumsy.view.copy", Empty, x, _config, x.copy().await?);
view_module!(Detach, "clumsy.view.detach", Empty, x, _config, x.detach());
view_module!(
    Broadcast,
    "clumsy.view.broadcast",
    ShapeConfig,
    x,
    config,
    x.broadcast_as(&config.dims)?
);
view_module!(
    SumTo,
    "clumsy.view.sum_to",
    ShapeConfig,
    x,
    config,
    reduction::sum_to_shape(x, &config.dims).await?
);

pub struct WithoutGrad(DynModule, ModuleSpec);
impl Module for WithoutGrad {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        self.0.signature().clone()
    }
    async fn forward_into(&self, inputs: &[Tensor], outputs: &mut Vec<Tensor>, train: bool) -> Result<()> {
        clumsy_tensor::no_grad(async { self.0.forward_into(inputs, outputs, train).await }).await
    }
}
impl SerializableModule for WithoutGrad {
    type Config = ModuleSpec;
    const KEY: &'static str = "clumsy.control.no_grad";
    fn config(&self) -> &Self::Config {
        &self.1
    }
    async fn load(config: ModuleSpec, registry: &ModuleRegistry, variables: VarBuilder) -> Result<Self> {
        Ok(Self(registry.load(&config, variables).await?, config))
    }
}
