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
    Operation,
    OperationConfig,
    OperationConfigVisitor,
    ScalarConfigFamily,
};
use clumsy_tensor::capture::builtin::{
    self,
    Replay,
};
use futures_util::FutureExt;
use futures_util::future::LocalBoxFuture;
pub use ops::{
    EmptyConfig as Empty,
    PowiConfig,
    ScalarConfig,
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
    fn forward_impl_t(&self, inputs: &Self::Parameters, _train: bool) -> impl Future<Output = Result<Tensor>> {
        clumsy_tensor::operation::invoke(self.op, inputs)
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
math_bindings!(
    Binary: [Add, Sub, Mul, Div, BitAnd, BitOr, BitXor, Shl, Shr, Maximum, Minimum,
        Equal, NotEqual, Less, LessEqual, Greater, GreaterEqual, Powf],
    Unary: [Neg, Not, Abs, Sqr, Cube, Relu, Sign, Ceil, Floor, Round, Sqrt, Rsqrt, Recip,
        Exp, Log, Sigmoid, Silu, Tanh, Gelu, Sin, Cos, Erf, NormCdf, Asin, Log1p, Log10,
        Exp2, Expm1, Cbrt, Log2, TanhSlope, Gamma, LogGammaCoefficient, Polygamma, ZetaCoefficient],
);

// Both Tensor FMA and its CPU scalar adapter serialize the same operation and policy.
// Only the reference adapter accepts F16/BF16. Input dtypes are unknown until forward.
struct Fma(ops::Fma);
impl ModuleImpl for Fma {
    type Parameters = [Tensor; 3];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        ops::Fma::INPUTS
    }
    fn output_names() -> &'static [&'static str] {
        ops::Fma::OUTPUTS
    }
    async fn forward_impl_t(&self, inputs: &Self::Parameters, _train: bool) -> Result<Tensor> {
        use clumsy_tensor::operation::{
            invoke,
            pointwise::Ternary,
        };
        match inputs[0].dtype() {
            crate::DType::F16 => invoke(Ternary::<clumsy_compute::F16, _>::new(self.0), inputs).await,
            crate::DType::BF16 => invoke(Ternary::<clumsy_compute::BF16, _>::new(self.0), inputs).await,
            _ => invoke(self.0, inputs).await,
        }
    }
}

/// Execute a Tensor forward recipe, including its shape checks, without redefining it in NN.
pub struct Recorded<Op, const N: usize>(pub Op);

pub const IDENTITY: Recorded<builtin::Identity, 1> = Recorded(builtin::Identity {});

impl<Op: Replay<N>, const N: usize> ModuleImpl for Recorded<Op, N> {
    type Parameters = [Tensor; N];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        Op::INPUTS
    }
    fn output_names() -> &'static [&'static str] {
        Op::OUTPUTS
    }
    fn forward_impl_t(&self, inputs: &Self::Parameters, _train: bool) -> impl Future<Output = Result<Tensor>> {
        self.0.replay(inputs)
    }
}
impl<Op: Replay<N>, const N: usize> SerializableModule for Recorded<Op, N> {
    type Config = Op;
    const KEY: &'static str = Op::KEY;
    const VERSION: u32 = Op::VERSION;
    fn config(&self) -> &Self::Config {
        &self.0
    }
    async fn load(config: Op, _: &ModuleRegistry, _: VarBuilder) -> Result<Self> {
        Ok(Self(config))
    }
}
impl builtin::Visitor for ModuleRegistry {
    fn register<Op: Replay<N>, const N: usize>(&mut self) -> Result<()> {
        self.register::<Recorded<Op, N>>()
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

// The first literal selects a concrete operation. Its from_config checks both
// literals (including their common dtype) before any Tensor reaches the module.
fn register_literal_pairs(registry: &mut ModuleRegistry) -> Result<()> {
    macro_rules! register {
        ($op:ident.$first:ident: $($ty:ty),+) => {{
            type Family = ops::$op<f32>;
            registry.register_factory(Family::KEY, Family::VERSION, |config, _, _| async move {
                let config: <Family as OperationConfig>::Config = serde_json::from_value(config)?;
                Ok(match config.$first.dtype {
                    $(<$ty as clumsy_compute::Scalar>::DTYPE => DynModule::new(Unary::new(ops::$op::<$ty>::from_config(config)?)),)+
                    dtype => anyhow::bail!("{} does not support literals with dtype {dtype:?}", Family::KEY),
                })
            }.boxed_local())?;
        }};
    }
    use clumsy_compute::{
        BF16,
        F16,
    };
    register!(Clamp.min: f32, f64, F16, BF16);
    register!(Affine.mul: f32, f64, F16, BF16, u8, i8, u16, i16, u32, i32, u64, i64);
    Ok(())
}

pub(crate) fn register(registry: &mut ModuleRegistry) -> Result<()> {
    builtin::visit(registry)?;
    register_math(registry)?;
    registry.register::<Unary<ops::Identity>>()?;
    register_literal_pairs(registry)?;
    registry.register::<Unary<ops::backward::recipe::DerivativeExp>>()?;
    registry.register::<Unary<ops::backward::recipe::DerivativeSign>>()?;
    registry.register_factory(ops::Fma::KEY, ops::Fma::VERSION, |config, _, _| {
        async move {
            Ok(DynModule::new(Fma(ops::Fma::from_config(serde_json::from_value(
                config,
            )?)?)))
        }
        .boxed_local()
    })?;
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
    register_bound::<ops::Elu<f32>>(registry)?;
    registry.register::<Unary<ops::UPowi>>()?;
    registry.register::<WithoutGrad>()?;
    Ok(())
}

pub struct WithoutGrad(DynModule, ModuleSpec);
impl Module for WithoutGrad {
    type Output = Vec<Tensor>;
    fn signature(&self) -> Signature {
        self.0.signature().clone()
    }
    fn forward_into(
        &self,
        inputs: &[Tensor],
        outputs: &mut Vec<Tensor>,
        train: bool,
    ) -> impl Future<Output = Result<()>> {
        clumsy_tensor::no_grad(self.0.forward_into(inputs, outputs, train))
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
