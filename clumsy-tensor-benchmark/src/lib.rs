//! Case identities and resource estimates shared by independent timing/check runs.
//! Recipes select production entries; Tensor owns loading, binding and timing.
use anyhow::{
    Result,
    ensure,
};
use clap::ValueEnum;
use clumsy_compute::ops::*;
use clumsy_kernels::binary::arguments::{
    BinaryEntry,
    BinaryKernel,
};
use clumsy_kernels::unary::Entry;
use clumsy_kernels::unary::UnaryKernel;
use serde::{
    Deserialize,
    Serialize,
};
use serde_json::{
    Value,
    json,
};

pub const SCHEMA_VERSION: u32 = 2;
pub const ADD_MODULE: &str = "binary";
pub const DEFAULT_SIZES: &str = "4Ki,64Ki,256Ki,1Mi,4Mi,8Mi,16Mi,32Mi,64Mi,128Mi,256Mi";

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    #[default]
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Identity,
    Abs,
    Neg,
    Relu,
    Sign,
    Ceil,
    Floor,
    Round,
    Sqr,
    Cube,
    Sqrt,
    Rsqrt,
    Recip,
    Exp,
    Log,
    Sin,
    Cos,
    Sigmoid,
    Silu,
    Gelu,
    Tanh,
    Erf,
    Normcdf,
    Elu,
    Affine,
    Uadd,
    Usub,
    Umul,
    Udiv,
    Powf,
    Powi,
    Fma,
    WhereU8,
    WhereU16,
    WhereU32,
    WhereI64,
    SumAll,
    SumRows,
    SumColumns,
    Copy,
    Fill,
    IndexSelect,
    Gather,
    Scatter,
    ScatterAdd,
    IndexAdd,
    Min,
    Max,
    Argmin,
    Argmax,
    Softmax,
    RmsNorm,
    LayerNorm,
    CrossEntropy,
    Sort,
    Argsort,
}
impl Operation {
    pub const ALL: [Self; 48] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::Maximum,
        Self::Minimum,
        Self::Equal,
        Self::NotEqual,
        Self::Less,
        Self::LessEqual,
        Self::Greater,
        Self::GreaterEqual,
        Self::Identity,
        Self::Abs,
        Self::Neg,
        Self::Relu,
        Self::Sign,
        Self::Ceil,
        Self::Floor,
        Self::Round,
        Self::Sqr,
        Self::Cube,
        Self::Sqrt,
        Self::Rsqrt,
        Self::Recip,
        Self::Exp,
        Self::Log,
        Self::Sin,
        Self::Cos,
        Self::Sigmoid,
        Self::Silu,
        Self::Gelu,
        Self::Tanh,
        Self::Erf,
        Self::Normcdf,
        Self::Elu,
        Self::Affine,
        Self::Uadd,
        Self::Usub,
        Self::Umul,
        Self::Udiv,
        Self::Powf,
        Self::Powi,
        Self::Fma,
        Self::WhereU8,
        Self::WhereU16,
        Self::WhereU32,
        Self::WhereI64,
    ];
    pub fn is_add(&self) -> bool {
        *self == Self::Add
    }
    pub fn comparison(self) -> bool {
        matches!(
            self,
            Self::Equal | Self::NotEqual | Self::Less | Self::LessEqual | Self::Greater | Self::GreaterEqual
        )
    }
    pub fn mask_bytes(self) -> Option<usize> {
        match self {
            Self::WhereU8 => Some(1),
            Self::WhereU16 => Some(2),
            Self::WhereU32 => Some(4),
            Self::WhereI64 => Some(8),
            _ => None,
        }
    }
    pub fn sum_axis(self) -> Option<i32> {
        match self {
            Self::SumAll => Some(-1),
            Self::SumRows => Some(1),
            Self::SumColumns => Some(0),
            _ => None,
        }
    }
    pub fn is_norm(self) -> bool {
        matches!(self, Self::RmsNorm | Self::LayerNorm)
    }
    pub fn is_sort(self) -> bool {
        matches!(self, Self::Sort | Self::Argsort)
    }
    pub fn extreme(self) -> Option<(bool, bool)> {
        match self {
            Self::Min => Some((false, false)),
            Self::Max => Some((true, false)),
            Self::Argmin => Some((false, true)),
            Self::Argmax => Some((true, true)),
            _ => None,
        }
    }
    pub fn index_op(self) -> Option<clumsy_kernels::indexing::IndexOp> {
        match self {
            Self::IndexSelect => Some(clumsy_kernels::indexing::IndexOp::IndexSelect),
            Self::Gather => Some(clumsy_kernels::indexing::IndexOp::Gather),
            Self::Scatter => Some(clumsy_kernels::indexing::IndexOp::Scatter),
            Self::ScatterAdd => Some(clumsy_kernels::indexing::IndexOp::ScatterAdd),
            Self::IndexAdd => Some(clumsy_kernels::indexing::IndexOp::IndexAdd),
            _ => None,
        }
    }
    pub fn single_entry(self) -> bool {
        matches!(
            self,
            Self::Fma | Self::Copy | Self::Fill | Self::Softmax | Self::CrossEntropy
        ) || self.is_norm()
            || self.is_sort()
            || self.mask_bytes().is_some()
            || self.sum_axis().is_some()
            || self.index_op().is_some()
            || self.extreme().is_some()
    }
    pub fn input_count(self) -> usize {
        if self == Self::Fill {
            return 0;
        }
        if self == Self::CrossEntropy {
            return 2;
        }
        if self.is_norm() {
            return if self == Self::LayerNorm { 3 } else { 2 };
        }
        if let Some(op) = self.index_op() {
            return if op.updates() { 3 } else { 2 };
        }
        if self == Self::Fma || self.mask_bytes().is_some() {
            3
        } else if self.comparison()
            || matches!(
                self,
                Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Maximum | Self::Minimum
            )
        {
            2
        } else {
            1
        }
    }
    pub fn recipe(self) -> &'static str {
        match self {
            Self::Add => "add-v1",
            Self::Sub => "sub-v1",
            Self::Mul => "mul-v1",
            Self::Div => "div-v1",
            Self::Maximum => "maximum-v1",
            Self::Minimum => "minimum-v1",
            Self::Equal => "equal-v1",
            Self::NotEqual => "not_equal-v1",
            Self::Less => "less-v1",
            Self::LessEqual => "less_equal-v1",
            Self::Greater => "greater-v1",
            Self::GreaterEqual => "greater_equal-v1",
            Self::Identity => "identity-v1",
            Self::Abs => "abs-v1",
            Self::Neg => "neg-v1",
            Self::Relu => "relu-v1",
            Self::Sign => "sign-v1",
            Self::Ceil => "ceil-v1",
            Self::Floor => "floor-v1",
            Self::Round => "round-v1",
            Self::Sqr => "sqr-v1",
            Self::Cube => "cube-v1",
            Self::Sqrt => "sqrt-v1",
            Self::Rsqrt => "rsqrt-v1",
            Self::Recip => "recip-v1",
            Self::Exp => "exp-v1",
            Self::Log => "log-v1",
            Self::Sin => "sin-v1",
            Self::Cos => "cos-v1",
            Self::Sigmoid => "sigmoid-v1",
            Self::Silu => "silu-v1",
            Self::Gelu => "gelu-v1",
            Self::Tanh => "tanh-v1",
            Self::Erf => "erf-v1",
            Self::Normcdf => "normcdf-v1",
            Self::Elu => "elu-v1",
            Self::Affine => "affine-v1",
            Self::Uadd => "uadd-v1",
            Self::Usub => "usub-v1",
            Self::Umul => "umul-v1",
            Self::Udiv => "udiv-v1",
            Self::Powf => "powf-v1",
            Self::Powi => "powi-v1",
            Self::Fma => "fma-v1",
            Self::WhereU8 => "where_u8-v1",
            Self::WhereU16 => "where_u16-v1",
            Self::WhereU32 => "where_u32-v1",
            Self::WhereI64 => "where_i64-v1",
            Self::SumAll | Self::SumRows | Self::SumColumns => "sum-v1",
            Self::Copy => "copy-v1",
            Self::Fill => "fill-v1",
            Self::IndexSelect => "index_select-v1",
            Self::Gather => "gather-v1",
            Self::Scatter => "scatter-v1",
            Self::ScatterAdd => "scatter_add-v1",
            Self::IndexAdd => "index_add-v1",
            Self::Min => "min-v1",
            Self::Max => "max-v1",
            Self::Argmin => "argmin-v1",
            Self::Argmax => "argmax-v1",
            Self::Softmax => "softmax-v1",
            Self::RmsNorm => "rms_norm-v1",
            Self::LayerNorm => "layer_norm-v1",
            Self::CrossEntropy => "cross_entropy-v1",
            Self::Sort => "sort-v1",
            Self::Argsort => "argsort-v1",
        }
    }
    pub fn exact(self) -> bool {
        self.comparison()
            || self.mask_bytes().is_some()
            || self.extreme().is_some()
            || self.is_sort()
            || matches!(
                self,
                Self::Add
                    | Self::Sub
                    | Self::Mul
                    | Self::Maximum
                    | Self::Minimum
                    | Self::Identity
                    | Self::Abs
                    | Self::Neg
                    | Self::Relu
                    | Self::Sign
                    | Self::Ceil
                    | Self::Floor
                    | Self::Round
                    | Self::Sqr
                    | Self::Cube
                    | Self::Uadd
                    | Self::Usub
                    | Self::Umul
                    | Self::Affine
                    | Self::Fma
                    | Self::Copy
                    | Self::Fill
                    | Self::IndexSelect
                    | Self::Gather
                    | Self::Scatter
                    | Self::ScatterAdd
                    | Self::IndexAdd
            )
    }
    pub fn contract(self) -> &'static str {
        match self {
            Self::Add => "native_add",
            Self::Abs | Self::Neg => "exact_unary",
            Self::Tanh | Self::Erf => "pytorch_finite_unary_v1",
            Self::SumAll | Self::SumRows | Self::SumColumns => "pytorch_finite_sum_v1",
            Self::Softmax => "pytorch_finite_softmax_v1",
            Self::RmsNorm | Self::LayerNorm => "pytorch_finite_norm_v1",
            Self::CrossEntropy => "pytorch_finite_cross_entropy_v1",
            _ => {
                if self.exact() {
                    "exact_forward_v1"
                } else {
                    "pytorch_finite_forward_v1"
                }
            }
        }
    }
    /// Fixed before measurement, matching tools/pytorch-parity.md. Exact recipes
    /// retain bit comparison; these budgets never depend on observed errors.
    pub fn tolerance(self, dtype: Dtype) -> Option<Tolerance> {
        if self == Self::Softmax {
            return Some(match dtype {
                Dtype::F32 => Tolerance { atol: 1e-7, rtol: 1e-5 },
                Dtype::F64 => Tolerance {
                    atol: 1e-12,
                    rtol: 1e-12,
                },
            });
        }
        if self.sum_axis().is_some() {
            return Some(match dtype {
                Dtype::F32 => Tolerance { atol: 1e-4, rtol: 1e-5 },
                Dtype::F64 => Tolerance {
                    atol: 1e-11,
                    rtol: 1e-12,
                },
            });
        }
        if self == Self::CrossEntropy {
            return Some(match dtype {
                Dtype::F32 => Tolerance { atol: 1e-6, rtol: 1e-5 },
                Dtype::F64 => Tolerance {
                    atol: 1e-11,
                    rtol: 1e-12,
                },
            });
        }
        (!self.exact()).then_some(match dtype {
            Dtype::F32 => Tolerance { atol: 1e-6, rtol: 1e-5 },
            Dtype::F64 => Tolerance {
                atol: 1e-12,
                rtol: 1e-12,
            },
        })
    }
    /// Representative nondegenerate fixtures, not an exhaustive parameter grid.
    /// Record actual compiled defaults for configured operations.
    pub fn parameters(self) -> Value {
        if let Some(axis) = self.sum_axis() {
            return json!({"axis":axis});
        }
        match self {
            Self::Softmax => json!({"axis":1}),
            Self::RmsNorm | Self::LayerNorm => json!({"axis":1,"eps":1e-6}),
            Self::CrossEntropy => json!({"axis":1,"reduction":0,"label_smoothing":0}),
            Self::Sort | Self::Argsort => json!({"axis":1,"stable":1,"descending":0}),
            Self::Sqrt => json!({"policy":Sqrt::default().0 as u8}),
            Self::Rsqrt => json!({"policy":Rsqrt::default().0 as u8}),
            Self::Recip => json!({"policy":Recip::default().0 as u8}),
            Self::Div => json!({"policy":Div::default().0 as u8,"rounding":Div::default().1 as u8}),
            Self::Udiv => {
                json!({"policy":Div::default().0 as u8,"rounding":Div::default().1 as u8,"scalar":1.25})
            }
            Self::Round => json!({"mode":Round::default().0 as u8}),
            Self::Fma => json!({"policy":Fma::default().0 as u8}),
            Self::Gelu => json!({"variant":Gelu::default().variant as u8}),
            Self::Sigmoid => json!({"variant":Sigmoid::default().variant as u8}),
            Self::Silu => json!({"variant":Silu::default().variant as u8}),
            Self::Tanh => json!({"variant":Tanh::default().variant as u8}),
            Self::Uadd | Self::Usub => json!({"scalar":0.25}),
            Self::Umul => json!({"scalar":1.25}),
            Self::Elu => json!({"alpha":1.25}),
            Self::Affine => json!({"mul":1.25,"add":-0.25}),
            Self::Powf => json!({"exponent":1.75}),
            Self::Powi => json!({"exponent":5}),
            Self::Fill => json!({"value":1.25}),
            _ => json!({}),
        }
    }
    pub fn domain(self) -> (f64, f64) {
        match self {
            Self::Sqrt | Self::Rsqrt | Self::Recip | Self::Log | Self::Powf => (0.25, 2.0),
            Self::Ceil | Self::Floor | Self::Round => (-4.0, 4.0),
            Self::Softmax | Self::CrossEntropy | Self::Sort | Self::Argsort => (-8.0, 8.0),
            _ => (-1.0, 1.0),
        }
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Tolerance {
    pub atol: f64,
    pub rtol: f64,
}

/// Sizes count logical output elements for arity/copy/fill/indexing and input elements for reductions, not bytes.
pub fn parse_size(text: &str) -> Result<usize> {
    let (number, scale) = if let Some(v) = text.strip_suffix("Mi") {
        (v, 1usize << 20)
    } else if let Some(v) = text.strip_suffix("Ki") {
        (v, 1usize << 10)
    } else {
        (text, 1)
    };
    let value = number
        .parse::<usize>()?
        .checked_mul(scale)
        .ok_or_else(|| anyhow::anyhow!("size overflow"))?;
    ensure!(
        value > 0 && value <= 256 * 1024 * 1024,
        "element count must be in 1..=256Mi"
    );
    Ok(value)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Dtype {
    F32,
    F64,
}
impl Dtype {
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
    pub fn tensor(self) -> clumsy_tensor::DType {
        match self {
            Self::F32 => clumsy_tensor::DType::F32,
            Self::F64 => clumsy_tensor::DType::F64,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    Contiguous,
    Transpose,
    Stride2,
    RowBroadcast,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Contiguous,
    Strided,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Timing,
    Correctness,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Cuda,
    Hip,
}
impl Backend {
    pub fn selector(self, ordinal: usize) -> clumsy_tensor::DeviceSelector {
        match self {
            Self::Cuda => clumsy_tensor::DeviceSelector::Cuda(ordinal),
            Self::Hip => clumsy_tensor::DeviceSelector::Hip(ordinal),
        }
    }
    pub fn unsupported(self, mode: Mode) -> Option<&'static str> {
        match (self, mode) {
            (Self::Cuda, _) if !cfg!(feature = "cuda") => Some("cuda feature is not enabled in this build"),
            (Self::Hip, _) if !cfg!(feature = "hip") => Some("hip feature is not enabled in this build"),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Case {
    // Keep legacy add case serialization and identities unchanged.
    #[serde(default, skip_serializing_if = "Operation::is_add")]
    pub operation: Operation,
    pub dtype: Dtype,
    pub layout: Layout,
    pub role: Role,
    pub elements: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub columns: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<usize>,
}
impl Case {
    pub fn module(&self) -> &'static str {
        if self.operation.index_op().is_some() {
            "indexing"
        } else if matches!(self.operation, Operation::Copy | Operation::Fill) || self.operation.is_sort() {
            "data"
        } else if self.operation.sum_axis().is_some()
            || self.operation.extreme().is_some()
            || matches!(self.operation, Operation::Softmax | Operation::CrossEntropy)
            || self.operation.is_norm()
        {
            "reduce"
        } else if self.operation == Operation::Fma || self.operation.mask_bytes().is_some() {
            "ternary"
        } else if matches!(
            self.operation,
            Operation::Add | Operation::Sub | Operation::Mul | Operation::Div | Operation::Maximum | Operation::Minimum
        ) || self.operation.comparison()
        {
            "binary"
        } else {
            "unary"
        }
    }
    pub fn entrypoint(&self) -> &'static str {
        if self.operation == Operation::Softmax {
            return match self.dtype {
                Dtype::F32 => <f32 as clumsy_kernels::reduce::arguments::RowKernel>::SOFTMAX.name(),
                Dtype::F64 => <f64 as clumsy_kernels::reduce::arguments::RowKernel>::SOFTMAX.name(),
            };
        }
        if self.operation.is_norm() {
            use clumsy_kernels::reduce::arguments::RowKernel;
            return match (self.dtype, self.operation == Operation::LayerNorm) {
                // The bound plan supplies the actual first and optional second entry at execution.
                (Dtype::F32, true) => f32::LAYERNORM_MOMENTS.name(),
                (Dtype::F32, false) => f32::RMSNORM.name(),
                (Dtype::F64, true) => f64::LAYERNORM_MOMENTS.name(),
                (Dtype::F64, false) => f64::RMSNORM.name(),
            };
        }
        if self.operation == Operation::CrossEntropy {
            return match self.dtype {
                Dtype::F32 => <f32 as clumsy_kernels::reduce::cross_entropy::CrossEntropyKernel<i64>>::FORWARD.name(),
                Dtype::F64 => <f64 as clumsy_kernels::reduce::cross_entropy::CrossEntropyKernel<i64>>::FORWARD.name(),
            };
        }
        if self.operation.is_sort() {
            use clumsy_kernels::data::row_sort::RowSortKernel;
            return match (self.dtype, self.operation == Operation::Argsort) {
                (Dtype::F32, true) => f32::ARGSORT.name(),
                (Dtype::F32, false) => f32::KEYS.name(),
                (Dtype::F64, true) => f64::ARGSORT.name(),
                (Dtype::F64, false) => f64::KEYS.name(),
            };
        }
        if let Some((maximum, index)) = self.operation.extreme() {
            return extreme_entrypoint(self.dtype, maximum, index);
        }
        if let Some(op) = self.operation.index_op() {
            return index_entrypoint(op, self.dtype);
        }
        if matches!(self.operation, Operation::Copy | Operation::Fill) {
            return data_entrypoint(self.operation, self.dtype, self.layout);
        }
        if self.operation.sum_axis().is_some() {
            return match self.dtype {
                Dtype::F32 => <f32 as clumsy_kernels::reduce::arguments::ReduceKernel>::KERNEL.name(),
                Dtype::F64 => <f64 as clumsy_kernels::reduce::arguments::ReduceKernel>::KERNEL.name(),
            };
        }
        let index = match self.role {
            Role::Contiguous => Entry::Contiguous,
            Role::Strided => Entry::Strided,
        } as usize;
        macro_rules! unary {
            ($op:ty) => {
                match self.dtype {
                    Dtype::F32 => [
                        <$op as UnaryKernel<f32>>::CONTIGUOUS,
                        <$op as UnaryKernel<f32>>::STRIDED,
                    ][index]
                        .name(),
                    Dtype::F64 => [
                        <$op as UnaryKernel<f64>>::CONTIGUOUS,
                        <$op as UnaryKernel<f64>>::STRIDED,
                    ][index]
                        .name(),
                }
            };
        }
        macro_rules! bound {
            ($op:ident) => {
                match self.dtype {
                    Dtype::F32 => [
                        <$op<f32> as UnaryKernel<f32>>::CONTIGUOUS,
                        <$op<f32> as UnaryKernel<f32>>::STRIDED,
                    ][index]
                        .name(),
                    Dtype::F64 => [
                        <$op<f64> as UnaryKernel<f64>>::CONTIGUOUS,
                        <$op<f64> as UnaryKernel<f64>>::STRIDED,
                    ][index]
                        .name(),
                }
            };
        }
        macro_rules! binary {
            ($op:ty) => {{
                let index = match self.role {
                    Role::Contiguous => BinaryEntry::Contiguous,
                    Role::Strided => BinaryEntry::Strided,
                } as usize;
                match self.dtype {
                    Dtype::F32 => <$op as BinaryKernel<f32>>::KERNELS[index].name(),
                    Dtype::F64 => <$op as BinaryKernel<f64>>::KERNELS[index].name(),
                }
            }};
        }
        macro_rules! selection {
            ($mask:ty) => {
                match self.dtype {
                    Dtype::F32 => <$mask as clumsy_kernels::ternary::WhereKernel<f32>>::KERNEL.name(),
                    Dtype::F64 => <$mask as clumsy_kernels::ternary::WhereKernel<f64>>::KERNEL.name(),
                }
            };
        }
        match self.operation {
            Operation::Add => binary!(Add),
            Operation::Sub => binary!(Sub),
            Operation::Mul => binary!(Mul),
            Operation::Div => binary!(Div),
            Operation::Maximum => binary!(Maximum),
            Operation::Minimum => binary!(Minimum),
            Operation::Equal => binary!(Equal),
            Operation::NotEqual => binary!(NotEqual),
            Operation::Less => binary!(Less),
            Operation::LessEqual => binary!(LessEqual),
            Operation::Greater => binary!(Greater),
            Operation::GreaterEqual => binary!(GreaterEqual),
            Operation::Identity => unary!(Identity),
            Operation::Abs => unary!(Abs),
            Operation::Neg => unary!(Neg),
            Operation::Relu => unary!(Relu),
            Operation::Sign => unary!(Sign),
            Operation::Ceil => unary!(Ceil),
            Operation::Floor => unary!(Floor),
            Operation::Round => unary!(Round),
            Operation::Sqr => unary!(Sqr),
            Operation::Cube => unary!(Cube),
            Operation::Sqrt => unary!(Sqrt),
            Operation::Rsqrt => unary!(Rsqrt),
            Operation::Recip => unary!(Recip),
            Operation::Exp => unary!(Exp),
            Operation::Log => unary!(Log),
            Operation::Sin => unary!(Sin),
            Operation::Cos => unary!(Cos),
            Operation::Sigmoid => unary!(Sigmoid),
            Operation::Silu => unary!(Silu),
            Operation::Gelu => unary!(Gelu),
            Operation::Tanh => unary!(Tanh),
            Operation::Erf => unary!(Erf),
            Operation::Normcdf => unary!(NormCdf),
            Operation::Elu => bound!(Elu),
            Operation::Affine => bound!(Affine),
            Operation::Uadd => bound!(UAdd),
            Operation::Usub => bound!(USub),
            Operation::Umul => bound!(UMul),
            Operation::Udiv => bound!(UDiv),
            Operation::Powf => bound!(UPowf),
            Operation::Powi => unary!(UPowi),
            Operation::Fma => match self.dtype {
                Dtype::F32 => <f32 as clumsy_kernels::ternary::fma::FmaKernel>::KERNEL.name(),
                Dtype::F64 => <f64 as clumsy_kernels::ternary::fma::FmaKernel>::KERNEL.name(),
            },
            Operation::WhereU8 => selection!(u8),
            Operation::WhereU16 => selection!(u16),
            Operation::WhereU32 => selection!(u32),
            Operation::WhereI64 => selection!(i64),
            Operation::SumAll | Operation::SumRows | Operation::SumColumns => {
                unreachable!("sum entry selected above")
            }
            Operation::Copy | Operation::Fill => unreachable!("data entry selected above"),
            Operation::IndexSelect
            | Operation::Gather
            | Operation::Scatter
            | Operation::ScatterAdd
            | Operation::IndexAdd => unreachable!("indexing entry selected above"),
            Operation::Min | Operation::Max | Operation::Argmin | Operation::Argmax => {
                unreachable!("extreme entry selected above")
            }
            Operation::Softmax
            | Operation::RmsNorm
            | Operation::LayerNorm
            | Operation::CrossEntropy
            | Operation::Sort
            | Operation::Argsort => unreachable!("row entry selected above"),
        }
    }
    pub fn shape(&self) -> Result<Vec<usize>> {
        ensure!(
            self.elements > 0 && self.elements <= 256 * 1024 * 1024,
            "element count must be in 1..=256Mi"
        );
        ensure!(
            self.role == Role::Strided || self.layout == Layout::Contiguous,
            "nonflat inputs require the strided entry"
        );
        ensure!(
            self.operation != Operation::Fill || self.layout == Layout::Contiguous,
            "fill recipes require contiguous output"
        );
        ensure!(
            self.operation != Operation::Softmax || self.layout == Layout::Contiguous,
            "softmax recipes require contiguous rows"
        );
        ensure!(
            !self.operation.is_norm() || self.layout == Layout::Contiguous,
            "normalization recipes require contiguous rows"
        );
        ensure!(
            self.operation != Operation::CrossEntropy || self.layout == Layout::Contiguous,
            "cross-entropy recipes require contiguous rows"
        );
        ensure!(
            !self.operation.is_sort() || self.layout == Layout::Contiguous,
            "sort recipes require contiguous rows"
        );
        if self.operation.index_op().is_some() {
            ensure!(
                self.axis.is_some_and(|axis| axis < 2),
                "indexing recipes require axis 0 or 1"
            );
        }
        if self.operation.extreme().is_some() {
            ensure!(
                self.axis.is_none_or(|axis| axis < 2),
                "extrema recipes require axis 0, 1 or all axes"
            );
        }
        if self.operation.sum_axis().is_some()
            || self.operation.index_op().is_some()
            || self.operation.extreme().is_some()
            || matches!(self.operation, Operation::Softmax | Operation::CrossEntropy)
            || self.operation.is_norm()
            || self.operation.is_sort()
        {
            let columns = self.columns.unwrap_or(self.elements.min(256));
            ensure!(
                columns > 0 && self.elements.is_multiple_of(columns),
                "2D recipes require a nonzero column count dividing the element count"
            );
            return Ok(vec![self.elements / columns, columns]);
        }
        match self.layout {
            Layout::Contiguous | Layout::Stride2 => Ok(vec![self.elements]),
            Layout::Transpose | Layout::RowBroadcast => {
                let columns = self.columns.unwrap_or(self.elements.min(256));
                ensure!(
                    columns > 0 && self.elements.is_multiple_of(columns),
                    "2D recipes require a nonzero column count dividing the element count"
                );
                Ok(vec![self.elements / columns, columns])
            }
        }
    }
    pub fn output_shape(&self) -> Result<Vec<usize>> {
        let mut shape = self.shape()?;
        if self.operation == Operation::CrossEntropy {
            shape.pop();
        }
        if let Some(axis) = self.operation.sum_axis().or_else(|| {
            self.operation
                .extreme()
                .map(|_| self.axis.map_or(-1, |axis| axis as i32))
        }) {
            if axis < 0 {
                shape.clear();
            } else {
                shape[axis as usize] = 1;
            }
        }
        Ok(shape)
    }
    pub fn index_source_shape(&self) -> Result<Vec<usize>> {
        ensure!(self.operation.index_op().is_some(), "not an indexing recipe");
        let mut shape = self.shape()?;
        if self.operation.index_op().unwrap().updates() {
            let axis = self.axis.unwrap();
            shape[axis] = (shape[axis] / 2).max(1);
        }
        Ok(shape)
    }
    pub fn index_shape(&self) -> Result<Vec<usize>> {
        let shape = self.index_source_shape()?;
        Ok(if self.operation.index_op().unwrap().vector_indices() {
            vec![shape[self.axis.unwrap()]]
        } else {
            shape
        })
    }
    pub fn index_values(&self) -> Result<Vec<i64>> {
        let shape = self.index_shape()?;
        let bound = self.shape()?[self.axis.unwrap()] as u64;
        let count = shape.iter().product::<usize>();
        let op = self.operation.index_op().unwrap();
        if op.updates() {
            let axis = if op.vector_indices() { 0 } else { self.axis.unwrap() };
            let right = shape[axis + 1..].iter().product::<usize>();
            // A rotation is injective along each lane even for non-power-of-two extents.
            Ok((0..count)
                .map(|i| (((i / right) % shape[axis]) as u64 + self.seed % bound) % bound)
                .map(|i| i as i64)
                .collect())
        } else {
            Ok((0..count)
                .map(|i| ((i as u64 / 2 * 17 + self.seed % bound) % bound) as i64)
                .collect())
        }
    }
    pub fn parameters(&self) -> Value {
        let mut parameters = self.operation.parameters();
        if self.operation.extreme().is_some() {
            parameters["axis"] = json!(-1);
        }
        if let Some(axis) = self.axis {
            parameters["axis"] = json!(axis);
        }
        parameters
    }
    /// Live payload allocation only; allocator/driver/module/graph overhead is extra.
    /// Correctness additionally downloads these backings into host memory.
    pub fn allocation_bytes(&self) -> Result<usize> {
        let shape = self.shape()?;
        let width = self.dtype.bytes();
        let backing = self.rhs_backing_elements()?;
        let output = self
            .output_shape()?
            .iter()
            .product::<usize>()
            .checked_mul(if self.operation.comparison() {
                1
            } else if self.operation == Operation::Argsort || self.operation.extreme().is_some_and(|(_, index)| index) {
                4
            } else {
                width
            });
        let inputs = if self.operation.index_op().is_some() {
            let indices = self.index_shape()?.iter().product::<usize>();
            let source_shape = self.index_source_shape()?;
            let source_count = source_shape.iter().product::<usize>();
            let source = if self.operation.index_op().unwrap().updates() {
                match self.layout {
                    Layout::Stride2 => source_count * 2,
                    Layout::RowBroadcast => source_shape[1],
                    _ => source_count,
                }
            } else {
                0
            };
            backing
                .checked_add(source)
                .and_then(|v| v.checked_mul(width))
                .and_then(|v| v.checked_add(indices.checked_mul(8)?))
                .and_then(|v| v.checked_add(shape.len() * 4 * 8))
        } else if self.operation == Operation::CrossEntropy {
            backing
                .checked_mul(width)
                .and_then(|v| v.checked_add(shape[0].checked_mul(8)?))
        } else if self.operation.is_norm() {
            shape[1]
                .checked_mul(self.operation.input_count() - 1)
                .and_then(|v| v.checked_add(backing))
                .and_then(|v| v.checked_mul(width))
        } else if self.operation.input_count() == 0 {
            Some(0)
        } else if let Some(mask) = self.operation.mask_bytes() {
            self.elements
                .checked_mul(mask + width)
                .and_then(|v| v.checked_add(backing.checked_mul(width)?))
        } else {
            self.elements
                .checked_mul(self.operation.input_count() - 1)
                .and_then(|v| v.checked_add(backing))
                .and_then(|v| v.checked_mul(width))
        };
        output
            .and_then(|v| v.checked_add(inputs?))
            .ok_or_else(|| anyhow::anyhow!("allocation size overflow"))
    }
    pub fn rhs_backing_elements(&self) -> Result<usize> {
        Ok(match self.layout {
            Layout::Stride2 => self.elements * 2,
            Layout::RowBroadcast => self.shape()?[1],
            _ => self.elements,
        })
    }
}

/// Both exported roles on flat inputs; only the valid strided role elsewhere.
pub fn cases(operations: &[Operation], sizes: &[usize], dtypes: &[Dtype], layouts: &[Layout], seed: u64) -> Vec<Case> {
    let mut cases = Vec::new();
    for &operation in operations {
        for &dtype in dtypes {
            for &elements in sizes {
                for &layout in layouts {
                    if (matches!(
                        operation,
                        Operation::Fill | Operation::Softmax | Operation::CrossEntropy
                    ) || operation.is_norm()
                        || operation.is_sort())
                        && layout != Layout::Contiguous
                    {
                        continue;
                    }
                    let roles = if layout != Layout::Contiguous {
                        &[Role::Strided][..]
                    } else if operation.single_entry() {
                        &[Role::Contiguous][..]
                    } else {
                        &[Role::Contiguous, Role::Strided][..]
                    };
                    let axes = if operation.index_op().is_some() {
                        &[Some(0), Some(1)][..]
                    } else if operation.extreme().is_some() {
                        &[None, Some(0), Some(1)][..]
                    } else {
                        &[None][..]
                    };
                    for &role in roles {
                        for &axis in axes {
                            cases.push(Case {
                                operation,
                                dtype,
                                layout,
                                role,
                                elements,
                                seed,
                                columns: None,
                                axis,
                            });
                        }
                    }
                }
            }
        }
    }
    cases
}

fn index_entrypoint(operation: clumsy_kernels::indexing::IndexOp, dtype: Dtype) -> &'static str {
    use clumsy_kernels::indexing::arguments::IndexKernel;
    match dtype {
        Dtype::F32 => <i64 as IndexKernel<f32>>::kernel(operation).name(),
        Dtype::F64 => <i64 as IndexKernel<f64>>::kernel(operation).name(),
    }
}
fn extreme_entrypoint(dtype: Dtype, maximum: bool, index: bool) -> &'static str {
    use clumsy_kernels::reduce::arguments::{
        ExtremeEntry,
        ExtremeWidth,
    };
    let width = ExtremeWidth::V1;
    let entry = if index {
        ExtremeEntry::Index {
            maximum,
            strict: false,
            width,
        }
    } else {
        ExtremeEntry::Value { maximum, width }
    };
    match dtype {
        Dtype::F32 => entry.kernel::<f32>().name(),
        Dtype::F64 => entry.kernel::<f64>().name(),
    }
}
fn data_entrypoint(operation: Operation, dtype: Dtype, layout: Layout) -> &'static str {
    use clumsy_kernels::data::arguments::{
        CopyKernel,
        FillKernel,
        Stored,
    };
    // Fill and copy run the entries of the word as wide as the element.
    macro_rules! entry {
        ($ty:ty) => {
            if operation == Operation::Fill {
                <<$ty as Stored>::Word as FillKernel>::KERNEL.name()
            } else if layout == Layout::Contiguous {
                <<$ty as Stored>::Word as CopyKernel<()>>::KERNEL.name()
            } else {
                <<$ty as Stored>::Word as CopyKernel<clumsy_compute::element::packet::Axes<2, 4>>>::KERNEL.name()
            }
        };
    }
    match dtype {
        Dtype::F32 => entry!(f32),
        Dtype::F64 => entry!(f64),
    }
}
pub fn recipe_available(module: &str, entrypoint: &str) -> Option<&'static str> {
    if module == "indexing" {
        use clumsy_kernels::indexing::arguments::IndexKernel;
        if [
            <i64 as IndexKernel<f32>>::atomic_scatter_add().map(|k| k.name()),
            <i64 as IndexKernel<f64>>::atomic_scatter_add().map(|k| k.name()),
        ]
        .contains(&Some(entrypoint))
        {
            return Some(Operation::ScatterAdd.recipe());
        }
        return [
            Operation::IndexSelect,
            Operation::Gather,
            Operation::Scatter,
            Operation::ScatterAdd,
            Operation::IndexAdd,
        ]
        .into_iter()
        .find(|&operation| {
            [Dtype::F32, Dtype::F64]
                .into_iter()
                .any(|dtype| index_entrypoint(operation.index_op().unwrap(), dtype) == entrypoint)
        })
        .map(Operation::recipe);
    }
    if module == "data"
        && let Some(recipe) = [Operation::Copy, Operation::Fill]
            .into_iter()
            .find(|&operation| {
                [Dtype::F32, Dtype::F64].into_iter().any(|dtype| {
                    [Layout::Contiguous, Layout::Stride2]
                        .into_iter()
                        .any(|layout| data_entrypoint(operation, dtype, layout) == entrypoint)
                })
            })
            .map(Operation::recipe)
    {
        return Some(recipe);
    }
    if module == "reduce"
        && let Some(operation) = [Operation::Min, Operation::Max, Operation::Argmin, Operation::Argmax]
            .into_iter()
            .find(|operation| {
                let (maximum, index) = operation.extreme().unwrap();
                [Dtype::F32, Dtype::F64]
                    .into_iter()
                    .any(|dtype| extreme_entrypoint(dtype, maximum, index) == entrypoint)
            })
    {
        return Some(operation.recipe());
    }
    if module == "reduce" {
        use clumsy_kernels::reduce::arguments::{
            ExtremeEntry,
            ExtremeWidth,
            RowKernel,
        };
        if f32::LAYERNORM_VECTOR.is_some_and(|kernel| kernel.name() == entrypoint)
            || [f32::LAYERNORM_AFFINE.name(), f64::LAYERNORM_AFFINE.name()].contains(&entrypoint)
        {
            return Some(Operation::LayerNorm.recipe());
        }
        for (maximum, op) in [(false, Operation::Argmin), (true, Operation::Argmax)] {
            if [
                ExtremeEntry::SimpleIndex { maximum, strict: false },
                ExtremeEntry::SimpleIndex { maximum, strict: true },
                ExtremeEntry::Index {
                    maximum,
                    strict: true,
                    width: ExtremeWidth::V1,
                },
            ]
            .into_iter()
            .any(|key| [key.kernel::<f32>().name(), key.kernel::<f64>().name()].contains(&entrypoint))
            {
                return Some(op.recipe());
            }
        }
    }
    if module == "reduce"
        && [
            <f32 as clumsy_kernels::reduce::arguments::ReduceKernel>::FULL_SUM.name(),
            <f64 as clumsy_kernels::reduce::arguments::ReduceKernel>::FULL_SUM.name(),
            <f32 as clumsy_kernels::reduce::arguments::ReduceKernel>::COLUMN_SUM.name(),
            <f64 as clumsy_kernels::reduce::arguments::ReduceKernel>::COLUMN_SUM.name(),
        ]
        .contains(&entrypoint)
    {
        return Some("sum-v1");
    }
    Operation::ALL
        .into_iter()
        .chain([
            Operation::SumAll,
            Operation::SumRows,
            Operation::SumColumns,
            Operation::Min,
            Operation::Max,
            Operation::Argmin,
            Operation::Argmax,
            Operation::Softmax,
            Operation::RmsNorm,
            Operation::LayerNorm,
            Operation::CrossEntropy,
            Operation::Sort,
            Operation::Argsort,
        ])
        .find(|&operation| {
            [Dtype::F32, Dtype::F64].into_iter().any(|dtype| {
                [Role::Contiguous, Role::Strided].into_iter().any(|role| {
                    let case = Case {
                        operation,
                        dtype,
                        role,
                        layout: Layout::Contiguous,
                        elements: 1,
                        seed: 0,
                        columns: None,
                        axis: None,
                    };
                    case.module() == module && case.entrypoint() == entrypoint
                })
            })
        })
        .map(Operation::recipe)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn update_recipes_keep_base_shape_and_unique_partial_updates() {
        use clumsy_kernels::indexing::arguments::IndexKernel;
        for entry in [
            <i64 as IndexKernel<f32>>::atomic_scatter_add().unwrap().name(),
            <i64 as IndexKernel<f64>>::atomic_scatter_add().unwrap().name(),
        ] {
            assert_eq!(
                recipe_available("indexing", entry),
                Some(Operation::ScatterAdd.recipe())
            );
        }
        for (elements, columns) in [(4096, 256), (55, 5)] {
            for mut case in cases(
                &[Operation::Scatter, Operation::ScatterAdd, Operation::IndexAdd],
                &[elements],
                &[Dtype::F32, Dtype::F64],
                &[Layout::Contiguous, Layout::Transpose, Layout::Stride2],
                44,
            ) {
                case.columns = Some(columns);
                let base = case.shape().unwrap();
                let source = case.index_source_shape().unwrap();
                let axis = case.axis.unwrap();
                let vector = case.operation.index_op().unwrap().vector_indices();
                assert_eq!(
                    case.index_shape().unwrap(),
                    if vector { vec![source[axis]] } else { source.clone() }
                );
                assert_eq!(case.output_shape().unwrap(), base);
                assert_eq!(source[axis], base[axis] / 2);
                assert_eq!(source[1 - axis], base[1 - axis]);
                let values = case.index_values().unwrap();
                let right = source[axis + 1..].iter().product::<usize>();
                for left in 0..source[..axis].iter().product::<usize>() {
                    for r in 0..right {
                        let lane = (0..source[axis])
                            .map(|a| {
                                values[if vector {
                                    a
                                } else {
                                    (left * source[axis] + a) * right + r
                                }]
                            })
                            .collect::<std::collections::BTreeSet<_>>();
                        assert_eq!(lane.len(), source[axis]);
                        assert!(lane.iter().all(|&i| i >= 0 && (i as usize) < base[axis]));
                    }
                }
                let count = source.iter().product::<usize>();
                let scale = if case.layout == Layout::Stride2 { 2 } else { 1 };
                assert_eq!(
                    case.allocation_bytes().unwrap(),
                    ((elements + count) * scale + elements) * case.dtype.bytes() + values.len() * 8 + 64
                );
                assert_eq!(case.operation.input_count(), 3);
                assert!(case.operation.exact() && case.operation.tolerance(case.dtype).is_none());
                assert_eq!(
                    recipe_available("indexing", case.entrypoint()),
                    Some(case.operation.recipe())
                );
            }
        }
    }
    #[test]
    fn indexing_recipes_preserve_axes_shapes_and_mixed_dtype_budgets() {
        let cases = cases(
            &[Operation::IndexSelect, Operation::Gather],
            &[4096, 1048576],
            &[Dtype::F32, Dtype::F64],
            &[Layout::Contiguous, Layout::Transpose, Layout::Stride2],
            44,
        );
        assert_eq!(cases.len(), 48);
        for mut case in cases {
            let shape = case.shape().unwrap();
            let axis = case.axis.unwrap();
            let indices = case.index_shape().unwrap();
            assert_eq!(
                indices,
                if case.operation == Operation::IndexSelect {
                    vec![shape[axis]]
                } else {
                    shape.clone()
                }
            );
            assert_eq!(case.output_shape().unwrap(), shape);
            assert_eq!(case.parameters()["axis"], axis);
            assert_eq!(
                recipe_available("indexing", case.entrypoint()),
                Some(case.operation.recipe())
            );
            assert!(case.operation.exact() && case.operation.tolerance(case.dtype).is_none());
            assert_eq!(
                case.allocation_bytes().unwrap(),
                (case.rhs_backing_elements().unwrap() + case.elements) * case.dtype.bytes()
                    + indices.iter().product::<usize>() * 8
                    + 64
            );
            let saved = serde_json::to_value(&case).unwrap();
            assert_eq!(serde_json::from_value::<Case>(saved).unwrap().axis, Some(axis));
            case.axis = Some(2);
            assert!(case.shape().is_err());
            case.axis = None;
            assert!(case.shape().is_err());
        }
    }
    #[test]
    fn data_recipes_preserve_shapes_budgets_and_bit_exact_contracts() {
        let cases = cases(
            &[Operation::Copy, Operation::Fill],
            &[4096, 1048576],
            &[Dtype::F32, Dtype::F64],
            &[
                Layout::Contiguous,
                Layout::Transpose,
                Layout::Stride2,
                Layout::RowBroadcast,
            ],
            44,
        );
        assert_eq!(cases.len(), 20);
        assert_eq!(
            cases
                .iter()
                .map(Case::entrypoint)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            6
        );
        for case in cases {
            assert_eq!(case.module(), "data");
            assert_eq!(
                recipe_available("data", case.entrypoint()),
                Some(case.operation.recipe())
            );
            assert_eq!(case.shape().unwrap(), case.output_shape().unwrap());
            let input = if case.operation == Operation::Fill {
                assert_eq!(case.layout, Layout::Contiguous);
                assert_eq!(case.operation.input_count(), 0);
                assert_eq!(case.operation.parameters()["value"], 1.25);
                0
            } else {
                assert_eq!(case.operation.input_count(), 1);
                case.rhs_backing_elements().unwrap()
            };
            assert!(case.operation.exact());
            assert!(case.operation.tolerance(case.dtype).is_none());
            assert_eq!(
                case.allocation_bytes().unwrap(),
                (input + case.elements) * case.dtype.bytes()
            );
        }
    }
    #[test]
    fn softmax_recipes_keep_dense_rows_and_fixed_budgets() {
        let cases = cases(
            &[Operation::Softmax],
            &[4096, 1048576],
            &[Dtype::F32, Dtype::F64],
            &[Layout::Contiguous, Layout::Transpose, Layout::Stride2],
            44,
        );
        assert_eq!(cases.len(), 4);
        for mut case in cases {
            assert_eq!(case.output_shape().unwrap(), case.shape().unwrap());
            assert_eq!(case.allocation_bytes().unwrap(), case.elements * case.dtype.bytes() * 2);
            assert_eq!(case.module(), "reduce");
            assert_eq!(recipe_available("reduce", case.entrypoint()), Some("softmax-v1"));
            assert_eq!(case.parameters()["axis"], 1);
            let tolerance = case.operation.tolerance(case.dtype).unwrap();
            assert_eq!(tolerance.atol, if case.dtype == Dtype::F32 { 1e-7 } else { 1e-12 });
            assert_eq!(tolerance.rtol, if case.dtype == Dtype::F32 { 1e-5 } else { 1e-12 });
            case.columns = Some(1024);
            assert_eq!(case.shape().unwrap(), [case.elements / 1024, 1024]);
            case.layout = Layout::Stride2;
            case.role = Role::Strided;
            assert!(case.shape().is_err());
        }
    }
    #[test]
    fn norm_recipes_keep_parameter_vectors_and_fixed_budgets() {
        use clumsy_kernels::reduce::arguments::RowKernel;
        for entry in [
            f32::LAYERNORM_VECTOR.unwrap().name(),
            f32::LAYERNORM_MOMENTS.name(),
            f64::LAYERNORM_MOMENTS.name(),
            f32::LAYERNORM_AFFINE.name(),
            f64::LAYERNORM_AFFINE.name(),
        ] {
            assert_eq!(recipe_available("reduce", entry), Some(Operation::LayerNorm.recipe()));
        }
        let cases = cases(
            &[Operation::RmsNorm, Operation::LayerNorm],
            &[4096],
            &[Dtype::F32, Dtype::F64],
            &[Layout::Contiguous, Layout::Transpose, Layout::Stride2],
            44,
        );
        assert_eq!(cases.len(), 4);
        for mut case in cases {
            case.columns = Some(1024);
            assert_eq!(case.shape().unwrap(), [4, 1024]);
            assert_eq!(case.output_shape().unwrap(), [4, 1024]);
            assert_eq!(
                case.allocation_bytes().unwrap(),
                (8192 + 1024 * (case.operation.input_count() - 1)) * case.dtype.bytes()
            );
            assert_eq!(case.module(), "reduce");
            assert_eq!(
                recipe_available("reduce", case.entrypoint()),
                Some(case.operation.recipe())
            );
            assert_eq!(case.parameters()["eps"], 1e-6);
            let tolerance = case.operation.tolerance(case.dtype).unwrap();
            assert_eq!(tolerance.atol, if case.dtype == Dtype::F32 { 1e-6 } else { 1e-12 });
            assert_eq!(tolerance.rtol, if case.dtype == Dtype::F32 { 1e-5 } else { 1e-12 });
            case.layout = Layout::Stride2;
            case.role = Role::Strided;
            assert!(case.shape().is_err());
        }
    }
    #[test]
    fn cross_entropy_recipes_keep_row_losses_and_fixed_budgets() {
        let cases = cases(
            &[Operation::CrossEntropy],
            &[4096],
            &[Dtype::F32, Dtype::F64],
            &[Layout::Contiguous, Layout::Transpose, Layout::Stride2],
            44,
        );
        assert_eq!(cases.len(), 2);
        for mut case in cases {
            case.columns = Some(1024);
            assert_eq!(case.shape().unwrap(), [4, 1024]);
            assert_eq!(case.output_shape().unwrap(), [4]);
            assert_eq!(case.allocation_bytes().unwrap(), 4100 * case.dtype.bytes() + 32);
            assert_eq!(case.module(), "reduce");
            assert_eq!(recipe_available("reduce", case.entrypoint()), Some("cross_entropy-v1"));
            assert_eq!(case.parameters(), json!({"axis":1,"reduction":0,"label_smoothing":0}));
            let tolerance = case.operation.tolerance(case.dtype).unwrap();
            assert_eq!(tolerance.atol, if case.dtype == Dtype::F32 { 1e-6 } else { 1e-11 });
            assert_eq!(tolerance.rtol, if case.dtype == Dtype::F32 { 1e-5 } else { 1e-12 });
            case.elements = 4100;
            case.columns = Some(1025);
            assert_eq!(case.shape().unwrap(), [4, 1025]);
            assert_eq!(case.output_shape().unwrap(), [4]);
            case.layout = Layout::Stride2;
            case.role = Role::Strided;
            assert!(case.shape().is_err());
        }
    }
    #[test]
    fn sort_recipes_keep_stable_rows_and_index_widths() {
        let cases = cases(
            &[Operation::Sort, Operation::Argsort],
            &[4096],
            &[Dtype::F32, Dtype::F64],
            &[Layout::Contiguous, Layout::Transpose, Layout::Stride2],
            44,
        );
        assert_eq!(cases.len(), 4);
        for mut case in cases {
            case.columns = Some(1024);
            assert_eq!(case.shape().unwrap(), [4, 1024]);
            assert_eq!(case.output_shape().unwrap(), [4, 1024]);
            let output = if case.operation == Operation::Argsort {
                4
            } else {
                case.dtype.bytes()
            };
            assert_eq!(case.allocation_bytes().unwrap(), 4096 * (case.dtype.bytes() + output));
            assert_eq!(case.module(), "data");
            assert_eq!(
                recipe_available("data", case.entrypoint()),
                Some(case.operation.recipe())
            );
            assert_eq!(case.parameters(), json!({"axis":1,"stable":1,"descending":0}));
            assert!(case.operation.exact());
            assert!(case.operation.tolerance(case.dtype).is_none());
            case.elements = 4100;
            case.columns = Some(1025);
            assert_eq!(case.shape().unwrap(), [4, 1025]);
            case.layout = Layout::Stride2;
            case.role = Role::Strided;
            assert!(case.shape().is_err());
        }
    }
    #[test]
    fn extrema_recipes_keep_axes_and_index_output_widths() {
        let cases = cases(
            &[Operation::Min, Operation::Max, Operation::Argmin, Operation::Argmax],
            &[4096, 1048576],
            &[Dtype::F32, Dtype::F64],
            &[Layout::Contiguous, Layout::Transpose, Layout::Stride2],
            44,
        );
        assert_eq!(cases.len(), 144);
        for case in cases {
            let shape = case.shape().unwrap();
            let output = case.output_shape().unwrap();
            assert_eq!(
                output,
                match case.axis {
                    None => vec![],
                    Some(0) => vec![1, shape[1]],
                    Some(1) => vec![shape[0], 1],
                    _ => unreachable!(),
                }
            );
            assert_eq!(case.parameters()["axis"], case.axis.map_or(-1, |axis| axis as i32));
            assert_eq!(case.module(), "reduce");
            assert_eq!(
                recipe_available("reduce", case.entrypoint()),
                Some(case.operation.recipe())
            );
            let (_, index) = case.operation.extreme().unwrap();
            let output_width = if index { 4 } else { case.dtype.bytes() };
            assert_eq!(
                case.allocation_bytes().unwrap(),
                case.rhs_backing_elements().unwrap() * case.dtype.bytes()
                    + output.iter().product::<usize>() * output_width
            );
            assert!(case.operation.exact());
            assert!(case.operation.tolerance(case.dtype).is_none());
        }
    }
    #[test]
    fn sum_recipes_preserve_reduction_shapes_budgets_and_single_exports() {
        let cases = cases(
            &[Operation::SumAll, Operation::SumRows, Operation::SumColumns],
            &[4096, 1048576],
            &[Dtype::F32, Dtype::F64],
            &[Layout::Contiguous, Layout::Transpose, Layout::Stride2],
            44,
        );
        assert_eq!(cases.len(), 36);
        for mut case in cases {
            let shape = case.shape().unwrap();
            assert_eq!(shape, [case.elements / 256, 256]);
            let output = case.output_shape().unwrap();
            match case.operation {
                Operation::SumAll => assert!(output.is_empty()),
                Operation::SumRows => assert_eq!(output, [shape[0], 1]),
                Operation::SumColumns => assert_eq!(output, [1, shape[1]]),
                _ => unreachable!(),
            }
            assert_eq!(
                case.allocation_bytes().unwrap(),
                (case.rhs_backing_elements().unwrap() + output.iter().product::<usize>()) * case.dtype.bytes()
            );
            assert_eq!(case.module(), "reduce");
            assert_eq!(recipe_available("reduce", case.entrypoint()), Some("sum-v1"));
            assert_eq!(case.operation.input_count(), 1);
            assert_eq!(case.operation.parameters()["axis"], case.operation.sum_axis().unwrap());
            let tolerance = case.operation.tolerance(case.dtype).unwrap();
            assert_eq!(tolerance.atol, if case.dtype == Dtype::F32 { 1e-4 } else { 1e-11 });
            case.columns = Some(1);
            assert_eq!(case.shape().unwrap(), [case.elements, 1]);
            case.columns = Some(257);
            assert!(case.shape().is_err());
        }
    }
    #[test]
    fn sweep_and_allocations_cover_the_requested_domain() {
        let sizes = DEFAULT_SIZES
            .split(',')
            .map(parse_size)
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!((sizes[0], sizes[10]), (4096, 268435456));
        assert!(parse_size("257Mi").is_err());
        assert!(parse_size("0").is_err());
        assert!(parse_size("18446744073709551615Mi").is_err());
        let cases = cases(
            &[Operation::Add],
            &sizes,
            &[Dtype::F32, Dtype::F64],
            &[
                Layout::Contiguous,
                Layout::Transpose,
                Layout::Stride2,
                Layout::RowBroadcast,
            ],
            42,
        );
        assert_eq!(cases.len(), 110);
        for case in cases {
            assert!(case.allocation_bytes().unwrap() > 0);
            assert_eq!(recipe_available(case.module(), case.entrypoint()), Some("add-v1"));
        }
        let case = Case {
            operation: Operation::Add,
            dtype: Dtype::F64,
            layout: Layout::Stride2,
            role: Role::Strided,
            elements: 256 * 1024 * 1024,
            seed: 42,
            columns: None,
            axis: None,
        };
        assert_eq!(case.entrypoint(), "clumsy_add_f64_strided");
        assert_eq!(
            Case {
                role: Role::Contiguous,
                ..case.clone()
            }
            .entrypoint(),
            "clumsy_add_f64_contiguous"
        );
        assert_eq!(case.allocation_bytes().unwrap(), 8 * 1024 * 1024 * 1024);
        assert!(
            Case {
                role: Role::Contiguous,
                ..case
            }
            .allocation_bytes()
            .is_err()
        );
        assert_eq!(Backend::Hip.unsupported(Mode::Timing).is_none(), cfg!(feature = "hip"));
        assert_eq!(
            Backend::Cuda.unsupported(Mode::Timing).is_none(),
            cfg!(feature = "cuda")
        );
        let legacy = serde_json::to_value(&case).unwrap();
        assert!(legacy.get("operation").is_none() && legacy.get("columns").is_none() && legacy.get("axis").is_none());
        assert_eq!(
            serde_json::from_value::<Case>(legacy).unwrap().operation,
            Operation::Add
        );
        for layout in [Layout::Transpose, Layout::RowBroadcast] {
            let odd = Case {
                layout,
                elements: 3 * 257,
                columns: Some(257),
                ..case.clone()
            };
            assert_eq!(odd.shape().unwrap(), [3, 257]);
            assert!(odd.allocation_bytes().unwrap() > 0);
            let saved = serde_json::to_value(&odd).unwrap();
            assert_eq!(saved["columns"], 257);
            assert_eq!(
                serde_json::from_value::<Case>(saved).unwrap().shape().unwrap(),
                [3, 257]
            );
            assert!(
                Case {
                    columns: Some(0),
                    ..odd.clone()
                }
                .shape()
                .is_err()
            );
            assert!(
                Case {
                    columns: Some(256),
                    ..odd
                }
                .shape()
                .is_err()
            );
        }
        for operation in [Operation::Abs, Operation::Neg, Operation::Tanh, Operation::Erf] {
            let unary = Case {
                operation,
                ..case.clone()
            };
            assert_eq!(unary.allocation_bytes().unwrap(), 6 * 1024 * 1024 * 1024);
            assert_eq!(recipe_available("unary", unary.entrypoint()), Some(operation.recipe()));
        }
        let all = super::cases(
            &Operation::ALL,
            &[4096, 1048576],
            &[Dtype::F32, Dtype::F64],
            &[
                Layout::Contiguous,
                Layout::Transpose,
                Layout::Stride2,
                Layout::RowBroadcast,
            ],
            44,
        );
        assert_eq!(all.len(), 940);
        assert_eq!(
            all.iter()
                .map(Case::entrypoint)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            182
        );
        for case in all {
            assert!(case.allocation_bytes().unwrap() > 0);
            assert_eq!(
                recipe_available(case.module(), case.entrypoint()),
                Some(case.operation.recipe())
            );
        }
    }
}
