//! Forward recipes for Tensor operations not described by a compute OperationConfig.
//! A declaration supplies both the recorder and the complete set of replay bindings.
use super::{
    Description,
    ShapeRule,
};
use crate::{
    DType,
    Result,
    Tensor,
    reduce::{
        self,
        Extremum,
    },
};
use clumsy_compute::ops::Operation;
use serde::{
    Deserialize,
    Serialize,
    de::DeserializeOwned,
};

/// The serialized configuration executes through the same checked Tensor operation.
pub trait Replay<const N: usize>: Operation + Serialize + DeserializeOwned {
    fn replay(&self, inputs: &[Tensor; N]) -> impl Future<Output = Result<Tensor>>;
}

pub trait Visitor {
    fn register<Op: Replay<N>, const N: usize>(&mut self) -> Result<()>;
}

macro_rules! recipes {
    ($($name:ident { $($(#[$attr:meta])* $field:ident: $ty:ty),* } $key:literal
        |$op:ident, [$($input:ident),+] $(, $arg:ident: $arg_ty:ty)?| $shape:expr => $body:expr;)+) => {
        $(
            #[derive(Serialize, Deserialize)]
            #[serde(deny_unknown_fields)]
            pub struct $name { $($(#[$attr])* pub(crate) $field: $ty),* }

            impl Operation for $name {
                const KEY: &'static str = $key;
                const INPUTS: &'static [&'static str] = &[$(stringify!($input)),+];
            }
            impl $name {
                pub(crate) fn describe(&$op $(, $arg: $arg_ty)?) -> Result<Description> {
                    Ok(Description::new(Self::KEY, Self::VERSION, serde_json::to_value($op)?, Self::INPUTS, Self::OUTPUTS)
                        .with_shape_rule($shape))
                }
            }
            impl Replay<{ $name::INPUTS.len() }> for $name {
                async fn replay(&$op, [$($input),+]: &[Tensor; $name::INPUTS.len()]) -> Result<Tensor> {
                    $body
                }
            }
        )+

        /// Register every direct forward recipe, with its declared input arity.
        pub fn visit(visitor: &mut impl Visitor) -> Result<()> {
            $(visitor.register::<$name, { $name::INPUTS.len() }>()?;)+
            Ok(())
        }
    };
}

recipes! {
    AddSameShape {} "clumsy.math.add_same_shape"
        |self, [lhs, rhs]| ShapeRule::SameShape => lhs.add_same_shape(rhs).await;
    SubSameShape {} "clumsy.math.sub_same_shape"
        |self, [lhs, rhs]| ShapeRule::SameShape => lhs.sub_same_shape(rhs).await;
    MulSameShape {} "clumsy.math.mul_same_shape"
        |self, [lhs, rhs]| ShapeRule::SameShape => lhs.mul_same_shape(rhs).await;
    DivSameShape {} "clumsy.math.div_same_shape"
        |self, [lhs, rhs]| ShapeRule::SameShape => lhs.div_same_shape(rhs).await;
    Matmul {} "clumsy.nn.matmul"
        |self, [lhs, rhs]| ShapeRule::Matmul => lhs.matmul(rhs, None).await;
    BiasedMatmul {} "clumsy.nn.matmul_bias"
        |self, [lhs, rhs, bias]| ShapeRule::Matmul => lhs.matmul(rhs, Some(bias)).await;

    // The same alias/materialization can have different structural proofs at its call sites.
    Identity {} "clumsy.identity"
        |self, [input], shape: ShapeRule| shape => Ok(input.clone());
    CopyValue {} "clumsy.view.copy"
        |self, [input], shape: ShapeRule| shape => input.copy().await;
    Detach {} "clumsy.view.detach"
        |self, [input]| ShapeRule::Alias => Ok(input.detach());
    // Anonymous constants are canonicalized. Restore logical order before the strict view.
    Reshape { dims: Box<[usize]> } "clumsy.view.reshape"
        |self, [input], shape: ShapeRule| shape => input.contiguous().await?.reshape(self.dims.as_ref());
    Broadcast { dims: Box<[usize]> } "clumsy.view.broadcast"
        |self, [input], shape: ShapeRule| shape => input.broadcast_as(&self.dims);
    Permute { dims: Box<[usize]> } "clumsy.view.permute"
        |self, [input]| ShapeRule::Permute { axes: self.dims.to_vec() } => input.permute(self.dims.as_ref());
    Cast { #[serde(with = "cast_dtype")] dtype: DType } "clumsy.view.cast"
        |self, [input]| ShapeRule::Preserve { input: 0 } => input.to_dtype(self.dtype).await;

    SumTo { dims: Box<[usize]> } "clumsy.view.sum_to"
        |self, [input]| ShapeRule::Opaque => reduce::sum_to_shape(input, self.dims.as_ref()).await;
    MaxTo { dims: Box<[usize]> } "clumsy.view.max_to"
        |self, [input]| ShapeRule::Opaque => reduce::max_to_shape(input, self.dims.as_ref()).await;
    MinTo { dims: Box<[usize]> } "clumsy.view.min_to"
        |self, [input]| ShapeRule::Opaque => reduce::min_to_shape(input, self.dims.as_ref()).await;
    ArgMax { axis: usize, strict: bool } "clumsy.view.argmax"
        |self, [input]| ShapeRule::Opaque => reduce::extreme_index_on_owner(input, self.axis, Extremum::Max, self.strict).await;
    ArgMin { axis: usize, strict: bool } "clumsy.view.argmin"
        |self, [input]| ShapeRule::Opaque => reduce::extreme_index_on_owner(input, self.axis, Extremum::Min, self.strict).await;
    // Axis moves are separate view nodes. The recorded operation always normalizes rows.
    Softmax {} "clumsy.view.softmax"
        |self, [input], dtype: DType| match dtype {
            DType::BF16 | DType::F32 | DType::F64 => ShapeRule::PreserveLayout { input: 0 },
            _ => ShapeRule::Opaque,
        } => input.softmax(crate::D::Minus1).await;
}

// Cast recipes use Debug spellings ("F32"), not DType's general serde format ("f32").
// Parameterized expansion and decimal conversions reject capture before this point.
mod cast_dtype {
    use crate::DType;
    use serde::{
        Deserialize,
        Deserializer,
        Serializer,
        de::Error,
    };

    pub fn serialize<S: Serializer>(dtype: &DType, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!("{dtype:?}"))
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<DType, D::Error> {
        let name = Box::<str>::deserialize(deserializer)?;
        DType::ALL
            .into_iter()
            .find(|dtype| format!("{dtype:?}") == *name)
            .ok_or_else(|| D::Error::custom(format_args!("unknown cast dtype {name}")))
    }
}
