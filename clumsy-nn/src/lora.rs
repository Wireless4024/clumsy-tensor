//! Low-rank factors for projection inputs with the feature dimension last.
use crate::{
    DType,
    Device,
    Result,
    StateInfo,
    Tensor,
    TensorMut,
    resource,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::ops::UMul;
use serde::{
    Deserialize,
    Serialize,
};
use std::collections::{
    BTreeMap,
    BTreeSet,
    btree_map,
};

/// Exact construction scopes, including an empty string for a root Linear.
/// Fresh factors use the model's A initializer or placement's seeded uniform draw;
/// B starts at zero so the base projection is unchanged.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoraConfig {
    pub targets: Box<[Box<str>]>,
    pub rank: usize,
    pub alpha: f64,
}
impl LoraConfig {
    pub fn check(&self) -> Result<()> {
        ensure!(!self.targets.is_empty(), "LoRA targets must not be empty");
        ensure!(
            self.targets.iter().collect::<BTreeSet<_>>().len() == self.targets.len(),
            "duplicate LoRA target scope"
        );
        self.scaling()?;
        Ok(())
    }
    pub(crate) fn scaling(&self) -> Result<f64> {
        ensure!(self.rank > 0, "LoRA rank must be positive");
        ensure!(self.alpha.is_finite(), "LoRA alpha must be finite");
        let scale = f64::from((self.alpha / self.rank as f64) as f32);
        ensure!(
            scale.is_finite() && (self.alpha == 0. || scale != 0.),
            "LoRA scale must be representable in F32"
        );
        Ok(scale)
    }
    pub(crate) const FACTOR_SUFFIXES: [&'static str; 2] = ["lora.a.weight", "lora.b.weight"];
    /// Logical A and B parameter names. A root projection has no leading dot.
    pub fn factor_names(scope: &str) -> [String; 2] {
        let separator = if scope.is_empty() { "" } else { "." };
        Self::FACTOR_SUFFIXES.map(|suffix| format!("{scope}{separator}{suffix}"))
    }
    pub(crate) fn factor_shapes(&self, input: usize, output: usize) -> [[usize; 2]; 2] {
        [[self.rank, input], [output, self.rank]]
    }
    /// Checked storage for both F32 factors of one projection, in bytes.
    pub fn factor_bytes(&self, input: usize, output: usize) -> Result<u64> {
        let [a, b] = self.factor_shapes(input, output);
        resource::add(&[resource::bytes(4, &a)?, resource::bytes(4, &b)?])
    }
    pub(crate) fn selects(&self, scope: &str) -> bool {
        self.targets.iter().any(|target| target.as_ref() == scope)
    }
    /// Only selected projections enter the construction report, once per scope.
    pub(crate) fn declare<'a, T>(
        &self,
        built: &'a mut BTreeMap<String, T>,
        scope: &str,
        input: usize,
        output: usize,
    ) -> Result<Option<btree_map::VacantEntry<'a, String, T>>> {
        if !self.selects(scope) {
            return Ok(None);
        }
        check_dimensions(scope, input, output)?;
        let btree_map::Entry::Vacant(entry) = built.entry(scope.into()) else {
            anyhow::bail!("LoRA scope {scope:?} was constructed more than once");
        };
        Ok(Some(entry))
    }
    pub(crate) fn check_constructed<T>(&self, built: &BTreeMap<String, T>) -> Result<()> {
        for target in &self.targets {
            ensure!(
                built.contains_key(target.as_ref()),
                "LoRA target {target:?} was not constructed as an adapter-capable projection"
            );
        }
        Ok(())
    }
    pub(crate) async fn fresh_factors(
        &self,
        input: usize,
        output: usize,
        device: &Device,
        init_a: impl AsyncFnOnce(&[usize]) -> Result<TensorMut>,
    ) -> Result<(TensorMut, TensorMut)> {
        let [a, b] = self.factor_shapes(input, output);
        Ok((init_a(&a).await?, TensorMut::full(0f32, &b, device).await?))
    }
}

pub(crate) fn check_dimensions(scope: &str, input: usize, output: usize) -> Result<()> {
    ensure!(
        input > 0 && output > 0,
        "LoRA target {scope:?} has an empty feature dimension"
    );
    Ok(())
}

/// Bias-free adapter factors. The projection retains ownership of its base weight.
#[derive(Clone, Debug)]
pub struct LoraState {
    a: Tensor,
    b: Tensor,
    scale: f64,
}
impl LoraState {
    pub(crate) fn new(a: Tensor, b: Tensor, scale: f64) -> Self {
        Self { a, b, scale }
    }
    pub fn a(&self) -> &Tensor {
        &self.a
    }
    pub fn b(&self) -> &Tensor {
        &self.b
    }
    /// Effective alpha/rank after rounding to F32, the adapter parameter dtype.
    pub fn scaling(&self) -> f64 {
        self.scale
    }
    /// Multiply before scaling: folding the scale into a factor can overflow in F32.
    async fn delta(&self, device: &Device) -> Result<Tensor> {
        let a = self.a.detach().to_device(device).await?;
        let b = self.b.detach().to_device(device).await?;
        b.matmul(&a, None).await?.apply(UMul(self.scale as f32)).await
    }
    /// Merge on the F32 base's device. Native weights keep their owner; an archive
    /// decoded on the host brings only the factors across. Export also measures the delta.
    pub(crate) async fn merge_weight(&self, base: Tensor, info: &StateInfo) -> Result<(Tensor, Tensor)> {
        let mut delta = self.delta(&base.device().to_owned()).await?;
        if info.shape.len() > 2 {
            // A pointwise convolution stores the matrix with trailing unit axes.
            delta = delta
                .reshape(info.shape.as_slice())
                .with_context(|| format!("LoRA factors do not match the shape of {}", info.name))?;
        }
        let merged = base.detach().add_same_shape(&delta).await?;
        Ok((merged, delta))
    }
    /// The scaled update for a projection's input, in factor precision.
    pub(crate) async fn residual(&self, input: &Tensor) -> Result<Tensor> {
        let mut input = input.to_dtype(self.a.dtype()).await?;
        let vector = input.layout().rank() == 1;
        if vector {
            input = input.contiguous().await?.reshape(&[1, input.numel()])?;
        }
        // Both factors are dense, bias-free matrices. Keep a single input row
        // in matrix form across the two products.
        let hidden = input.matmul(&self.a.permute(&[1, 0])?, None).await?;
        let mut update = hidden.matmul(&self.b.permute(&[1, 0])?, None).await?;
        if vector {
            update = update.reshape(&[self.b.dim(0)?])?;
        }
        update.apply(UMul(self.scale as f32)).await
    }
}

/// Check host F32 values before packing or after rounding to the dense storage type.
pub(crate) fn check_merged_weight(name: &str, values: &Tensor) -> Result<()> {
    ensure!(
        values.as_slice::<f32>()?.iter().all(|value| value.is_finite()),
        "non-finite merged weight {name}"
    );
    Ok(())
}

/// Add a factor-precision residual to the output of its projection. A half-precision
/// output is widened to factor precision for the add, so the sum is rounded to the
/// output's type once, as PEFT adds an adapter to a half-precision layer; rounding the
/// residual before the add would round the sum a second time. Any other output keeps
/// its type and the residual is converted to it.
pub(crate) async fn add_residual(base: Tensor, residual: &Tensor) -> Result<Tensor> {
    let dtype = base.dtype();
    if dtype == DType::BF16 && residual.dtype() == DType::F32 {
        return base.add_same_shape(residual).await;
    }
    if !matches!(dtype, DType::F16 | DType::BF16) {
        return base.add_same_shape(&residual.to_dtype(dtype).await?).await;
    }
    // Each operand is released once the value computed from it exists, so the add holds
    // the residual, the widened output and their sum. A recording graph keeps what its
    // nodes hold.
    let widened = base.to_dtype(residual.dtype()).await?;
    drop(base);
    let sum = widened.add_same_shape(residual).await?;
    drop(widened);
    sum.to_dtype(dtype).await
}

/// Saved values for the factors of exact projection scopes, in the layout a LoRA
/// load creates: A is `[rank, in]` and B is `[out, rank]`. Each is an F32 host
/// copy taken when it is added, so later training of the source does not change it.
/// A load that receives them starts from these values instead of fresh factors.
#[derive(Clone, Debug, Default)]
pub struct LoraFactors {
    values: BTreeMap<String, [Tensor; 2]>,
}
impl LoraFactors {
    pub fn new() -> Self {
        Self::default()
    }
    /// Snapshot the selected trainable A/B parameters without retaining the base.
    pub async fn from_parameters(config: &LoraConfig, parameters: &crate::Parameters) -> Result<Self> {
        let mut factors = Self::new();
        config.check()?;
        for target in &config.targets {
            let [a, b] = LoraConfig::factor_names(target);
            let a = parameters.get(&a)?.variable().tensor();
            let b = parameters.get(&b)?.variable().tensor();
            factors.insert(target.as_ref(), a, b).await?;
        }
        Ok(factors)
    }
    /// Copy the factors of one projection scope from any device, such as the
    /// tensors of a training store. The load that owns the projection checks them
    /// against its geometry when it installs them.
    pub async fn insert(&mut self, scope: impl Into<String>, a: &Tensor, b: &Tensor) -> Result<()> {
        let scope = scope.into();
        for (name, factor) in [("A", a), ("B", b)] {
            ensure!(
                factor.dtype() == DType::F32 && factor.layout().rank() == 2 && factor.quantization().is_none(),
                "LoRA factor {name} of {scope} must be an F32 matrix"
            );
        }
        ensure!(
            a.layout().dim(0) == b.layout().dim(1),
            "LoRA factors of {scope} disagree on the rank"
        );
        ensure!(!self.values.contains_key(&scope), "duplicate LoRA factors for {scope}");
        let mut copies = Vec::with_capacity(2);
        for factor in [a, b] {
            // A transfer already allocates; a host source needs its own storage.
            copies.push(if factor.device().same_device(&Device::Cpu.as_ref()) {
                TensorMut::copy(factor).await?.into_tensor()
            } else {
                factor.detach().to_device(&Device::Cpu).await?
            });
        }
        let b = copies.pop().expect("B factor");
        self.values.insert(scope, [copies.pop().expect("A factor"), b]);
        Ok(())
    }
    /// Every scope with its A and B factors, ordered by scope.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Tensor, &Tensor)> {
        self.values.iter().map(|(scope, [a, b])| (scope.as_str(), a, b))
    }
    pub(crate) fn get(&self, scope: &str) -> Option<&[Tensor; 2]> {
        self.values.get(scope)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_pair_must_fit_even_when_each_matrix_fits() {
        let config = LoraConfig {
            targets: Box::new([Box::default()]),
            rank: isize::MAX as usize / 8 + 1,
            alpha: 1.,
        };
        assert!(config.factor_bytes(1, 1).is_err());
    }

    /// The residual is half a step of the output type plus a part too small for that
    /// type to hold. Rounded by itself it is exactly half a step, and one added to it
    /// ties back to one; the sum formed in F32 lies above the tie and rounds up.
    #[clumsy_compute_macros::test]
    async fn half_precision_output_is_rounded_once() -> Result<()> {
        for (dtype, step) in [(DType::BF16, 2f32.powi(-7)), (DType::F16, 2f32.powi(-10))] {
            let residual = Tensor::from_slice(&[step / 2. + step / 8192.], &[1])?;
            let base = Tensor::from_slice(&[1f32], &[1])?.to_dtype(dtype).await?;
            let sum = add_residual(base, &residual).await?;
            assert_eq!(sum.dtype(), dtype);
            assert_eq!(sum.to_dtype(DType::F32).await?.as_slice::<f32>()?.to_vec(), [1. + step]);
        }
        Ok(())
    }

    #[clumsy_compute_macros::test]
    async fn full_precision_output_keeps_its_type() -> Result<()> {
        let residual = Tensor::from_slice(&[2f32.powi(-20)], &[1])?;
        let sum = add_residual(Tensor::from_slice(&[1f32], &[1])?, &residual).await?;
        assert_eq!(sum.as_slice::<f32>()?.to_vec(), [1. + 2f32.powi(-20)]);
        let sum = add_residual(Tensor::from_slice(&[1f64], &[1])?, &residual).await?;
        assert_eq!(sum.as_slice::<f64>()?.to_vec(), [1. + 2f64.powi(-20)]);
        Ok(())
    }
}
