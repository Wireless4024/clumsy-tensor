//! Muon's EMA and quintic iteration, adapted from Keller Jordan's implementation.
//! See THIRD_PARTY_NOTICES.md and licenses/Muon-MIT.txt for provenance/licensing.
use super::*;
use clumsy_tensor::optim::{
    OptimizerScalar,
    prepare_gradient,
    validate_dense_state,
};

/// Working-precision Muon. Momentum, normalization and Newton-Schulz products
/// use T throughout; there is no implicit BF16 conversion. Normalization is
/// sqrt(sum(x*x)) + epsilon, followed by the original aspect-ratio scaling.
/// This defines a typed variant, not bit parity with upstream's BF16 iteration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MuonConfig<T = f32> {
    pub learning_rate: T,
    pub weight_decay: T,
    pub momentum: T,
    pub epsilon: T,
    pub nesterov: bool,
    pub ns_steps: u32,
    pub coefficients: [T; 3],
}
impl<T: OptimizerScalar> Default for MuonConfig<T> {
    fn default() -> Self {
        let ratio = |n, d| {
            T::from_u64(n)
                .and_then(|n| T::from_u64(d).and_then(|d| n.try_div(d)))
                .expect("Muon defaults are representable in optimizer arithmetic")
        };
        Self {
            learning_rate: ratio(2, 100),
            weight_decay: T::ZERO,
            momentum: ratio(95, 100),
            epsilon: ratio(1, 10_000_000),
            nesterov: true,
            ns_steps: 5,
            coefficients: [ratio(34445, 10000), T::ZERO - ratio(4775, 1000), ratio(20315, 10000)],
        }
    }
}
impl<T: OptimizerScalar> MuonConfig<T> {
    pub fn validate(&self) -> Result<()> {
        StepControls {
            learning_rate: self.learning_rate,
            weight_decay: self.weight_decay,
        }
        .validate()?;
        ensure!(
            self.momentum.finite() && self.momentum >= T::ZERO && self.momentum < T::ONE,
            "Muon momentum must be in [0,1)"
        );
        ensure!(
            self.epsilon.finite() && self.epsilon > T::ZERO,
            "Muon epsilon must be finite and positive"
        );
        ensure!(
            self.coefficients.iter().all(|value| value.finite()),
            "Muon polynomial coefficients must be finite"
        );
        Ok(())
    }
}

binding!(momentum: Option<Rc<str>>);

/// Selects only parameters explicitly declared DenseMatrix in ParameterPolicy.
/// Standard geometry (including embeddings/heads) is left for another optimizer.
/// Missing gradients skip momentum and decay. Empty matrices with a present
/// gradient count as an update without evaluating an undefined aspect ratio.
/// Named state and scheduled controls resume into retained owners as in AdamW.
pub struct Muon<T = f32>(State<T, MuonConfig<T>, Binding, TensorMut>);
optimizer!(Muon, MuonConfig);

impl<T: OptimizerElement + Serialize + DeserializeOwned> Muon<T> {
    pub fn momentum(&self, name: &str) -> Result<&Tensor> {
        Ok(self.0.buffers(name)?.as_tensor())
    }
}

impl<T: OptimizerElement + Serialize + DeserializeOwned> Algorithm<T> for MuonConfig<T> {
    const KEY: &'static str = "muon";
    const NAME: &'static str = "Muon";
    const ID: &'static str = "clumsy.optim.muon.working";
    const VERSION: u32 = 1;
    type Update = (Tensor, Tensor);
    single_buffer!(momentum);

    fn select(parameters: &Parameters) -> Result<Option<Parameters>> {
        Ok(Some(parameters.select(|p| {
            p.resolved_policy().geometry == crate::ParameterGeometry::DenseMatrix
        })?))
    }

    async fn prepare(&self, slot: &Slot<TensorMut>, value: &Tensor, _: u64) -> Result<Self::Update> {
        let gradient = prepare_gradient::<T>(slot.variable.tensor(), value).await?;
        validate_dense_state::<T>(&slot.variable.mutable(), &[&slot.state], &gradient)?;
        clumsy_tensor::no_grad(prepare(slot, &gradient, self)).await
    }

    async fn apply(
        slot: &mut Slot<TensorMut>,
        (momentum, parameter): Self::Update,
        _: Option<&TransferQueue>,
        _: Option<state::MeshStep<'_>>,
    ) -> Result<()> {
        slot.state.set(&momentum).await?;
        slot.variable.mutable().set(&parameter).await
    }
}

async fn prepare<T: OptimizerElement>(
    slot: &Slot<TensorMut>,
    gradient: &Tensor,
    c: &MuonConfig<T>,
) -> Result<(Tensor, Tensor)> {
    let next = slot
        .state
        .add(
            &gradient
                .sub(&slot.state)
                .await?
                .mul_scalar(T::ONE.try_sub(c.momentum)?)
                .await?,
        )
        .await?;
    let parameter = slot.variable.tensor();
    if parameter.numel() == 0 {
        return Ok((next, parameter.detach()));
    }
    let shape: Vec<_> = parameter.layout().dims().collect();
    let transpose = shape[0] > shape[1];
    let mut x = if c.nesterov {
        gradient
            .add(&next.sub(gradient).await?.mul_scalar(c.momentum).await?)
            .await?
    } else {
        next.clone()
    };
    if transpose {
        x = x.permute(&[1, 0])?;
    }
    x = x
        .div(
            &x.mul(&x)
                .await?
                .sum(.., false)
                .await?
                .sqrt()
                .await?
                .add_scalar(c.epsilon)
                .await?,
        )
        .await?;
    // Quintic computation strategy credited upstream to @jxbz, @leloykun and
    // @YouJiacheng. This rank-two path does not import the batched implementation.
    let [a, b, c2] = c.coefficients;
    for _ in 0..c.ns_steps {
        let gram = x.matmul(&x.permute(&[1, 0])?, None).await?;
        let polynomial = gram
            .mul_scalar(b)
            .await?
            .add(&gram.mul_scalar(c2).await?.matmul(&gram, None).await?)
            .await?;
        x = x.mul_scalar(a).await?.add(&polynomial.matmul(&x, None).await?).await?;
    }
    if transpose {
        x = x.permute(&[1, 0])?;
    }
    let scale = if transpose {
        T::from_u64(shape[0].try_into()?)?
            .try_div(T::from_u64(shape[1].try_into()?)?)?
            .try_sqrt()?
    } else {
        T::ONE
    };
    let decay = T::ONE.try_sub(c.learning_rate.try_mul(c.weight_decay)?)?;
    let parameter = parameter
        .to_dtype(T::DTYPE)
        .await?
        .mul_scalar(decay)
        .await?
        .sub(&x.mul_scalar(scale).await?.mul_scalar(c.learning_rate).await?)
        .await?
        .to_dtype(parameter.dtype())
        .await?;
    Ok((next, parameter))
}
