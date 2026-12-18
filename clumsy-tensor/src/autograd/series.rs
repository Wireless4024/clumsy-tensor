//! Explicit ordinary-coefficient algebra; no graph traversal or operator inference.
use crate::operation::{
    creation,
    shape,
};
use crate::{
    DType,
    Result,
    Tanh,
    TanhVariant,
    Tensor,
    TensorError,
};
use anyhow::{
    Context,
    ensure,
};

async fn execute<T>(work: impl core::future::Future<Output = Result<T>>) -> Result<T> {
    crate::reject_capture("Taylor coefficient execution inside forward capture")?;
    super::with_recording(work).await
}
fn domain(value: &Tensor) -> Result<()> {
    super::functional::domain(value)?;
    crate::spec::extent(value.layout(), value.dtype())
}
fn owner(value: &Tensor, first: &Tensor) -> Result<()> {
    if value.dtype() != first.dtype() {
        return Err(TensorError::DType {
            expected: first.dtype(),
            actual: value.dtype(),
        }
        .into());
    }
    if !value.device().same_device(&first.device()) {
        return Err(TensorError::BackendMismatch.into());
    }
    Ok(())
}
fn compatible(value: &Tensor, first: &Tensor) -> Result<()> {
    domain(value)?;
    owner(value, first)?;
    ensure!(
        value.layout().dims().eq(first.layout().dims()),
        "Taylor coefficients require matching shapes"
    );
    Ok(())
}
async fn zero(value: &Tensor) -> Result<Tensor> {
    crate::data::scalar_like(value, 0.)
        .await?
        .broadcast_as(&value.layout().dims().collect::<Vec<_>>())
}
async fn scale(value: &Tensor, factor: f64) -> Result<Tensor> {
    match value.dtype() {
        DType::F32 => value.mul_scalar(factor as f32).await,
        DType::F64 => value.mul_scalar(factor).await,
        _ => unreachable!(),
    }
}

// Preserve primitive arithmetic order; decimal degree factors never pass
// through a floating reciprocal.
pub(crate) async fn degree_scale(value: &Tensor, degree: usize, divide: bool) -> Result<Tensor> {
    macro_rules! decimal {
        ($n:literal) => {{
            let factor = clumsy_compute::BigDecimal::<$n>::from(clumsy_compute::BigInteger::from(degree as u128));
            if divide {
                value.div_scalar(factor).await
            } else {
                value.mul_scalar(factor).await
            }
        }};
    }
    match value.dtype() {
        DType::DECIMAL128 => decimal!(3),
        DType::DECIMAL512 => decimal!(15),
        _ => scale(value, if divide { 1. / degree as f64 } else { degree as f64 }).await,
    }
}

/// A nonempty finite formal polynomial `sum_k a[k] * t^k`.
///
/// Coefficients are ordinary coefficients, not factorial-scaled derivatives.
/// Missing degrees are declared structural zeros; do not use zero extension to
/// infer an unknown analytic tail. Stored numerical zeros are never pruned.
/// Dense F32/F64 or registered decimal coefficients share logical shape, dtype and exact device owner,
/// with matching primal/cotangent dtype. Aliases and nonleaf histories are legal.
///
/// Operations record graphs even inside `no_grad`, restoring the caller's mode.
/// They retain existing histories; they cannot recover producers created under
/// `no_grad`. Later differentiation still requires those producers' derivative
/// capabilities. This explicit algebra does not preflight arbitrary input graphs
/// or replace `jet_graph`. Capture and implicit device transfer are rejected.
/// As with Tensor, do not mutate saved backing storage before differentiation.
#[derive(Clone)]
pub struct TaylorSeries {
    coefficients: Vec<Tensor>,
}
impl TaylorSeries {
    /// Own coefficient handles in increasing degree order, including degree zero.
    pub fn new(coefficients: Vec<Tensor>) -> Result<Self> {
        crate::reject_capture("Taylor coefficient execution inside forward capture")?;
        let first = coefficients
            .first()
            .context("Taylor series requires a degree-zero coefficient")?;
        domain(first)?;
        for value in &coefficients[1..] {
            compatible(value, first)?;
        }
        Ok(Self { coefficients })
    }
    /// A constant polynomial; the value's original graph is retained.
    pub fn constant(value: Tensor) -> Result<Self> {
        Self::new(vec![value])
    }
    /// Highest stored degree, including explicitly stored numerical zeros.
    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }
    pub fn coefficients(&self) -> &[Tensor] {
        &self.coefficients
    }
    pub fn into_coefficients(self) -> Vec<Tensor> {
        self.coefficients
    }
    /// Append the next degree. A rejected append leaves the logical series intact.
    pub fn push(&mut self, value: Tensor) -> Result<()> {
        crate::reject_capture("Taylor coefficient execution inside forward capture")?;
        compatible(&value, &self.coefficients[0])?;
        self.coefficients.try_reserve(1)?;
        self.coefficients.push(value);
        Ok(())
    }
    /// Clone a stored coefficient or return a correctly shaped structural zero.
    /// Work for an absent degree is independent of the requested degree.
    pub async fn coefficient(&self, degree: usize) -> Result<Tensor> {
        execute(self.get_or_zero(degree)).await
    }
    /// Evaluate the stored finite polynomial at a scalar Tensor argument.
    /// The argument shares coefficient dtype/owner and retains its own history,
    /// including when its numerical value is zero. No unknown tail is inferred.
    pub async fn evaluate(&self, argument: &Tensor) -> Result<Tensor> {
        self.evaluate_through(argument, self.order()).await
    }
    /// Evaluate only degrees zero through `degree`, inclusive, using Horner's rule.
    /// Reject a degree above the stored prefix instead of silently truncating it.
    /// A degree-zero result retains the original coefficient identity; the scalar
    /// argument is still validated. This operation records inside `no_grad`.
    pub async fn evaluate_through(&self, argument: &Tensor, degree: usize) -> Result<Tensor> {
        execute(async {
            domain(argument)?;
            owner(argument, &self.coefficients[0])?;
            ensure!(
                argument.layout().rank() == 0,
                "Taylor evaluation argument must have scalar rank"
            );
            ensure!(degree <= self.order(), "Taylor evaluation degree exceeds stored prefix");
            let mut value = self.coefficients[degree].clone();
            for coefficient in self.coefficients[..degree].iter().rev() {
                value = value.mul(argument).await?.add(coefficient).await?;
            }
            Ok(value)
        })
        .await
    }
    async fn get_or_zero(&self, degree: usize) -> Result<Tensor> {
        match self.coefficients.get(degree) {
            Some(value) => Ok(value.clone()),
            None => zero(&self.coefficients[0]).await,
        }
    }
    async fn bilinear(&self, rhs: &Self, degree: usize, matrix: bool) -> Result<Tensor> {
        owner(&rhs.coefficients[0], &self.coefficients[0])?;
        let first = degree.saturating_sub(rhs.order());
        let last = degree.min(self.order());
        let mut sum: Option<Tensor> = None;
        for i in first..=last {
            let a = &self.coefficients[i];
            let b = &rhs.coefficients[degree - i];
            let term = if matrix {
                a.matmul(b, None).await?
            } else {
                a.mul(b).await?
            };
            sum = Some(if let Some(sum) = sum {
                sum.add(&term).await?
            } else {
                term
            });
        }
        match sum {
            Some(sum) => Ok(sum),
            None => {
                // Validate shapes even for an empty convolution. This primal operation
                // is bounded by tensor sizes, never by the requested absent degree.
                let primal = if matrix {
                    self.coefficients[0].matmul(&rhs.coefficients[0], None).await?
                } else {
                    self.coefficients[0].mul(&rhs.coefficients[0]).await?
                };
                zero(&primal).await
            }
        }
    }
    /// Coefficient of the broadcast elementwise product, using ordinary convolution.
    pub async fn mul_coefficient(&self, rhs: &Self, degree: usize) -> Result<Tensor> {
        execute(self.bilinear(rhs, degree, false)).await
    }
    /// Coefficient of the ordered matrix product; factor order is never reversed.
    pub async fn matmul_coefficient(&self, rhs: &Self, degree: usize) -> Result<Tensor> {
        execute(self.bilinear(rhs, degree, true)).await
    }
    /// Coefficient of `self * weight + bias`. Each bias coefficient must broadcast
    /// to the matrix-product shape without enlarging it. Constant bias enters only
    /// degree zero; varying weights and varying bias retain their own histories.
    pub async fn affine_coefficient(&self, weight: &Self, bias: &Self, degree: usize) -> Result<Tensor> {
        execute(async {
            owner(&bias.coefficients[0], &self.coefficients[0])?;
            let value = self.bilinear(weight, degree, true).await?;
            let b = bias.coefficients[0].layout();
            let shape = value.layout();
            ensure!(b.rank() <= shape.rank(), "Taylor affine bias rank exceeds product rank");
            let leading = shape.rank() - b.rank();
            ensure!(
                (0..b.rank()).all(|i| b.dim(i) == 1 || b.dim(i) == shape.dim(leading + i)),
                "Taylor affine bias cannot broadcast to product shape"
            );
            match bias.coefficients.get(degree) {
                Some(b) => value.add(b).await,
                None => Ok(value),
            }
        })
        .await
    }
    /// Apply Tensor's reshape semantics to one zero-extended coefficient.
    pub async fn reshape_coefficient(&self, degree: usize, dims: &[usize]) -> Result<Tensor> {
        execute(async { self.get_or_zero(degree).await?.reshape(dims) }).await
    }
    /// Apply Tensor's read-only broadcast semantics to one coefficient.
    pub async fn broadcast_coefficient(&self, degree: usize, dims: &[usize]) -> Result<Tensor> {
        execute(async { self.get_or_zero(degree).await?.broadcast_as(dims) }).await
    }
    /// Broadcast every stored coefficient, preserving finite support and history.
    pub fn broadcast_as(&self, dims: &[usize]) -> Result<Self> {
        Self::new(
            self.coefficients
                .iter()
                .map(|v| v.broadcast_as(dims))
                .collect::<Result<Vec<_>>>()?,
        )
    }
    /// Concatenate one degree, padding unequal finite supports with structural
    /// zeros of each operand's original shape. Tensor's axis/shape rules apply.
    pub async fn cat_coefficient(inputs: &[&Self], axis: usize, degree: usize) -> Result<Tensor> {
        execute(async {
            let first = inputs.first().context("Taylor concatenation requires inputs")?;
            for input in inputs {
                owner(&input.coefficients[0], &first.coefficients[0])?;
            }
            let mut values = Vec::with_capacity(inputs.len());
            for value in inputs {
                values.push(value.get_or_zero(degree).await?);
            }
            shape::cat(&values.iter().collect::<Vec<_>>(), axis).await
        })
        .await
    }
}

/// Incremental accurate-tanh ordinary coefficients with retained reverse graphs.
///
/// `final_order` is the highest output degree, inclusive. Inputs must arrive
/// sequentially from degree zero with the TaylorSeries metadata contract.
/// Uncomputed outputs are unknown and cannot be zero-extended. The recurrence
/// caches the slope, using certified sech(x)^2 at decimal degree zero and
/// the ordinary convolution thereafter, omitting its unused final coefficient.
/// A failed push commits
/// no input/output/slope coefficient, so the next valid input can be retried.
pub struct TanhSeries {
    final_order: usize,
    input: Vec<Tensor>,
    output: Vec<Tensor>,
    slope: Vec<Tensor>,
}
impl TanhSeries {
    pub fn new(final_order: usize) -> Result<Self> {
        crate::reject_capture("Taylor coefficient execution inside forward capture")?;
        let count = final_order.checked_add(1).context("tanh coefficient count overflow")?;
        ensure!(
            count <= isize::MAX as usize / std::mem::size_of::<Tensor>(),
            "tanh coefficient count exceeds addressable storage"
        );
        Ok(Self {
            final_order,
            input: Vec::new(),
            output: Vec::new(),
            slope: Vec::new(),
        })
    }
    pub fn final_order(&self) -> usize {
        self.final_order
    }
    /// Only the completed prefix; its unknown tail is not a finite-polynomial zero.
    pub fn coefficients(&self) -> &[Tensor] {
        &self.output
    }
    pub fn coefficient(&self, degree: usize) -> Result<&Tensor> {
        self.output
            .get(degree)
            .context("tanh coefficient has not been computed")
    }
    pub async fn push(&mut self, input: Tensor) -> Result<Tensor> {
        execute(async {
            let k = self.input.len();
            ensure!(k <= self.final_order, "tanh coefficient sequence is complete");
            if let Some(first) = self.input.first() {
                compatible(&input, first)?;
            } else {
                domain(&input)?;
            }
            self.input.try_reserve(1)?;
            self.output.try_reserve(1)?;
            if k < self.final_order {
                self.slope.try_reserve(1)?;
            }
            let y = if k == 0 {
                input.apply(Tanh::new(TanhVariant::Accurate)).await?
            } else {
                let mut sum: Option<Tensor> = None;
                for j in 1..=k {
                    let x = if j == k { &input } else { &self.input[j] };
                    let term = degree_scale(&x.mul(&self.slope[k - j]).await?, j, false).await?;
                    sum = Some(if let Some(sum) = sum {
                        sum.add(&term).await?
                    } else {
                        term
                    });
                }
                degree_scale(&sum.expect("nonzero degree"), k, true).await?
            };
            let decimal = matches!(input.dtype(), DType::DECIMAL128 | DType::DECIMAL512);
            let slope = if k == 0 && k < self.final_order && decimal {
                Some(input.apply(clumsy_compute::ops::TanhSlope).await?)
            } else if k < self.final_order {
                let mut square: Option<Tensor> = None;
                for i in 0..=k {
                    let a = if i == k { &y } else { &self.output[i] };
                    let b = if k - i == k { &y } else { &self.output[k - i] };
                    let term = a.mul(b).await?;
                    square = Some(if let Some(sum) = square {
                        sum.add(&term).await?
                    } else {
                        term
                    });
                }
                let square = square.expect("degree-zero term");
                Some(if k == 0 {
                    creation::ones_like(&y).await?.sub(&square).await?
                } else if decimal {
                    square.neg().await?
                } else {
                    scale(&square, -1.).await?
                })
            } else {
                None
            };
            self.input.push(input);
            self.output.push(y.clone());
            if let Some(slope) = slope {
                self.slope.push(slope);
            }
            Ok(y)
        })
        .await
    }
}
