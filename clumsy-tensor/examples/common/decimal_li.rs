//! Compute Li coefficients by expanding L(s) = log xi(s) around s = 1.
//! Build L with Tensor operations, record its ordinary Taylor coefficients, then
//! apply the Li transform. Full mode also checks detached values and differentiates
//! the final transform with respect to the expansion center. Numerical work stays in its dtype.
// Shared by the decimal_li example and the Li tests through `#[path]`; each binary uses a subset.
#![allow(dead_code)]
use clumsy_compute::{
    BigDecimal,
    BigInteger,
    Scalar,
};
use clumsy_tensor::autograd::{
    self,
    ConstantOutputs,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
};
use std::collections::BTreeMap;
use std::time::Instant;
pub const ORDER: usize = 4;
pub fn derivative_key(order: usize) -> String {
    format!("li{order}_center_derivative")
}
fn integer<const N: usize>(value: i64) -> BigDecimal<N> {
    BigDecimal::from(BigInteger::from(value))
}
async fn scalar<const N: usize>(value: BigDecimal<N>, device: &Device) -> Result<Tensor> {
    Tensor::from_slice_on(&[value], &[], device).await
}
fn check<const N: usize>(tensor: &Tensor, device: &Device) -> Result<()> {
    anyhow::ensure!(tensor.dtype() == BigDecimal::<N>::DTYPE, "xi/Li decimal dtype mismatch");
    anyhow::ensure!(
        matches!(tensor.dtype(), DType::DECIMAL128 | DType::DECIMAL512),
        "xi/Li requires a registered decimal width"
    );
    anyhow::ensure!(
        tensor.layout().rank() == 0 && tensor.layout().numel() == 1,
        "xi/Li expects a scalar"
    );
    anyhow::ensure!(
        tensor.device().same_device(&device.as_ref()),
        "xi/Li output owner mismatch"
    );
    Ok(())
}
/// Evaluate L(s) = log xi(s) for real s>=0, including the tracked s=1 path.
///
/// The [xi definition](https://dlmf.nist.gov/25.4.E4) is
/// `xi(s) = s(s-1) * pi^(-s/2) * Gamma(s/2) * zeta(s) / 2`.
/// [Gamma recurrence](https://dlmf.nist.gov/5.5.E1) absorbs `s/2` into
/// `Gamma(1+s/2)`. [Zeta's pole](https://dlmf.nist.gov/25.2) at one has residue one, so
/// `Z(s) = zeta(s) - 1/(s-1)` gives `(s-1)*zeta(s) = 1 + (s-1)*Z(s)`.
/// `deflated_zeta` evaluates the finite, analytic Z directly at one; multiplying
/// it by `s-1` and using `log1p` avoids evaluating the pole. Thus
/// `L(s) = log Gamma(1+s/2) - (s/2)*log pi + log1p((s-1)*Z(s))`.
/// At one, the last term is zero and xi(1) = 1/2.
///
/// This composite uses the existing primitive domain errors and rounding policy.
pub async fn log_xi<const N: usize>(s: &Tensor) -> Result<Tensor> {
    let device = s.device().to_owned();
    check::<N>(s, &device)?;
    let pi = BigDecimal::<N>::pi(&BigDecimal::<N>::default_context())?;
    let log_pi = scalar(pi, &device).await?.log().await?;
    let half = s.div_scalar(integer::<N>(2)).await?;
    let gamma = half.add_scalar(BigDecimal::<N>::ONE).await?.log_gamma().await?;
    let regular = s
        .sub_scalar(BigDecimal::<N>::ONE)
        .await?
        .mul(&s.deflated_zeta().await?)
        .await?;
    gamma
        .sub(&half.mul(&log_pi).await?)
        .await?
        .add(&regular.log1p().await?)
        .await
}
/// Transform `L(1+t) = sum c_k*t^k`, where `c_k = L^(k)(1)/k!`, into Li coefficients.
///
/// The [Li definition](https://arxiv.org/abs/math/0404394), equation (1.3), is
/// `lambda_n = (d^n/ds^n)[s^(n-1)*L(s)] at s=1, divided by (n-1)!`.
/// Expanding `(1+t)^(n-1)*L(1+t)` gives
/// `lambda_n = n*sum binomial(n-1,k-1)*c_k = sum k*binomial(n,k)*c_k` for k=1..n.
/// The constant `c_0` contributes nothing: its product with `s^(n-1)` has degree n-1.
/// Canonical Li values require center one and seeds `[1,0,...]`; Tensor additions
/// below preserve the coefficient history for later differentiation.
pub async fn li_from_log_coefficients<const N: usize>(coefficients: &[Tensor]) -> Result<Vec<Tensor>> {
    anyhow::ensure!(
        coefficients.len() >= 2,
        "Li transform needs constant and linear coefficients"
    );
    let device = coefficients[0].device().to_owned();
    // Start with [0,c_1,2*c_2,3*c_3,...]. Successive adjacent-sum passes expose
    // lambda_1=c_1, lambda_2=2*c_1+2*c_2, lambda_3=3*c_1+6*c_2+3*c_3, ...
    // as the first entry: the weights follow Pascal's binomial recurrence.
    let mut row = vec![scalar(BigDecimal::<N>::ZERO, &device).await?];
    for (k, value) in coefficients.iter().enumerate() {
        check::<N>(value, &device)?;
        if k != 0 {
            row.push(value.mul_scalar(integer::<N>(i64::try_from(k)?)).await?);
        }
    }
    let mut li = Vec::with_capacity(row.len() - 1);
    while row.len() > 1 {
        // Ascending traversal reads the right neighbor before it is replaced.
        for k in 0..row.len() - 1 {
            row[k] = row[k].add(&row[k + 1]).await?;
        }
        row.pop();
        li.push(row[0].clone());
    }
    Ok(li)
}
async fn values<const N: usize>(tensors: &[Tensor], device: &Device) -> Result<Vec<BigDecimal<N>>> {
    let mut result = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        check::<N>(tensor, device)?;
        // Detach the readback handle; the caller's tensors retain their history.
        let host = tensor.detach().contiguous().await?.to_device(&Device::Cpu).await?;
        result.push(host.as_slice::<BigDecimal<N>>()?[0]);
    }
    Ok(result)
}
pub struct Outcome<const N: usize> {
    pub order: usize,
    pub complete: bool,
    pub values: BTreeMap<String, Vec<BigDecimal<N>>>,
    pub seconds: BTreeMap<&'static str, f64>,
}
fn phase<const N: usize>(times: &mut BTreeMap<&'static str, f64>, name: &'static str, start: Instant) {
    let seconds = start.elapsed().as_secs_f64();
    times.insert(name, seconds);
    eprintln!(
        "DECIMAL_LI_PHASE bits={} phase={name} seconds={seconds:.6}",
        32 * (N + 1)
    );
}
/// Verify both Taylor recording modes and one retained center derivative at P4.
pub async fn run<const N: usize>(device: &Device) -> Result<Outcome<N>> {
    run_order::<N>(device, ORDER, false).await
}
/// Compute the selected prefix lambda_1 through lambda_order within primitive capacity.
/// Both modes build the same prefix with retained history. `prefix`
/// (`recorded_only=true`) returns after readback; `full` also checks a detached
/// pass and differentiates the final transform with respect to its center.
/// Full refers to these extra checks at the requested order, not all supported orders.
pub async fn run_order<const N: usize>(device: &Device, order: usize, recorded_only: bool) -> Result<Outcome<N>> {
    let maximum = BigDecimal::<N>::MAX_SPECIAL_ORDER as usize - usize::from(!recorded_only);
    anyhow::ensure!(
        (1..=maximum).contains(&order),
        "xi/Li order must be in 1..={maximum} for {} mode (full mode needs one extra derivative)",
        if recorded_only { "prefix" } else { "full" }
    );
    let total = Instant::now();
    let mut seconds = BTreeMap::new();
    let start = Instant::now();
    let center = scalar(BigDecimal::<N>::ONE, device).await?.with_grad()?;
    let output = log_xi::<N>(&center).await?;
    let xi = output.exp().await?;
    // Seeds [1,0,...] are the input path's coefficients: s(t) = center + t.
    // The formal parameter t gives L(center+t) = c_0 + c_1*t + ... + c_order*t^order,
    // where c_k = L^(k)(center)/k!. No further factorial division is needed.
    let mut seeds = vec![scalar(BigDecimal::<N>::ONE, device).await?];
    for _ in 1..order {
        seeds.push(scalar(BigDecimal::<N>::ZERO, device).await?);
    }
    // A host read completes the native forward work before the phase boundary.
    let saved_xi = values::<N>(&[xi], device).await?;
    phase::<N>(&mut seconds, "forward", start);
    let refs = seeds.iter().collect::<Vec<_>>();
    let start = Instant::now();
    // Keep coefficient history so full mode can later differentiate through it.
    let graph = autograd::taylor_graph(&[&output], &[&center], &[refs.as_slice()], ConstantOutputs::Reject).await?;
    // There is one scalar output per degree; flatten the rows into [c_0,...,c_order].
    let graph = graph.into_iter().map(|mut row| row.remove(0)).collect::<Vec<_>>();
    let li = li_from_log_coefficients::<N>(&graph).await?;
    anyhow::ensure!(
        graph.iter().chain(&li).all(Tensor::requires_grad),
        "xi/Li lost recorded coefficient history"
    );
    let saved_log = values::<N>(&graph, device).await?;
    let saved_li = values::<N>(&li, device).await?;
    phase::<N>(&mut seconds, "recorded_taylor_and_li", start);
    if recorded_only {
        let result = BTreeMap::from([
            ("log_xi_coefficients".into(), saved_log),
            ("li_coefficients".into(), saved_li),
            ("xi_at_one".into(), saved_xi),
        ]);
        phase::<N>(&mut seconds, "total", total);
        return Ok(Outcome {
            order,
            complete: false,
            values: result,
            seconds,
        });
    }
    let start = Instant::now();
    // Repeat the same Taylor/Li computation without retained history and compare values.
    let detached = autograd::taylor(&[&output], &[&center], &[refs.as_slice()], ConstantOutputs::Reject).await?;
    let detached = detached.into_iter().map(|mut row| row.remove(0)).collect::<Vec<_>>();
    let plain_li = li_from_log_coefficients::<N>(&detached).await?;
    anyhow::ensure!(
        detached.iter().chain(&plain_li).all(|v| !v.requires_grad()),
        "xi/Li detached coefficient is tracked"
    );
    let plain_log = values::<N>(&detached, device).await?;
    let plain_li = values::<N>(&plain_li, device).await?;
    anyhow::ensure!(
        saved_log == plain_log && saved_li == plain_li,
        "xi/Li recorded/detached mismatch"
    );
    phase::<N>(&mut seconds, "detached_taylor_and_li", start);
    let start = Instant::now();
    // For c_k(a) = L^(k)(a)/k!, differentiate F_n(a) = sum k*binomial(n,k)*c_k(a)
    // at a=1, n=order. This moves the expansion center while holding the Li index fixed.
    // Since d c_k(a)/da = (k+1)*c_(k+1)(a), full mode needs one extra primitive order.
    let derivative = autograd::grad(&li[order - 1], &[&center]).await?;
    let derivative = values::<N>(&derivative, device).await?;
    anyhow::ensure!(derivative[0] != BigDecimal::<N>::ZERO, "vacuous Li center derivative");
    anyhow::ensure!(
        values::<N>(&graph, device).await? == saved_log && values::<N>(&li, device).await? == saved_li,
        "later differentiation changed saved xi/Li values"
    );
    anyhow::ensure!(
        values::<N>(&[center], device).await? == [BigDecimal::<N>::ONE],
        "later differentiation changed the center"
    );
    let expected_seeds = std::iter::once(BigDecimal::<N>::ONE)
        .chain(std::iter::repeat_n(BigDecimal::<N>::ZERO, order - 1))
        .collect::<Vec<_>>();
    anyhow::ensure!(
        values::<N>(&seeds, device).await? == expected_seeds,
        "later differentiation changed Taylor seeds"
    );
    phase::<N>(&mut seconds, "li_center_gradient", start);
    let mut result = BTreeMap::new();
    result.insert("log_xi_coefficients".into(), saved_log);
    result.insert("li_coefficients".into(), saved_li);
    result.insert("detached_log_xi_coefficients".into(), plain_log);
    result.insert("detached_li_coefficients".into(), plain_li);
    result.insert(derivative_key(order), derivative);
    result.insert("xi_at_one".into(), saved_xi);
    phase::<N>(&mut seconds, "total", total);
    Ok(Outcome {
        order,
        complete: true,
        values: result,
        seconds,
    })
}
pub fn exact_report<const N: usize>(outcome: &Outcome<N>) -> serde_json::Value {
    outcome
        .values
        .iter()
        .map(|(name, values)| {
            (
                name.to_owned(),
                serde_json::Value::Array(
                    values
                        .iter()
                        .map(|v| serde_json::json!([v.coefficient().to_string(), v.scale()]))
                        .collect(),
                ),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}
