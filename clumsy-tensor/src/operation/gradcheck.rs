//! Opt-in development helper for deterministic smooth CPU F64 operations.
//! Checks mathematics through public invoke/backward, not raw-kernel safety,
//! stochastic replay, discontinuities, low-bit rounding or surrogate quantizers.
use super::{
    TensorOperation,
    invoke,
};
use crate::{
    DType,
    Device,
    Result,
    StorageFormat,
    Tensor,
    TensorOutputs,
};
use anyhow::{
    Context,
    ensure,
};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub epsilon: f64,
    pub absolute_tolerance: f64,
    pub relative_tolerance: f64,
    pub max_elements: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            epsilon: 1e-5,
            absolute_tolerance: 1e-7,
            relative_tolerance: 1e-5,
            max_elements: 64,
        }
    }
}
#[derive(Debug)]
pub struct Report {
    pub checked_elements: usize,
    pub max_absolute_error: f64,
}
async fn values(value: &Tensor) -> Result<Vec<f64>> {
    ensure!(
        value.device() == Device::Cpu.as_ref() && value.format() == StorageFormat::Dense(DType::F64),
        "gradient checker needs dense CPU F64 values"
    );
    let result = value.detach().contiguous().await?.as_slice::<f64>()?.to_vec();
    ensure!(
        result.iter().all(|v| v.is_finite()),
        "gradient checker values must be finite"
    );
    Ok(result)
}
async fn outputs<O: TensorOutputs, const N: usize>(output: O, seeds: &[Tensor; N]) -> Result<Vec<Tensor>> {
    let mut result = Vec::new();
    output.visit(&mut |t| result.push(t.clone()));
    ensure!(result.len() == N, "gradient checker output arity mismatch");
    for (output, seed) in result.iter().zip(seeds) {
        ensure!(
            output.layout().dims().eq(seed.layout().dims()),
            "gradient checker seed shape mismatch"
        );
        values(output).await?;
    }
    Ok(result)
}
/// Compare the VJP against central differences of the seeded output objective.
/// The factory creates a fresh owned operation for each evaluation; no Clone
/// requirement is imposed. Each input PORT is an independent logical variable,
/// even if supplied handles share storage. Tied-value accumulation is a separate
/// integration test. All supplied data is copied; caller values are never changed.
pub async fn check<Op: TensorOperation<I, O>, const I: usize, const O: usize>(
    mut factory: impl FnMut() -> Op,
    inputs: &[Tensor; I],
    seeds: &[Tensor; O],
    options: Options,
) -> Result<Report> {
    async {
        crate::reject_capture("finite-difference gradient checking")?;
        ensure!(options.epsilon.is_finite() && options.epsilon>0. && options.absolute_tolerance.is_finite() && options.absolute_tolerance>=0.
            && options.relative_tolerance.is_finite() && options.relative_tolerance>=0.,"invalid gradient checker tolerances/step");
        let denominator=2.*options.epsilon;
        ensure!(denominator.is_finite(),"gradient checker doubled step must remain finite");
        let count=inputs.iter().try_fold(0usize,|n,t|n.checked_add(t.numel()).ok_or_else(||anyhow::anyhow!("gradient checker extent overflow")))?;
        ensure!(count<=options.max_elements,"gradient checker input exceeds max_elements");
        let mut original=Vec::with_capacity(I);let mut seed_values=Vec::with_capacity(O);
        for input in inputs {original.push(values(input).await?);}
        for seed in seeds {seed_values.push(values(seed).await?);}
        let shapes=inputs.iter().map(|t|t.layout().dims().collect::<Vec<_>>()).collect::<Vec<_>>();
        let make_inputs=|data:&[Vec<f64>],tracked:bool|->Result<[Tensor;I]> {
            data.iter().zip(&shapes).map(|(data,shape)| {
                let t=Tensor::from_slice(data,shape)?;if tracked {t.with_grad()} else {Ok(t)}
            }).collect::<Result<Vec<_>>>()?.try_into().map_err(|_|anyhow::anyhow!("gradient checker input arity"))
        };
        // Explicitly enable ordinary forward recording even under ambient no_grad.
        let (leaves,gradients)=crate::autograd::with_recording(async {
            let leaves=make_inputs(&original,true)?;let output=outputs(invoke(factory(),&leaves).await?,seeds).await?;
            let mut objective=None;
            for (value,seed) in output.iter().zip(seeds) {
                let term=value.mul(&seed.detach()).await?.sum(.., false).await?;
                objective=Some(match objective {Some(previous)=>term.add(&previous).await?,None=>term});
            }
            let objective = objective.ok_or_else(|| anyhow::anyhow!("gradient checker needs outputs"))?;
            let gradients = crate::autograd::backward(&objective, None, crate::autograd::BackwardMode::Detached).await?;
            Ok::<_,crate::Error>((leaves,gradients))
        }).await?;
        let mut analytical=Vec::with_capacity(I);
        for leaf in &leaves {analytical.push(values(gradients.get(leaf)?.ok_or_else(||anyhow::anyhow!("missing requested gradient"))?).await?);}
        let mut report=Report {checked_elements:0,max_absolute_error:0.};
        for port in 0..I {for element in 0..original[port].len() {
            let value=original[port][element];let mut evaluate=async |shift:f64|->Result<f64> {
                let mut data=original.clone();let changed=value+shift;
                ensure!(changed.is_finite() && changed!=value,"perturbation is not representable at input {} index {element}",Op::INPUTS[port]);
                data[port][element]=changed;
                let result=crate::no_grad(async {invoke(factory(),&make_inputs(&data,false)?).await}).await?;
                let result=outputs(result,seeds).await?;let mut total=0.;
                for (value,seed) in result.iter().zip(&seed_values) {for (value,seed) in values(value).await?.into_iter().zip(seed) {total+=value*seed;}}
                ensure!(total.is_finite(),"nonfinite finite-difference objective");Ok(total)
            };
            let plus=evaluate(options.epsilon).await?;let minus=evaluate(-options.epsilon).await?;
            let numerical=(plus-minus)/denominator;let analytical=analytical[port][element];
            let error=(numerical-analytical).abs();let allowed=options.absolute_tolerance+options.relative_tolerance*numerical.abs().max(analytical.abs());
            ensure!(numerical.is_finite() && error<=allowed,"input {} index {element}: VJP {analytical} differs from central difference {numerical} (error {error}, allowance {allowed})",Op::INPUTS[port]);
            report.max_absolute_error=report.max_absolute_error.max(error);report.checked_elements+=1;
        }}Ok(report)
    }.await.with_context(||Op::KEY)
}
