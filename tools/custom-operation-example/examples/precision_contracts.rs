//! Downstream precision contracts over the production graph, not the local spike.
use clumsy_compute::ops::Policy;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::{
    self,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    TensorOperation,
    Vjp,
    fma::Fma,
};
use clumsy_tensor::{
    DType,
    Device,
    F8E4M3FN,
    GradientSpec,
    OutputSpec,
    Result,
    StorageFormat,
    Tensor,
    ValueSpec,
};

const FACTOR: f64 = 1. + 1. / 16_777_216.;
struct Wide;
impl Operation for Wide {
    const KEY: &'static str = "example.fp8-wide-local";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl TensorOperation<1, 1> for Wide {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        anyhow::ensure!(
            x.format == StorageFormat::Dense(DType::F8E4M3FN) && x.owner == Device::Cpu,
            "example expects CPU E4M3FN"
        );
        anyhow::ensure!(
            g.as_ref().is_none_or(|g| g.dtype() == DType::F32),
            "input cotangent must remain F32"
        );
        let shape = x.layout.dims().collect::<Vec<_>>();
        Ok([OutputSpec {
            value: ValueSpec::dense::<f64>(&shape, x.owner.clone())?,
            cotangent: Some(GradientSpec::dense::<f64>(&shape, x.owner.clone())?),
        }])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        cx.finish(x.to_dtype(DType::F64).await?.mul_scalar(FACTOR).await?, |_| Ok(self))
    }
}
impl Vjp<1, 1> for Wide {
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        Ok([if !needed {
            Contribution::Unrequested
        } else if let Some(g) = g {
            // Local F64 arithmetic, followed by an explicit edge conversion.
            Contribution::Value(g.mul_scalar(FACTOR).await?.to_dtype(DType::F32).await?)
        } else {
            Contribution::Zero
        }])
    }
}

struct DifferentInputs;
impl Operation for DifferentInputs {
    const KEY: &'static str = "example.distinct-input-cotangents";
    const INPUTS: &'static [&'static str] = &["narrow_value", "wide_value"];
}
impl TensorOperation<2, 1> for DifferentInputs {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, x: &[ValueSpec; 2], g: &[Option<GradientSpec>; 2]) -> Result<[OutputSpec; 1]> {
        for i in 0..2 {
            anyhow::ensure!(
                x[i].owner == Device::Cpu && x[i].format == StorageFormat::Dense([DType::F32, DType::F64][i]),
                "input signature mismatch"
            );
            anyhow::ensure!(
                g[i].as_ref().is_none_or(|g| g.dtype() == [DType::F64, DType::F32][i]),
                "input cotangent signature mismatch"
            );
        }
        anyhow::ensure!(x[0].layout.dims().eq(x[1].layout.dims()), "shapes differ");
        let shape = x[0].layout.dims().collect::<Vec<_>>();
        Ok([OutputSpec {
            value: ValueSpec::dense::<f64>(&shape, Device::Cpu)?,
            cotangent: Some(GradientSpec::dense::<f64>(&shape, Device::Cpu)?),
        }])
    }
    async fn forward(self, [a, b]: &[Tensor; 2], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        cx.finish(a.to_dtype(DType::F64).await?.add(b).await?, |_| Ok(self))
    }
}
impl Vjp<2, 1> for DifferentInputs {
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        [g]: &[Option<&Tensor>; 1],
        needed: [bool; 2],
    ) -> Result<[Contribution; 2]> {
        let mut values = core::array::from_fn(|i| {
            if needed[i] {
                Contribution::Zero
            } else {
                Contribution::Unrequested
            }
        });
        if let Some(g) = g {
            if needed[0] {
                values[0] = Contribution::Value((*g).clone());
            }
            if needed[1] {
                values[1] = Contribution::Value(g.to_dtype(DType::F32).await?);
            }
        }
        Ok(values)
    }
}
#[clumsy_compute_macros::main]
async fn main() -> Result<()> {
    for reverse in [false, true] {
        let x = Tensor::from_slice(&[F8E4M3FN::from_f32(2.)], &[1])?.with_grad()?;
        let multiplier = Tensor::from_slice(&[F8E4M3FN::from_f32(0.25)], &[])?;
        let addend = Tensor::from_slice(&[F8E4M3FN::from_f32(0.5)], &[])?;
        let fma = async || {
            operation::invoke(Fma(Policy::Full), &[x.clone(), multiplier.clone(), addend.clone()])
                .await?
                .to_dtype(DType::F32)
                .await
        };
        let wide = async || {
            operation::invoke(Wide, std::array::from_ref(&x))
                .await?
                .to_dtype(DType::F32)
                .await
        };
        let (a, b) = if reverse {
            (wide().await?, fma().await?)
        } else {
            (fma().await?, wide().await?)
        };
        let seed = Tensor::from_slice(&[3f32], &[1])?;
        let store = backward(&a.add(&b).await?, Some(&seed), BackwardMode::Detached).await?;
        let expected = 3f32 * 0.25 + (3f64 * FACTOR) as f32;
        assert_ne!(
            expected,
            3f32 * 0.25 + 3f32 * (FACTOR as f32),
            "fixture must detect premature narrowing"
        );
        assert_eq!(store.get(&x)?.unwrap().as_slice::<f32>()?, [expected]);
        assert_eq!(x.gradient_spec().unwrap().dtype(), DType::F32);
    }
    let a = Tensor::from_slice(&[2f32], &[1])?.with_grad_dtype(DType::F64)?;
    let b = Tensor::from_slice(&[3f64], &[1])?.with_grad_dtype(DType::F32)?;
    let y = operation::invoke(DifferentInputs, &[a.clone(), b.clone()]).await?;
    let seed = Tensor::from_slice(&[1e-50f64], &[1])?;
    let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&a)?.unwrap().as_slice::<f64>()?, [1e-50]);
    assert_eq!(gradients.get(&b)?.unwrap().as_slice::<f32>()?, [0.]);
    println!(
        "PRECISION_CONTRACTS_PASS: branch order, explicit rounding, distinct per-input cotangents and sub-F32 seed"
    );
    Ok(())
}
