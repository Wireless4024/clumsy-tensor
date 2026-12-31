use clumsy_compute::{
    BigDecimal,
    BigInteger,
    ops::{
        Gelu,
        GeluVariant,
        Sigmoid,
        SigmoidVariant,
        Silu,
        SiluVariant,
    },
};
use clumsy_tensor::{
    Result,
    Tensor,
    TensorElement,
    autograd::{
        BackwardMode,
        ConstantOutputs::Reject,
        backward,
        grad,
        jvp_graph,
        vjp_graph,
    },
    capture,
};

#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;

async fn apply(name: &str, x: &Tensor, alpha: impl TensorElement) -> Result<Tensor> {
    match name {
        "sigmoid" => x.sigmoid().await,
        "silu" => x.silu().await,
        "elu" => x.elu(alpha).await,
        "erf" => x.erf().await,
        "normcdf" => x.normcdf().await,
        "quick" => x.apply(Gelu::new(GeluVariant::Quick)).await,
        "tanh" => x.apply(Gelu::new(GeluVariant::Tanh)).await,
        "full" => x.gelu_erf().await,
        _ => unreachable!(),
    }
}

const FUNCTIONS: [&str; 8] = ["sigmoid", "silu", "elu", "erf", "normcdf", "quick", "tanh", "full"];

async fn derivatives<const N: usize>() -> Result<()>
where
    BigDecimal<N>: TensorElement,
{
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../clumsy-compute/tests/fixtures/big_decimal_activation.json"
    ))?;
    let cases = &fixture[N.to_string()];
    let alpha = value::<N>(&cases["alpha"]);
    let tolerance = BigDecimal::<N>::from_parts(BigInteger::ONE, BigDecimal::<N>::max_precision() as i32 - 5);
    for name in FUNCTIONS {
        let rows = cases["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row[0] == name)
            .collect::<Vec<_>>();
        let input = rows
            .iter()
            .map(|row| [BigDecimal::ZERO, value::<N>(&row[1])])
            .collect::<Vec<_>>();
        let len = input.len();
        let x = Tensor::from_slice(input.as_flattened(), &[len, 2])?
            .narrow(1, 1, 1)?
            .with_grad()?;
        let y = apply(name, &x, alpha).await?;
        let expected = rows.iter().map(|row| value::<N>(&row[2])).collect::<Vec<_>>();
        assert_eq!(&*y.detach().as_slice::<BigDecimal<N>>()?, expected, "{name}");

        let mut seeds = vec![BigDecimal::<N>::ONE; len];
        // The seed is live even when its value is zero. Its own derivative
        // must recover the unscaled slope at that lane.
        seeds[2] = BigDecimal::ZERO;
        let seed = Tensor::from_slice(&seeds, &[len, 1])?.with_grad()?;
        let check = async |t: &Tensor, column: usize, seeded: bool| -> Result<()> {
            let dense = t.detach().contiguous().await?;
            let values = dense.as_slice::<BigDecimal<N>>()?;
            assert_eq!(values.len(), len);
            for (i, &actual) in values.iter().enumerate() {
                let expected = if seeded && seeds[i] == BigDecimal::ZERO {
                    BigDecimal::ZERO
                } else {
                    value::<N>(&rows[i][column])
                };
                assert!(
                    (actual - expected).abs() <= tolerance * expected.abs(),
                    "{name} lane {i} column {column}: {actual:e} != {expected:e}"
                );
            }
            Ok(())
        };
        let terminal = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        check(terminal.get(&x)?.unwrap(), 3, true).await?;
        let reverse = vjp_graph(&[(&y, &seed)], &[&x], Reject).await?.remove(0);
        let forward = jvp_graph(&[&y], &[&x], &[&seed], Reject).await?.remove(0);
        for derivative in [reverse, forward] {
            check(&derivative, 3, true).await?;
            let next = grad(&derivative.sum(.., false).await?, &[&x, &seed]).await?;
            check(&next[0], 4, true).await?;
            check(&next[1], 3, false).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn mpfr_derivatives() -> Result<()> {
    derivatives::<3>().await?;
    derivatives::<15>().await
}

async fn dispatch<const N: usize>() -> Result<()>
where
    BigDecimal<N>: TensorElement,
{
    let one = BigDecimal::<N>::ONE;
    let zero = BigDecimal::<N>::ZERO;
    let x = Tensor::from_slice(&[-one, zero, one], &[3])?.broadcast_as(&[2, 3])?;
    let empty = Tensor::from_slice::<BigDecimal<N>>(&[], &[0, 1])?;
    for name in FUNCTIONS {
        assert_eq!(apply(name, &empty, one).await?.numel(), 0);
        let result = capture::with_capture(async {
            capture::input("x", &x)?;
            apply(name, &x, one).await
        })
        .await;
        if name == "elu" {
            assert!(result.is_err());
        } else {
            let result = result?;
            let op = if matches!(name, "full" | "quick" | "tanh") {
                "gelu"
            } else {
                name
            };
            assert_eq!(result.trace.nodes[0].operation.kind, format!("clumsy.math.{op}"));
            let values = result.output.as_slice::<BigDecimal<N>>()?;
            assert_eq!(values.len(), 6);
            assert_eq!(values[..3], values[3..]);
        }
    }
    let values = |x: Tensor| -> Result<_> { Ok(x.as_slice::<BigDecimal<N>>()?.to_vec()) };
    let sigmoid = values(x.sigmoid().await?)?;
    let silu = values(x.silu().await?)?;
    for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
        assert_eq!(values(x.apply(Sigmoid::new(variant)).await?)?, sigmoid);
    }
    for variant in [SiluVariant::Native, SiluVariant::Accurate] {
        assert_eq!(values(x.apply(Silu::new(variant)).await?)?, silu);
    }
    assert_eq!(values(x.gelu().await?)?, values(x.apply(Gelu::default()).await?)?);
    assert!(x.elu(1.0f64).await.is_err());
    let huge = BigDecimal::<N>::from_parts(BigInteger::ONE, -100);
    let seed = Tensor::from_slice(&[one; 2], &[2])?;
    for (input, alpha, expected) in [([huge, zero], -one, [one, one]), ([-huge, zero], zero, [zero, one])] {
        let x = Tensor::from_slice(&input, &[2])?.with_grad()?;
        let y = x.elu(alpha).await?;
        let vjp = vjp_graph(&[(&y, &seed)], &[&x], Reject).await?.remove(0);
        assert_eq!(values(vjp.detach().contiguous().await?)?, expected);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn capture_variants_and_empty_inputs() -> Result<()> {
    dispatch::<3>().await?;
    dispatch::<15>().await
}
