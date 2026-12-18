//! CPU floating Gamma-family rules, independent coefficients and retained histories.
use clumsy_tensor::operation::special;
#[expect(
    clippy::approx_constant,
    reason = "generated MPFR reference values remain independent literal fixtures"
)]
#[path = "../../clumsy-compute/tests/common/float_gamma_reference.rs"]
mod reference;
use clumsy_compute::ops::{
    LogGammaCoefficient,
    Polygamma,
};
use clumsy_tensor::autograd::{
    self,
    ConstantOutputs,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;

async fn make(dtype: DType, values: &[f64], shape: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => {
            Tensor::from_slice_on(
                &values.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                shape,
                &Device::Cpu,
            )
            .await
        }
        DType::F64 => Tensor::from_slice_on(values, shape, &Device::Cpu).await,
        _ => unreachable!(),
    }
}
async fn scalar(dtype: DType, value: f64) -> Result<Tensor> {
    make(dtype, &[value], &[]).await
}
async fn host(tensor: &Tensor) -> Result<Vec<f64>> {
    assert!(tensor.device().same_device(&Device::Cpu.as_ref()));
    let dense = tensor.detach().contiguous().await?;
    match tensor.dtype() {
        DType::F32 => Ok(dense.as_slice::<f32>()?.iter().map(|&v| f64::from(v)).collect()),
        DType::F64 => Ok(dense.as_slice::<f64>()?.to_vec()),
        _ => panic!("floating Gamma output changed dtype"),
    }
}
async fn check(tensor: &Tensor, dtype: DType, expected: &[f64], name: &str) -> Result<()> {
    assert_eq!(tensor.dtype(), dtype);
    assert_eq!(tensor.numel(), expected.len());
    let relative = if dtype == DType::F32 { 2e-5 } else { 2e-12 };
    for (actual, &expected) in host(tensor).await?.into_iter().zip(expected) {
        assert!(
            actual.is_finite() && expected.is_finite(),
            "{name}: {actual} != {expected}"
        );
        assert!(
            (actual - expected).abs() <= relative * expected.abs(),
            "{name}: {actual:e} != {expected:e}, absolute error {:e}",
            (actual - expected).abs()
        );
    }
    Ok(())
}
async fn apply(x: &Tensor, function: &str, order: u32) -> Result<Tensor> {
    match function {
        "gamma" => x.gamma().await,
        "log_gamma" => x.log_gamma().await,
        "coefficient" => x.log_gamma_coefficient(order).await,
        "polygamma" => x.polygamma(order).await,
        _ => unreachable!(),
    }
}

async fn layouts_and_prefix(dtype: DType) -> Result<()> {
    let inputs = [0.5, 1.5, 32.5];
    let cases = if dtype == DType::F32 {
        reference::F32_SCALARS
    } else {
        reference::F64_SCALARS
    };
    for strided in [false, true] {
        let input = if strided {
            let backing = make(dtype, &[99., 0.5, 99., 1.5, 99., 32.5], &[6]).await?;
            backing.view(DynLayout::strided(&[3], &[2])?, 1)?
        } else {
            make(dtype, &inputs, &[3]).await?
        };
        for function in ["gamma", "log_gamma"] {
            let expected = inputs.map(|x| {
                let case = cases.iter().find(|case| case.input == x).unwrap();
                if function == "gamma" {
                    case.gamma
                } else {
                    case.log_gamma
                }
            });
            let output = apply(&input, function, 0).await?;
            assert!(output.layout().dims().eq([3]));
            check(&output, dtype, &expected, function).await?;
        }
        let expected = inputs.map(|x| {
            reference::COEFFICIENTS
                .iter()
                .find(|case| case.input == x && case.order == 16)
                .unwrap()
                .coefficient
        });
        check(&input.log_gamma_coefficient(16).await?, dtype, &expected, "strided C16").await?;
    }
    let empty = make(dtype, &[], &[0]).await?;
    for function in ["gamma", "log_gamma", "coefficient", "polygamma"] {
        let output = apply(&empty, function, 2).await?;
        assert_eq!(output.dtype(), dtype);
        assert_eq!(output.numel(), 0);
        assert!(host(&output).await?.is_empty());
    }
    let root = scalar(dtype, 0.75).await?.with_grad()?;
    let center = root.add(&root).await?;
    let prefix = special::log_gamma_coefficients(&center, 0, 9).await?;
    assert_eq!(prefix.len(), 10);
    for (degree, coefficient) in prefix.iter().enumerate() {
        assert!(coefficient.requires_grad());
        assert_eq!(coefficient.layout().rank(), 0);
        check(
            coefficient,
            dtype,
            &[reference::LOG_GAMMA_TAYLOR[degree]],
            "float prefix",
        )
        .await?;
    }
    let derivative = autograd::grad_graph(&prefix[7], &[&center]).await?.remove(0);
    check(
        &derivative,
        dtype,
        &[8. * reference::LOG_GAMMA_TAYLOR[8]],
        "prefix derivative",
    )
    .await?;
    drop(prefix);
    drop(center);
    check(
        &autograd::grad(&derivative, &[&root]).await?[0],
        dtype,
        &[144. * reference::LOG_GAMMA_TAYLOR[9]],
        "prefix original root",
    )
    .await?;
    Ok(())
}

async fn taylor_and_histories(dtype: DType) -> Result<()> {
    for (function, reference) in [
        ("gamma", reference::GAMMA_TAYLOR),
        ("log_gamma", reference::LOG_GAMMA_TAYLOR),
    ] {
        let root = scalar(dtype, 0.75).await?.with_grad()?;
        let center = root.add(&root).await?;
        let a = scalar(dtype, 1.).await?.with_grad()?;
        let b = scalar(dtype, 0.).await?.with_grad()?;
        let seed = a.sqr().await?;
        let zero = scalar(dtype, 0.).await?;
        let output = apply(&center, function, 0).await?;
        let terminal = autograd::grad(&output, &[&center]).await?.remove(0);
        let first = autograd::grad_graph(&output, &[&center]).await?.remove(0);
        assert!(!terminal.requires_grad());
        assert!(first.requires_grad());
        check(&terminal, dtype, &[reference[1]], "terminal first derivative").await?;
        check(&first, dtype, &[reference[1]], "recorded first derivative").await?;
        check(
            &autograd::grad(&first, &[&root]).await?[0],
            dtype,
            &[4. * reference[2]],
            "second derivative through root",
        )
        .await?;
        // f(2*root+a^2*t+b*t^2), at root=3/4,a=1,b=0.
        // The zero quadratic seed still has a nonzero derivative in coefficient 8.
        let seeds = vec![
            seed.clone(),
            b.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero,
        ];
        let refs = seeds.iter().collect::<Vec<_>>();
        let mut recorded = autograd::taylor_graph(&[&output], &[&center], &[refs.as_slice()], REJECT).await?;
        let detached = autograd::taylor(&[&output], &[&center], &[refs.as_slice()], REJECT).await?;
        assert_eq!(recorded.len(), 9);
        assert_eq!(detached.len(), 9);
        for degree in 0..=8 {
            assert_eq!(recorded[degree].len(), 1);
            assert!(recorded[degree][0].requires_grad());
            assert_eq!(detached[degree].len(), 1);
            assert!(!detached[degree][0].requires_grad());
            check(&recorded[degree][0], dtype, &[reference[degree]], "Taylor coefficient").await?;
            assert_eq!(
                host(&recorded[degree][0]).await?,
                host(&detached[degree][0]).await?,
                "recording mode changed a coefficient"
            );
        }
        let retained = recorded.pop().unwrap().remove(0);
        let saved = host(&retained).await?;
        drop(refs);
        drop(seeds);
        drop(seed);
        drop(recorded);
        drop(output);
        drop(center);
        drop(first);
        let gradients = autograd::grad_graph(&retained, &[&root, &a, &b]).await?;
        assert_eq!(gradients.len(), 3);
        for (gradient, wanted) in gradients
            .iter()
            .zip([18. * reference[9], 16. * reference[8], 7. * reference[7]])
        {
            check(gradient, dtype, &[wanted], "retained root/seed derivative").await?;
        }
        assert_ne!(
            host(&gradients[2]).await?[0],
            0.,
            "tracked zero quadratic seed lost its history"
        );
        check(
            &autograd::grad(&gradients[1], &[&root]).await?[0],
            dtype,
            &[288. * reference[9]],
            "later mixed root/seed derivative",
        )
        .await?;
        assert_eq!(
            host(&retained).await?,
            saved,
            "later derivative changed a retained value"
        );
        assert_eq!(host(&root).await?, [0.75]);
        assert_eq!(host(&a).await?, [1.]);
        assert_eq!(host(&b).await?, [0.]);
    }
    Ok(())
}

async fn coefficient_and_polygamma_rules(dtype: DType) -> Result<()> {
    let x = scalar(dtype, 1.5).await?.with_grad()?;
    let a = scalar(dtype, 0.5).await?.with_grad()?;
    let seed = a.sqr().await?;
    let one = scalar(dtype, 1.).await?;
    let zero = scalar(dtype, 0.).await?;
    let reference = reference::LOG_GAMMA_TAYLOR;
    for (function, order, value, vjp, dx, da, taylor, later) in [
        (
            "coefficient",
            2,
            reference[2],
            0.75 * reference[3],
            3. * reference[4],
            3. * reference[3],
            [reference[2], 3. * reference[3], 6. * reference[4], 10. * reference[5]],
            60. * reference[6],
        ),
        (
            "polygamma",
            2,
            6. * reference[3],
            6. * reference[4],
            30. * reference[5],
            24. * reference[4],
            [
                6. * reference[3],
                24. * reference[4],
                60. * reference[5],
                120. * reference[6],
            ],
            840. * reference[7],
        ),
    ] {
        let output = apply(&x, function, order).await?;
        check(&output, dtype, &[value], function).await?;
        let plain = autograd::vjp(&[(&output, &seed)], &[&x], REJECT).await?;
        let retained = autograd::vjp_graph(&[(&output, &seed)], &[&x], REJECT).await?;
        check(&plain[0], dtype, &[vjp], "terminal VJP").await?;
        check(&retained[0], dtype, &[vjp], "recorded VJP").await?;
        let next = autograd::grad(&retained[0], &[&x, &a]).await?;
        check(&next[0], dtype, &[dx], "VJP root history").await?;
        check(&next[1], dtype, &[da], "VJP seed history").await?;
        let series = autograd::taylor_graph(&[&output], &[&x], &[&[&one, &zero, &zero]], REJECT).await?;
        assert_eq!(series.len(), 4);
        for (row, expected) in series.iter().zip(taylor) {
            check(&row[0], dtype, &[expected], "coefficient-family Taylor").await?;
        }
        check(
            &autograd::grad(&series[3][0], &[&x]).await?[0],
            dtype,
            &[later],
            "coefficient-family retained Taylor",
        )
        .await?;
    }
    Ok(())
}

async fn order_boundaries(dtype: DType) -> Result<()> {
    let x = scalar(dtype, 1.5).await?.with_grad()?;
    for operation in [LogGammaCoefficient(17), LogGammaCoefficient(u32::MAX)] {
        assert!(x.apply(operation).await.is_err());
    }
    for operation in [Polygamma(16), Polygamma(u32::MAX)] {
        assert!(x.apply(operation).await.is_err());
    }
    for output in [x.log_gamma_coefficient(16).await?, x.polygamma(15).await?] {
        assert!(output.requires_grad());
        assert!(autograd::grad(&output, &[&x]).await.is_err());
        assert!(autograd::grad_graph(&output, &[&x]).await.is_err());
    }
    assert!(special::log_gamma_coefficients(&x, 3, 2).await.is_err());
    assert!(special::log_gamma_coefficients(&x, 0, 17).await.is_err());
    let prefix = special::log_gamma_coefficients(&x, 15, 16).await?;
    assert_eq!(prefix.len(), 2);
    assert!(autograd::grad(&prefix[1], &[&x]).await.is_err());
    let direction = scalar(dtype, 1.).await?;
    let seeds = autograd::direction_coefficients(&direction, 17).await?;
    let refs = seeds.iter().collect::<Vec<_>>();
    assert!(
        autograd::taylor_graph(&[&x.gamma().await?], &[&x], &[refs.as_slice()], REJECT)
            .await
            .is_err()
    );
    assert!(
        x.deflated_zeta().await.is_err(),
        "floating Gamma must not silently admit zeta"
    );
    assert_eq!(host(&x).await?, [1.5]);
    Ok(())
}

async fn run(dtype: DType) -> Result<()> {
    layouts_and_prefix(dtype).await?;
    taylor_and_histories(dtype).await?;
    coefficient_and_polygamma_rules(dtype).await?;
    order_boundaries(dtype).await
}
#[clumsy_compute_macros::test]
async fn cpu_f32() -> Result<()> {
    run(DType::F32).await
}
#[clumsy_compute_macros::test]
async fn cpu_f64() -> Result<()> {
    run(DType::F64).await
}
