//! Degree-major transport of independently certified decimal coefficient ranges.
use clumsy_compute::BigDecimal;
use clumsy_tensor::operation::special;
use clumsy_tensor::{
    Device,
    DynLayout,
    Result,
    Tensor,
};
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
macro_rules! width {
    ($module:ident,$n:literal,$fixture:literal) => {
        mod $module {
            use super::*;
            type Decimal = BigDecimal<$n>;
            pub async fn run(device: &Device) -> Result<()> {
                let fixture: serde_json::Value = serde_json::from_str(include_str!($fixture))?;
                let mut comparisons = 0;
                for index in [0, 2, 3, 4, 5, 8] {
                    let case = &fixture["cases"][index];
                    let input = value::<$n>(&case["input"]);
                    assert_eq!(case["precision"], Decimal::max_precision());
                    assert_eq!(case["rounding"], "HalfEven");
                    let strided = index == 8;
                    let source = if strided {
                        Tensor::from_slice_on(
                            &[Decimal::ONE, input, Decimal::ONE, input, Decimal::ONE],
                            &[5],
                            device,
                        )
                        .await?
                        .view(DynLayout::strided(&[2], &[2])?, 1)?
                    } else {
                        Tensor::from_slice_on(&[input; 2], &[2], device).await?
                    };
                    let first = case["first"].as_u64().unwrap() as u32;
                    let end = case["end"].as_u64().unwrap() as u32;
                    let started = std::time::Instant::now();
                    let coefficients = match case["function"].as_str().unwrap() {
                        "log_gamma" => special::log_gamma_coefficients(&source, first, end).await?,
                        "zeta" => special::zeta_coefficients(&source, first, end, false).await?,
                        "deflated_zeta" => special::zeta_coefficients(&source, first, end, true).await?,
                        _ => unreachable!(),
                    };
                    assert_eq!(coefficients.len(), (end - first + 1) as usize);
                    for (degree, coefficient) in coefficients.iter().enumerate() {
                        assert_eq!(coefficient.layout().dims().collect::<Vec<_>>(), [2]);
                        assert_eq!(coefficient.dtype(), source.dtype());
                        assert!(!coefficient.requires_grad());
                        assert!(coefficient.device().same_device(&device.as_ref()));
                        let host = coefficient.contiguous().await?.to_device(&Device::Cpu).await?;
                        assert_eq!(
                            host.as_slice::<Decimal>()?,
                            [value::<$n>(&case["expected"][degree]); 2],
                            "case={index} degree={degree}"
                        );
                        comparisons += 2;
                    }
                    assert_eq!(
                        source
                            .contiguous()
                            .await?
                            .to_device(&Device::Cpu)
                            .await?
                            .as_slice::<Decimal>()?,
                        [input; 2]
                    );
                    println!(
                        "PREFIX_TENSOR_CASE width={} case={index} strided={strided} seconds={:.6}",
                        32 * ($n + 1),
                        started.elapsed().as_secs_f64()
                    );
                }
                let below = &fixture["cases"][2];
                let above = &fixture["cases"][3];
                let mixed = Tensor::from_slice_on(
                    &[
                        Decimal::ONE,
                        value::<$n>(&below["input"]),
                        Decimal::ONE,
                        value::<$n>(&above["input"]),
                    ],
                    &[4],
                    device,
                )
                .await?
                .view(DynLayout::strided(&[2], &[2])?, 1)?;
                for (degree, coefficient) in special::zeta_coefficients(&mixed, 2, 4, false)
                    .await?
                    .iter()
                    .enumerate()
                {
                    let host = coefficient.contiguous().await?.to_device(&Device::Cpu).await?;
                    assert_eq!(
                        host.as_slice::<Decimal>()?,
                        [
                            value::<$n>(&below["expected"][degree + 2]),
                            value::<$n>(&above["expected"][degree])
                        ]
                    );
                    comparisons += 2;
                }
                let empty = Tensor::from_slice_on(&[] as &[Decimal], &[0], device).await?;
                for coefficients in [
                    special::log_gamma_coefficients(&empty, 1, 3).await?,
                    special::zeta_coefficients(&empty, 1, 3, true).await?,
                ] {
                    assert_eq!(coefficients.len(), 3);
                    assert!(coefficients.iter().all(|x| x.numel() == 0));
                }
                assert!(special::log_gamma_coefficients(&empty, 2, 1).await.is_err());
                assert!(special::zeta_coefficients(&empty, 0, 129, true).await.is_err());
                println!(
                    "PREFIX_TENSOR_PASS width={} comparisons={comparisons} device={device:?}",
                    32 * ($n + 1)
                );
                Ok(())
            }
        }
    };
}
width!(decimal128, 3, "fixtures/big_decimal_prefix_128.json");
width!(decimal512, 15, "fixtures/big_decimal_prefix_512.json");
#[clumsy_compute_macros::test]
async fn cpu128() -> Result<()> {
    decimal128::run(&Device::Cpu).await
}
// Manual-only expensive CPU reference; --include-ignored must not select it.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn cpu512() -> Result<()> {
    decimal512::run(&Device::Cpu).await
}
#[clumsy_compute_macros::test]
async fn cpu_errors() -> Result<()> {
    macro_rules! check {
        ($n:literal) => {{
            let zero = Tensor::from_slice_on(&[BigDecimal::<$n>::ZERO], &[], &Device::Cpu).await?;
            let one = Tensor::from_slice_on(&[BigDecimal::<$n>::ONE], &[], &Device::Cpu).await?;
            assert!(special::log_gamma_coefficients(&zero, 0, 0).await.is_err());
            assert!(special::zeta_coefficients(&one, 0, 1, false).await.is_err());
            let mixed =
                Tensor::from_slice_on(&[BigDecimal::<$n>::ONE, BigDecimal::<$n>::ZERO], &[2], &Device::Cpu).await?;
            assert!(special::log_gamma_coefficients(&mixed, 0, 1).await.is_err());
            assert_eq!(
                mixed.as_slice::<BigDecimal<$n>>()?,
                [BigDecimal::<$n>::ONE, BigDecimal::<$n>::ZERO]
            );
        }};
    }
    check!(3);
    check!(15);
    Ok(())
}
