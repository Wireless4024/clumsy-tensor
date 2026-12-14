#[path = "../examples/common/scientific_fields.rs"]
mod scientific_fields;
#[path = "../examples/common/decimal_taylor_green.rs"]
mod workload;
use clumsy_compute::BigInteger;
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
};
use workload::Decimal;
#[path = "common/decimal_fixture.rs"]
mod decimal_fixture;
use decimal_fixture::value;
async fn decimal(device: &Device) -> Result<()> {
    let fixture: serde_json::Value = serde_json::from_str(include_str!("fixtures/big_decimal_taylor_green_512.json"))?;
    assert_eq!(fixture["precision"], Decimal::max_precision());
    assert_eq!(fixture["relative_scale"], 138);
    assert_eq!(fixture["zero_absolute_scale"], 138);
    assert_eq!(fixture["tail_relative_scale"], 39);
    let ordinary = Decimal::from_parts(BigInteger::ONE, 138);
    let tail = Decimal::from_parts(BigInteger::ONE, 39);
    let outcome = workload::run(device).await?;
    let expected = fixture["expected"].as_object().unwrap();
    assert_eq!(outcome.values.len(), expected.len());
    let mut relative_max = Decimal::ZERO;
    let mut zero_max = Decimal::ZERO;
    let mut tail_max = Decimal::ZERO;
    let mut count = 0;
    for (&name, values) in &outcome.values {
        let references = expected[name].as_array().unwrap();
        assert_eq!(values.len(), references.len(), "{name}");
        for (i, (&actual, reference)) in values.iter().zip(references).enumerate() {
            let wanted = value(reference);
            let absolute = (actual - wanted).abs();
            count += 1;
            if name == "coordinates" || name == "parameters" {
                assert_eq!(actual, wanted, "{name}[{i}]");
            }
            if wanted == Decimal::ZERO {
                zero_max = zero_max.max(absolute);
                assert!(absolute <= ordinary, "{name}[{i}] zero error={absolute:e}");
            } else {
                let relative = absolute / wanted.abs();
                let is_tail = name.ends_with("_tail_delta");
                if is_tail {
                    tail_max = tail_max.max(relative);
                } else {
                    relative_max = relative_max.max(relative);
                }
                assert!(
                    relative <= if is_tail { tail } else { ordinary },
                    "{name}[{i}] relative error={relative:e}; actual={actual:e}, expected={wanted:e}"
                );
            }
        }
    }
    println!(
        "DECIMAL_TAYLOR_GREEN_PASS {}",
        serde_json::json!({
            "device":format!("{device:?}"),"values":count,"maximum_relative_error":format!("{relative_max:e}"),
            "maximum_zero_absolute_error":format!("{zero_max:e}"),"maximum_tail_relative_error":format!("{tail_max:e}"),
            "values_exact":workload::exact_report(&outcome),
        })
    );
    Ok(())
}
async fn f64_values(tensor: &Tensor, device: &Device) -> Result<Vec<f64>> {
    assert_eq!(tensor.dtype(), DType::F64);
    assert!(tensor.device().same_device(&device.as_ref()));
    Ok(tensor
        .detach()
        .contiguous()
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
async fn f64_fields(device: &Device) -> Result<()> {
    let coordinates = [[0.2f64, 0.3, -0.4], [0.6, 0.7, 0.5], [0.4, -0.2, 0.8]];
    let x = Tensor::from_slice_on(&coordinates.concat(), &[3, 3], device).await?;
    let nu = Tensor::from_slice_on(&[0.1f64], &[], device).await?;
    let j = scientific_fields::jets(&x, async |q| scientific_fields::taylor_green(q, &nu).await).await?;
    let mut maximum = 0f64;
    let mut matrices = Vec::new();
    for tensor in [&j.value, &j.dt, &j.dx, &j.dy, &j.dxx, &j.dyy] {
        matrices.push(f64_values(tensor, device).await?);
    }
    for (i, [t, x, y]) in coordinates.into_iter().enumerate() {
        let e = (-0.2 * t).exp();
        let u = -x.cos() * y.sin() * e;
        let v = x.sin() * y.cos() * e;
        let p = -0.25 * ((2. * x).cos() + (2. * y).cos()) * e * e;
        let expected = [
            [u, v, p],
            [-0.2 * u, -0.2 * v, -0.4 * p],
            [
                x.sin() * y.sin() * e,
                x.cos() * y.cos() * e,
                0.5 * (2. * x).sin() * e * e,
            ],
            [
                -x.cos() * y.cos() * e,
                -x.sin() * y.sin() * e,
                0.5 * (2. * y).sin() * e * e,
            ],
            [-u, -v, (2. * x).cos() * e * e],
            [-u, -v, (2. * y).cos() * e * e],
        ];
        for (actual, reference) in matrices.iter().zip(expected) {
            for k in 0..3 {
                let error = (actual[3 * i + k] - reference[k]).abs();
                assert!(error < 2e-11);
                maximum = maximum.max(error);
            }
        }
    }
    let residual = scientific_fields::residual(&j, &nu).await?;
    for value in f64_values(&residual, device).await? {
        assert!(value.abs() < 2e-11);
    }
    let fitted = Tensor::from_slice_on(&[0.17f64], &[], device).await?.with_grad()?;
    let loss = scientific_fields::residual_loss(&scientific_fields::residual(&j, &fitted).await?).await?;
    let gradient = clumsy_tensor::autograd::grad(&loss, &[&fitted]).await?.remove(0);
    let moment = matrices[0]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|v| v[0] * v[0] + v[1] * v[1])
        .sum::<f64>()
        / 3.;
    let expected = 4. * (0.17 - 0.1) * moment;
    assert!(expected > 1e-3);
    assert!((f64_values(&gradient, device).await?[0] - expected).abs() < 2e-11);
    println!("F64_TAYLOR_GREEN_PASS device={device:?} maximum_absolute_error={maximum:e}");
    Ok(())
}
async fn checked_f64_fields(device: Device) -> Result<()> {
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        use sha2::{
            Digest,
            Sha256,
        };
        let hash = |bytes: &[u8]| {
            Sha256::digest(bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        };
        for (family, module) in [
            ("unary", &clumsy_kernels::UNARY),
            ("binary", &clumsy_kernels::BINARY),
            ("data", &clumsy_kernels::DATA),
            ("reduce", &clumsy_kernels::REDUCE),
            ("indexing", &clumsy_kernels::INDEXING),
        ] {
            match &device {
                #[cfg(feature = "cuda")]
                Device::Cuda(owner) => owner.inspect_image(module, |source, bytes| {
                    println!(
                        "TAYLOR_GREEN_IMAGE family={family} source={source:?} sha256={}",
                        hash(bytes)
                    )
                })?,
                #[cfg(feature = "hip")]
                Device::Hip(owner) => owner.inspect_image(module, |bytes| {
                    println!("TAYLOR_GREEN_IMAGE family={family} source=Hip sha256={}", hash(bytes))
                })?,
                _ => {}
            }
        }
    }
    f64_fields(&device).await
}
#[clumsy_compute_macros::test]
async fn cpu() -> Result<()> {
    checked_f64_fields(Device::Cpu).await?;
    decimal(&Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and matching scientific kernel images"]
async fn cuda() -> Result<()> {
    let device = if let Some(path) = std::env::var_os("CLUMSY_KERNEL_IMAGES") {
        Device::cuda_with_images(0, clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?)?
    } else {
        Device::cuda(0)?
    };
    checked_f64_fields(device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and matching scientific kernel images"]
async fn hip() -> Result<()> {
    let device = if let Some(path) = std::env::var_os("CLUMSY_KERNEL_IMAGES") {
        Device::hip_with_images(0, clumsy_kernels::Image::from_directory(std::path::Path::new(&path))?)?
    } else {
        Device::hip(0)?
    };
    checked_f64_fields(device).await
}
