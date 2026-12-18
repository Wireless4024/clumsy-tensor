use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::linalg::solve_lower_unit;
use clumsy_tensor::{
    Device,
    Result,
    Tensor,
};

async fn check(device: Device) -> Result<()> {
    let values = [-0.999f32, -0.5, -1e-20, -0., 0., 1e-20, 0.25, 1., 100.];
    let input = Tensor::from_slice_on(&values, &[3, 3], &device).await?;
    for input in [input.clone(), input.permute(&[1, 0])?] {
        let actual = input.log1p().await?.to_device(&Device::Cpu).await?;
        let source = input.contiguous().await?.to_device(&Device::Cpu).await?;
        for (&x, &y) in source.as_slice::<f32>()?.iter().zip(actual.as_slice::<f32>()?.iter()) {
            let expected = x.ln_1p();
            assert!((y - expected).abs() <= 1e-6 * expected.abs().max(1e-30));
            if x == 0. {
                assert_eq!(y.to_bits(), x.to_bits());
            }
        }
        {
            let tracked = input.with_grad()?;
            let seed = Tensor::from_slice_on(&[0.75f32; 9], &[3, 3], &device).await?;
            let gradients = backward(&tracked.log1p().await?, Some(&seed), BackwardMode::Detached).await?;
            let gradient = gradients.get(&tracked)?.unwrap().to_device(&Device::Cpu).await?;
            for (&x, &g) in source.as_slice::<f32>()?.iter().zip(gradient.as_slice::<f32>()?.iter()) {
                let expected = 0.75 / (1. + x as f64);
                assert!((g as f64 - expected).abs() <= 3e-6 * expected.abs().max(1.));
            }
        }
    }
    for (rows, cols) in [(8, 64), (64, 64), (3, 1031)] {
        let values = (0..rows * cols).map(|i| (i % 17) as f32 - 8.).collect::<Vec<_>>();
        let input = Tensor::from_slice_on(&values, &[rows, cols], &device).await?;
        let output = input.cumsum(-1).await?.to_device(&Device::Cpu).await?;
        let output = output.as_slice::<f32>()?;
        for row in 0..rows {
            let mut sum = 0.;
            for col in 0..cols {
                sum += values[row * cols + col];
                assert_eq!(output[row * cols + col], sum);
            }
        }
    }
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], &device)
        .await?
        .permute(&[1, 0])?;
    assert_eq!(
        input
            .cumsum(-1)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [1., 5., 2., 7., 3., 9.]
    );
    for rows in [4, 17] {
        let mut a = vec![f32::NAN; 2 * rows * rows];
        let mut b = vec![0f32; 2 * rows * 3];
        let x = (0..2 * rows * 3).map(|i| (i as f32 - 7.) / 2.).collect::<Vec<_>>();
        for batch in 0..2 {
            for row in 0..rows {
                for inner in 0..row {
                    a[batch * rows * rows + row * rows + inner] =
                        (row - inner) as f32 * (if batch == 0 { 0.25 } else { -0.5 });
                }
                for col in 0..3 {
                    let index = batch * rows * 3 + row * 3 + col;
                    b[index] = x[index];
                    for inner in 0..row {
                        b[index] += a[batch * rows * rows + row * rows + inner] * x[batch * rows * 3 + inner * 3 + col];
                    }
                }
            }
        }
        let a = Tensor::from_slice_on(&a, &[2, rows, rows], &device).await?;
        let b = Tensor::from_slice_on(&b, &[2, rows, 3], &device).await?;
        let output = solve_lower_unit(&a, &b).await?.to_device(&Device::Cpu).await?;
        assert_eq!(&*output.as_slice::<f32>()?, x.as_slice());
        assert!(solve_lower_unit(&a, &b.narrow(1, 0, rows - 1)?).await.is_err());
    }
    let empty = Tensor::from_slice_on(&[] as &[f32], &[2, 0], &device).await?;
    assert_eq!(empty.cumsum(-1).await?.numel(), 0);
    check_backward(&device).await?;
    Ok(())
}
async fn check_backward(device: &Device) -> Result<()> {
    let input = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], device)
        .await?
        .with_grad()?;
    let seed = Tensor::from_slice_on(&[1f32, 2., 3., 10., 20., 30.], &[2, 3], device).await?;
    for (value, seed, dim) in [
        (input.clone(), seed.clone(), 1),
        (input.permute(&[1, 0])?, seed.permute(&[1, 0])?, 0),
    ] {
        let gradients = backward(&value.cumsum(dim).await?, Some(&seed), BackwardMode::Detached).await?;
        let actual = gradients.get(&input)?.unwrap().to_device(&Device::Cpu).await?;
        assert_eq!(&*actual.as_slice::<f32>()?, &[6., 5., 3., 60., 50., 30.]);
    }
    let empty = Tensor::from_slice_on(&[] as &[f32], &[2, 0], device)
        .await?
        .with_grad()?;
    let gradients = backward(&empty.cumsum(-1).await?, Some(&empty.detach()), BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&empty)?.unwrap().numel(), 0);

    const N: usize = 4;
    const K: usize = 3;
    let mut matrix = vec![f64::NAN; 2 * N * N];
    for batch in 0..2 {
        for row in 0..N {
            for col in 0..row {
                matrix[batch * N * N + row * N + col] = (row + col + batch + 1) as f64 / 16.;
            }
        }
    }
    let rhs = (0..2 * N * K).map(|i| (i as f64 - 9.) / 8.).collect::<Vec<_>>();
    let seed = (0..2 * N * K).map(|i| (i as f64 % 7. - 3.) / 4.).collect::<Vec<_>>();
    // Independent F64 substitution and central differences of a seeded objective.
    let objective = |a: &[f64], b: &[f64]| {
        let mut x = b.to_vec();
        for batch in 0..2 {
            for row in 0..N {
                for col in 0..K {
                    for inner in 0..row {
                        x[batch * N * K + row * K + col] -=
                            a[batch * N * N + row * N + inner] * x[batch * N * K + inner * K + col];
                    }
                }
            }
        }
        x.iter().zip(&seed).map(|(x, seed)| x * seed).sum::<f64>()
    };
    let floats = |values: &[f64]| values.iter().map(|&v| v as f32).collect::<Vec<_>>();
    let seed_tensor = Tensor::from_slice_on(&floats(&seed), &[2, N, K], device).await?;
    for tracked in [[true, true], [true, false], [false, true]] {
        let a = Tensor::from_slice_on(&floats(&matrix), &[2, N, N], device).await?;
        let b = Tensor::from_slice_on(&floats(&rhs), &[2, N, K], device)
            .await?
            .permute(&[0, 2, 1])?
            .contiguous()
            .await?
            .permute(&[0, 2, 1])?;
        let a = if tracked[0] { a.with_grad()? } else { a };
        let b = if tracked[1] { b.with_grad()? } else { b };
        let gradients = backward(
            &solve_lower_unit(&a, &b).await?,
            Some(&seed_tensor),
            BackwardMode::Detached,
        )
        .await?;
        for (port, input) in [&a, &b].into_iter().enumerate().filter(|(i, _)| tracked[*i]) {
            let actual = gradients.get(input)?.unwrap().to_device(&Device::Cpu).await?;
            for (index, &actual) in actual.as_slice::<f32>()?.iter().enumerate() {
                if port == 0 && index % (N * N) / N <= index % N {
                    assert_eq!(actual, 0., "ignored matrix entry {index}");
                    continue;
                }
                let mut a = matrix.clone();
                let mut b = rhs.clone();
                let values = if port == 0 { &mut a } else { &mut b };
                values[index] += 1e-5;
                let plus = objective(&a, &b);
                let values = if port == 0 { &mut a } else { &mut b };
                values[index] -= 2e-5;
                let expected = (plus - objective(&a, &b)) / 2e-5;
                assert!(
                    (f64::from(actual) - expected).abs() <= 1e-5 * expected.abs().max(1.),
                    "port {port} index {index}: {actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_scan_and_unit_lower_solve() -> Result<()> {
    check(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and current reduce/nn images"]
async fn cuda_scan_and_unit_lower_solve() -> Result<()> {
    let device = Device::from_env()?;
    anyhow::ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check(device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and current reduce/nn images"]
async fn hip_scan_and_unit_lower_solve() -> Result<()> {
    let device = Device::from_env()?;
    anyhow::ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check(device).await
}
