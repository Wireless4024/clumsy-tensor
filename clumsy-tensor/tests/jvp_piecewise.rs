use clumsy_compute::ops::{
    Abs,
    Ceil,
    Floor,
    Relu,
    Round,
    RoundMode,
    Sign,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::autograd::{
    ConstantOutputs,
    grad_graph,
    hvp,
    jvp,
    jvp_graph,
    vjp,
    vjp_graph,
};
use clumsy_tensor::operation::creation;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
};
const REJECT: ConstantOutputs = ConstantOutputs::Reject;
const ALLOW: ConstantOutputs = ConstantOutputs::Allow;
#[derive(Clone, Copy, Debug)]
enum Rule {
    Abs,
    Relu,
    Sign,
    Ceil,
    Floor,
    Round(RoundMode),
}
const RULES: [Rule; 10] = [
    Rule::Abs,
    Rule::Relu,
    Rule::Sign,
    Rule::Ceil,
    Rule::Floor,
    Rule::Round(RoundMode::NearestEven),
    Rule::Round(RoundMode::NearestAway),
    Rule::Round(RoundMode::TowardZero),
    Rule::Round(RoundMode::Up),
    Rule::Round(RoundMode::Down),
];
impl Rule {
    async fn apply(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Abs => x.apply(Abs).await,
            Self::Relu => x.apply(Relu).await,
            Self::Sign => x.apply(Sign).await,
            Self::Ceil => x.apply(Ceil).await,
            Self::Floor => x.apply(Floor).await,
            Self::Round(mode) => x.apply(Round(mode)).await,
        }
    }
    // Independent decision table: no scalar backward or recipe calls.
    fn factor(self, x: f64) -> f64 {
        match self {
            Self::Abs => {
                if x > 0. {
                    1.
                } else if x < 0. {
                    -1.
                } else {
                    0.
                }
            }
            Self::Relu => {
                if x <= 0. {
                    0.
                } else {
                    1.
                }
            }
            _ => 0.,
        }
    }
    fn derivative(self, x: f64, g: f64) -> f64 {
        match self {
            Self::Abs => g * self.factor(x),
            Self::Relu => {
                if x <= 0. {
                    0.
                } else {
                    g
                }
            }
            _ => 0.,
        }
    }
    fn seed_dependent(self) -> bool {
        matches!(self, Self::Abs | Self::Relu)
    }
}
async fn make(dtype: DType, device: &Device, data: &[f64], shape: &[usize]) -> Result<Tensor> {
    match dtype {
        DType::F32 => Tensor::from_slice_on(&data.iter().map(|&x| x as f32).collect::<Vec<_>>(), shape, device).await,
        DType::F64 => Tensor::from_slice_on(data, shape, device).await,
        _ => unreachable!(),
    }
}
async fn values(x: &Tensor) -> Result<Vec<f64>> {
    Ok(x.detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F64)
        .await?
        .contiguous()
        .await?
        .as_slice::<f64>()?
        .to_vec())
}
async fn strided(dtype: DType, device: &Device, data: &[f64], stride: usize) -> Result<Tensor> {
    let mut backing = vec![99.; data.len() * stride + 1];
    for (i, &x) in data.iter().enumerate() {
        backing[1 + i * stride] = x;
    }
    make(dtype, device, &backing, &[backing.len()])
        .await?
        .view(DynLayout::strided(&[data.len()], &[stride])?, 1)
}
fn same(actual: &[f64], expected: &[f64], label: &str) {
    compare(actual, expected, label, false);
}
fn same_arithmetic(actual: &[f64], expected: &[f64], label: &str, _device: &Device) {
    // Storage and structural zeros still use same; nonzero bits and NaN class
    // remain exact in both paths.
    compare(actual, expected, label, false);
}
fn compare(actual: &[f64], expected: &[f64], label: &str, native_arithmetic: bool) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if native_arithmetic && a == 0. && b == 0. {
            continue;
        }
        if b.is_nan() {
            assert!(a.is_nan(), "{label} at {i}: {a} must be NaN");
        } else {
            assert_eq!(a.to_bits(), b.to_bits(), "{label} at {i}: {a} != {b}");
        }
    }
}
fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= tolerance * b.abs().max(1.), "index {i}: {a} != {b}");
    }
}
async fn admission(dtype: DType, device: &Device) -> Result<()> {
    let mut missing = Vec::new();
    let x = make(dtype, device, &[-2., 0., 2.], &[3]).await?.with_grad()?;
    let direction = creation::ones_like(&x).await?;
    for rule in RULES {
        let y = rule.apply(&x).await?;
        for (mode, result) in [
            ("graph-vjp", vjp_graph(&[(&y, &direction)], &[&x], REJECT).await),
            ("jvp", jvp(&[&y], &[&x], &[&direction], REJECT).await),
            ("graph-jvp", jvp_graph(&[&y], &[&x], &[&direction], REJECT).await),
        ] {
            if let Err(error) = result {
                missing.push(format!("{dtype:?} {rule:?} {mode}: {error}"));
            }
        }
    }
    assert!(missing.is_empty(), "missing family modes:\n{}", missing.join("\n"));
    Ok(())
}
async fn edge_table(dtype: DType, device: &Device) -> Result<()> {
    let points = [
        f64::NEG_INFINITY,
        -2.5,
        -1.,
        -0.,
        0.,
        0.5,
        1.,
        2.5,
        f64::INFINITY,
        f64::NAN,
    ];
    let seeds = [f64::NEG_INFINITY, -3., -0., 0., 2., f64::INFINITY, f64::NAN];
    let data = seeds.iter().flat_map(|_| points).collect::<Vec<_>>();
    let weights = seeds.iter().flat_map(|&g| [g; 10]).collect::<Vec<_>>();
    let x = strided(dtype, device, &data, 3).await?.with_grad()?;
    let seed = strided(dtype, device, &weights, 2).await?.with_grad()?;
    for rule in RULES {
        let y = rule.apply(&x).await?;
        let expected = data
            .iter()
            .zip(&weights)
            .map(|(&x, &g)| rule.derivative(x, g))
            .collect::<Vec<_>>();
        let terminal = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        same_arithmetic(
            &values(terminal.get(&x)?.unwrap()).await?,
            &expected,
            &format!("{rule:?}/terminal"),
            device,
        );
        let reverse = clumsy_tensor::no_grad(async { vjp_graph(&[(&y, &seed)], &[&x], REJECT).await })
            .await?
            .remove(0);
        let direct = jvp(&[&y], &[&x], &[&seed], REJECT).await?.remove(0);
        let graph = clumsy_tensor::no_grad(async { jvp_graph(&[&y], &[&x], &[&seed], REJECT).await })
            .await?
            .remove(0);
        assert!(!direct.requires_grad());
        assert_eq!(reverse.requires_grad(), rule.seed_dependent());
        assert_eq!(graph.requires_grad(), rule.seed_dependent());
        for (mode, result) in [("graph-vjp", reverse), ("jvp", direct), ("graph-jvp", graph)] {
            assert!(result.device().same_device(&device.as_ref()));
            same_arithmetic(&values(&result).await?, &expected, &format!("{rule:?}/{mode}"), device);
        }
    }
    same(&values(&x).await?, &data, "unchanged input");
    same(&values(&seed).await?, &weights, "unchanged seed");
    Ok(())
}
async fn history(dtype: DType, device: &Device) -> Result<()> {
    let data = [-2., -0., 0., 2., f64::NAN];
    let x = make(dtype, device, &data, &[5]).await?.with_grad()?;
    let seed = make(dtype, device, &[-3., f64::INFINITY, f64::INFINITY, 5., 1.], &[5])
        .await?
        .with_grad()?;
    let one = creation::ones_like(&x).await?;
    let other = x.detach().with_grad()?;
    for rule in RULES {
        let y = rule.apply(&x).await?;
        let factor = data.iter().map(|&x| rule.factor(x)).collect::<Vec<_>>();
        let continuation = if rule.seed_dependent() { REJECT } else { ALLOW };
        for value in [
            vjp_graph(&[(&y, &seed)], &[&x], REJECT).await?.remove(0),
            jvp_graph(&[&y], &[&x], &[&seed], REJECT).await?.remove(0),
        ] {
            assert_eq!(value.requires_grad(), rule.seed_dependent());
            let next = vjp(&[(&value, &one)], &[&x, &seed], continuation).await?;
            same(&values(&next[0]).await?, &[0.; 5], "frozen primal factor");
            same_arithmetic(&values(&next[1]).await?, &factor, "actual seed history", device);
            same(
                &values(&jvp_graph(&[&value], &[&x], &[&one], continuation).await?[0]).await?,
                &[0.; 5],
                "no false primal tangent",
            );
            same_arithmetic(
                &values(&jvp_graph(&[&value], &[&seed], &[&one], continuation).await?[0]).await?,
                &factor,
                "continued seed tangent",
                device,
            );
        }
        same(
            &values(&jvp_graph(&[&y], &[&other], &[&seed], REJECT).await?[0]).await?,
            &[0.; 5],
            "structural absence",
        );
        let fixed = jvp_graph(&[&y], &[&x], &[&one], REJECT).await?.remove(0);
        assert!(!fixed.requires_grad());
        same(
            &values(&vjp_graph(&[(&fixed, &one)], &[&x], ALLOW).await?[0]).await?,
            &[0.; 5],
            "constant continuation",
        );
        assert!(jvp(&[&fixed], &[&x], &[&one], REJECT).await.is_err());
    }
    let x = make(dtype, device, &[-2., 2.], &[2]).await?.with_grad()?;
    let square = x.sqr().await?;
    let one = creation::ones_like(&x).await?;
    let zero = square.sub(&make(dtype, device, &[4.], &[]).await?).await?;
    for rule in RULES {
        for seed in [&square, &zero] {
            let y = rule.apply(&x).await?;
            let factors = [rule.factor(-2.), rule.factor(2.)];
            for value in [
                vjp_graph(&[(&y, seed)], &[&x], REJECT).await?.remove(0),
                jvp_graph(&[&y], &[&x], &[seed], REJECT).await?.remove(0),
            ] {
                assert_eq!(
                    value.requires_grad(),
                    rule.seed_dependent(),
                    "only seed-dependent derivatives retain history"
                );
                close(
                    &values(&value).await?,
                    &[factors[0] * values(seed).await?[0], factors[1] * values(seed).await?[1]],
                    0.,
                );
                close(
                    &values(&vjp(&[(&value, &one)], &[&x], ALLOW).await?[0]).await?,
                    &[-4. * factors[0], 4. * factors[1]],
                    0.,
                );
            }
        }
    }
    Ok(())
}
async fn model(x: &Tensor) -> Result<Tensor> {
    let coefficient = x
        .sign()
        .await?
        .add(&x.ceil().await?)
        .await?
        .add(&x.floor().await?)
        .await?
        .add(&x.apply(Round(RoundMode::NearestEven)).await?)
        .await?;
    x.abs()
        .await?
        .cube()
        .await?
        .add(&x.relu().await?.cube().await?)
        .await?
        .add(&x.cube().await?.mul(&coefficient).await?)
        .await
}
async fn composition(dtype: DType, device: &Device, checkpoint_modes: &[bool]) -> Result<()> {
    let x = make(dtype, device, &[-1.25, 1.25], &[2]).await?.with_grad()?;
    let one = creation::ones_like(&x).await?;
    let expected = [[-28.125, 32.8125], [45., 52.5], [-36., 42.], [0., 0.], [0., 0.]];
    for &checkpoint in checkpoint_modes {
        let y = if checkpoint {
            use clumsy_tensor::{
                GradientSpec,
                OutputSpec,
                ValueSpec,
            };
            let spec = match dtype {
                DType::F32 => OutputSpec {
                    value: ValueSpec::dense::<f32>(&[2], device.clone())?,
                    cotangent: Some(GradientSpec::dense::<f32>(&[2], device.clone())?),
                },
                DType::F64 => OutputSpec {
                    value: ValueSpec::dense::<f64>(&[2], device.clone())?,
                    cotangent: Some(GradientSpec::dense::<f64>(&[2], device.clone())?),
                },
                _ => unreachable!(),
            };
            let [y] = clumsy_tensor::operation::checkpoint::region(std::array::from_ref(&x), [spec], async |[x]| {
                Ok([model(x).await?])
            })
            .await?;
            y
        } else {
            model(&x).await?
        };
        close(&values(&y).await?, &[11.71875, 13.671875], 0.);
        let loss = y.sum(.., false).await?;
        let gradient = grad_graph(&loss, &[&x]).await?.remove(0);
        close(&values(&gradient).await?, &expected[0], 0.);
        close(&values(&hvp(&loss, &[&x], &[&one]).await?[0]).await?, &expected[1], 0.);
        close(
            &values(&jvp_graph(&[&gradient], &[&x], &[&one], ALLOW).await?[0]).await?,
            &expected[1],
            0.,
        );
        let mut forward = y.clone();
        let mut reverse = y;
        for want in expected {
            forward = jvp_graph(&[&forward], &[&x], &[&one], ALLOW).await?.remove(0);
            reverse = vjp_graph(&[(&reverse, &one)], &[&x], ALLOW).await?.remove(0);
            close(&values(&forward).await?, &want, 0.);
            close(&values(&reverse).await?, &want, 0.);
        }
    }
    let epsilon = if dtype == DType::F64 { 1e-5 } else { 1e-3 };
    let offset = make(dtype, device, &[epsilon], &[]).await?;
    let plus = clumsy_tensor::no_grad(async { model(&x.add(&offset).await?).await }).await?;
    let minus = clumsy_tensor::no_grad(async { model(&x.sub(&offset).await?).await }).await?;
    let difference = values(&plus)
        .await?
        .iter()
        .zip(values(&minus).await?)
        .map(|(a, b)| (a - b) / (2. * epsilon))
        .collect::<Vec<_>>();
    close(&difference, &expected[0], if dtype == DType::F64 { 1e-9 } else { 2e-4 });
    Ok(())
}
async fn empty_and_rounding(dtype: DType, device: &Device) -> Result<()> {
    let empty = make(dtype, device, &[], &[0, 3]).await?.with_grad()?;
    let seed = empty.detach().with_grad()?;
    for rule in RULES {
        let y = rule.apply(&empty).await?;
        for value in [
            jvp(&[&y], &[&empty], &[&seed], REJECT).await?.remove(0),
            jvp_graph(&[&y], &[&empty], &[&seed], REJECT).await?.remove(0),
            vjp_graph(&[(&y, &seed)], &[&empty], REJECT).await?.remove(0),
        ] {
            assert_eq!(value.numel(), 0);
            assert_eq!(value.layout().dims().collect::<Vec<_>>(), [0, 3]);
        }
    }
    let x = make(dtype, device, &[-2.5, -1.5, -0., 0., 1.5, 2.5], &[6])
        .await?
        .with_grad()?;
    for (mode, expected) in [
        (RoundMode::NearestEven, [-2., -2., -0., 0., 2., 2.]),
        (RoundMode::NearestAway, [-3., -2., -0., 0., 2., 3.]),
        (RoundMode::TowardZero, [-2., -1., -0., 0., 1., 2.]),
        (RoundMode::Up, [-2., -1., -0., 0., 2., 3.]),
        (RoundMode::Down, [-3., -2., -0., 0., 1., 2.]),
    ] {
        same(
            &values(&x.apply(Round(mode)).await?).await?,
            &expected,
            "round forward mode",
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_piecewise_admission() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        admission(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_piecewise_edges_and_signed_zero() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        edge_table(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_piecewise_actual_history_and_absence() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        history(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_piecewise_closure_and_checkpoint() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        composition(dtype, &Device::Cpu, &[false, true]).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_piecewise_empty_and_rounding() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        empty_and_rounding(dtype, &Device::Cpu).await?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_piecewise_promoted_narrow_stays_first_order() -> Result<()> {
    macro_rules! check {
        ($ty:ty) => {{
            let data = [-2.5f32, -0., 0., 2.5, f32::NAN].map(<$ty>::from_f32);
            let x = Tensor::from_slice(&data, &[5])?.with_grad()?;
            let weights = [-3f32, -3., f32::INFINITY, 2., 0.];
            let seed = Tensor::from_slice(&weights, &[5])?;
            for rule in RULES {
                let y = rule.apply(&x).await?;
                let store = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                let g = store.get(&x)?.unwrap();
                assert_eq!(g.dtype(), DType::F32);
                let expected = data
                    .iter()
                    .zip(weights)
                    .map(|(x, g)| rule.derivative(f64::from(x.to_f32()), f64::from(g)))
                    .collect::<Vec<_>>();
                same(&values(g).await?, &expected, "promoted narrow terminal");
                assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
                assert!(jvp(&[&y], &[&x], &[&seed], REJECT).await.is_err());
            }
        }};
    }
    check!(clumsy_tensor::F16);
    check!(clumsy_tensor::BF16);
    check!(clumsy_tensor::F8E4M3FN);
    check!(clumsy_tensor::F8E5M2);
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn native_piecewise(selector: clumsy_tensor::DeviceSelector) -> Result<()> {
    let directory = std::env::var("CLUMSY_TEST_KERNEL_IMAGES")?;
    let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))?;
    for name in ["unary", "binary", "ternary", "data", "reduce"] {
        assert!(
            images.iter().any(|image| image.module().as_ref() == name),
            "missing current {name} image"
        );
    }
    let device = selector.open_with_images(images)?;
    for dtype in [DType::F32, DType::F64] {
        admission(dtype, &device).await?;
        edge_table(dtype, &device).await?;
        history(dtype, &device).await?;
        // Checkpoint graph replay is admitted only on CPU.
        composition(dtype, &device, &[false]).await?;
        empty_and_rounding(dtype, &device).await?;
    }
    device.synchronize().await?;
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires current UNARY/BINARY/TERNARY/DATA/REDUCE images in CLUMSY_TEST_KERNEL_IMAGES and CUDA"]
async fn cuda_piecewise() -> Result<()> {
    native_piecewise(clumsy_tensor::DeviceSelector::Cuda(0)).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires current UNARY/BINARY/TERNARY/DATA/REDUCE images in CLUMSY_TEST_KERNEL_IMAGES and HIP"]
async fn hip_piecewise() -> Result<()> {
    native_piecewise(clumsy_tensor::DeviceSelector::Hip(0)).await
}
