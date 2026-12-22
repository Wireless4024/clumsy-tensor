//! The typed cases are both the public execution matrix and the expected shader inventory.
use super::*;
use clumsy_compute::{
    F8E4M3FN,
    F8E5M2,
};
use clumsy_kernels::unary::{
    UnaryKernel,
    backward::BackwardKernel,
};
use clumsy_tensor::GradStore;
use futures_util::{
    FutureExt,
    future::LocalBoxFuture,
};
use std::collections::BTreeMap;

type Apply = dyn Fn(&Tensor) -> LocalBoxFuture<'_, Result<Tensor>>;

struct Case {
    dtype: DType,
    forward: [&'static str; 2],
    grouped: [Option<&'static str>; 2],
    backward: Option<(DType, &'static str)>,
    positive: bool,
    apply: Box<Apply>,
}

fn forward<T: TensorElement, O: UnaryKernel<T> + Copy + 'static>(op: O) -> Case {
    for entry in [O::CONTIGUOUS, O::STRIDED] {
        assert!(
            entry.shader_form().is_some() && entry.admission().is_some(),
            "{}",
            entry.name()
        );
    }
    Case {
        dtype: T::DTYPE,
        forward: [O::CONTIGUOUS.name(), O::STRIDED.name()],
        grouped: [O::GROUPED, O::CONTIGUOUS_GROUPED].map(|entry| entry.map(|kernel| kernel.name())),
        backward: None,
        positive: true,
        apply: Box::new(move |x| x.apply(op).boxed_local()),
    }
}

fn train<T: TensorElement, G: TensorElement, O: BackwardKernel<T, G> + Copy + 'static>(op: O, positive: bool) -> Case {
    let entry = O::BACKWARD;
    assert!(
        entry.shader_form().is_some() && entry.admission().is_some(),
        "{}",
        entry.name()
    );
    Case {
        backward: Some((G::DTYPE, entry.name())),
        positive,
        ..forward::<T, _>(op)
    }
}

fn cases() -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    macro_rules! check {
        ($t:ty, $g:ty, $positive:expr, $($op:expr),+ $(,)?) => {$(cases.push(train::<$t, $g, _>($op, $positive));)+};
    }
    macro_rules! values {
        ($t:ty, $g:ty, $wide:ty, $convert:path) => {{
            let value: fn(f32) -> $t = $convert;
            check!(
                $t,
                $g,
                false,
                Abs,
                Ceil,
                Floor,
                Neg,
                Relu,
                Sign,
                Identity,
                Sqr,
                Cube,
                Round(RoundMode::NearestEven),
                UAdd(value(1.5)),
                USub(value(0.25)),
                UMul(value(3.)),
                UDiv(value(3.)),
                UPowi(3),
                Clamp::new(value(-0.75), value(1.25))?,
                Affine {
                    mul: value(1.5),
                    add: value(-0.25)
                },
                Elu(1.25 as $wide),
                Erf,
                NormCdf,
                Exp,
                Gelu::default(),
                Sigmoid::default(),
                Silu::default(),
                Tanh::default()
            );
            check!(
                $t,
                $g,
                true,
                Sqrt::default(),
                Recip::default(),
                Rsqrt::default(),
                Log,
                UPowf(1.5 as $wide)
            );
        }};
    }
    values!(f32, f32, f32, f32::from);
    values!(f64, f64, f64, f64::from);
    values!(F16, f32, f32, F16::from_f32);
    values!(BF16, BF16, f32, BF16::from_f32);
    values!(BF16, f32, f32, BF16::from_f32);
    macro_rules! wide {
        ($t:ty) => {
            cases.push(train::<$t, $t, _>(Sin, false));
            cases.push(train::<$t, $t, _>(Cos, false));
            cases.push(train::<$t, $t, _>(DerivativeExp::Libm, false));
            cases.push(forward::<$t, _>(DerivativeSign));
        };
    }
    wide!(f32);
    wide!(f64);
    cases.push(train::<f32, f32, _>(Log1p, true));
    cases.push(forward::<f32, _>(Log10));
    macro_rules! fp8 {
        ($t:ty) => {
            cases.push(train::<$t, f32, _>(Sqr, false));
            cases.push(train::<$t, f32, _>(Cube, false));
            cases.push(train::<$t, f32, _>(UPowi(3), false));
            cases.push(train::<$t, f32, _>(UPowf(1.5f32), true));
        };
    }
    fp8!(F8E4M3FN);
    fp8!(F8E5M2);
    macro_rules! integers {
        ($($t:ty),+) => {$(
            cases.extend([forward::<$t, _>(Abs), forward::<$t, _>(Ceil), forward::<$t, _>(Floor),
                forward::<$t, _>(Neg), forward::<$t, _>(Relu), forward::<$t, _>(Sign), forward::<$t, _>(Identity),
                forward::<$t, _>(Sqr), forward::<$t, _>(Cube), forward::<$t, _>(Round(RoundMode::NearestEven))]);
        )+};
    }
    integers!(u8, u16, u32, u64, i8, i16, i32, i64);
    macro_rules! affine {
        ($($t:ty),+) => {$(cases.push(forward::<$t, _>(Affine { mul: 2 as $t, add: 1 as $t }));)+};
    }
    affine!(u8, u16, u32, i64);
    Ok(cases)
}

// This is a coverage check, not a substitute for running the cases on a device.
#[test]
#[ignore = "requires the unfiltered xtask spirv unary build and its CLUMSY_KERNEL_BUNDLE"]
fn inventory() -> Result<()> {
    use serde_json::Value;
    use sha2::{
        Digest,
        Sha256,
    };
    use std::path::Path;

    let mut routes = BTreeMap::new();
    for case in cases()? {
        for name in case.forward {
            routes.insert(name, "Tensor::apply");
        }
        for name in case.grouped.into_iter().flatten() {
            routes.insert(name, "alternative: UnaryArgs::kernel_for (native grouped planner)");
        }
        if let Some((_, name)) = case.backward {
            let route = match name {
                "clumsy_neg_f32_backward" | "clumsy_rsqrt_f32_backward" | "clumsy_udiv_f32_backward" => {
                    "alternative: native unary VJP; WGPU uses the composed rule"
                }
                _ => "GradStore::accumulate",
            };
            routes.insert(name, route);
        }
    }
    let inventory: Value = serde_json::from_slice(&std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/kernels/spirv/unary/out/shader-inventory.json"),
    )?)?;
    assert_eq!(inventory["selection"], "all-generated", "filtered shader inventory");
    let bundle = std::env::var("CLUMSY_KERNEL_BUNDLE")?;
    let receipt: Value = serde_json::from_slice(&std::fs::read(
        Path::new(&bundle).join("unary.portable-u32-f32.receipt.json"),
    )?)?;
    assert_eq!(receipt["module"], "unary");
    let shaders = clumsy_kernels::catalogue::with_variant(&clumsy_kernels::UNARY, clumsy_wgpu_backend::KEY, |_, v| {
        v.and_then(clumsy_kernels::Variant::shaders)
    })
    .expect("embedded unary shaders");
    let sha: String = Sha256::digest(shaders.spirv)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(receipt["spirv_archive_sha256"], sha, "wrong unary archive embedded");
    let generated = inventory["entries"].as_array().unwrap();
    let published = receipt["entries"].as_array().unwrap();
    let mut totals = BTreeMap::new();
    for entry in generated {
        let name = entry["entry"].as_str().unwrap();
        assert_eq!(
            entry["status"], "compiled",
            "failed, excluded or missing packet: {entry}"
        );
        let route = routes
            .remove(name)
            .unwrap_or_else(|| panic!("unclassified or duplicate entry: {name}"));
        *totals.entry(route).or_insert(0) += 1;
    }
    assert!(routes.is_empty(), "missing generated entries: {routes:?}");
    assert_eq!(generated.len(), published.len());
    assert_eq!(published.len(), shaders.entries.len());
    for ((source, row), embedded) in generated.iter().zip(published).zip(shaders.entries) {
        assert_eq!(source["entry"], embedded.name);
        assert_eq!(row["entry"], embedded.name);
        let records = &source["records"];
        assert_eq!(
            records.as_array().unwrap().len(),
            embedded.records.len(),
            "{}",
            embedded.name
        );
        assert_eq!(
            row["records"].as_array().unwrap().len(),
            embedded.records.len(),
            "{}",
            embedded.name
        );
        for (index, record) in row["records"].as_array().unwrap().iter().enumerate() {
            assert_eq!(
                record["requirements"], records[index],
                "{} record {index}",
                embedded.name
            );
        }
    }
    eprintln!("unary spirv_sha256={sha} entries={} {totals:?}", generated.len());
    Ok(())
}

async fn compare(actual: &Tensor, expected: &Tensor, owner: &Device, gradient: bool) -> Result<()> {
    assert!(actual.device().same_device(&owner.as_ref()));
    assert_eq!(actual.dtype(), expected.dtype());
    assert!(actual.layout().dims().eq(expected.layout().dims()));
    let actual = actual.detach().to_device(&Device::Cpu).await?;
    let expected = expected.detach();
    let tolerance = match actual.dtype() {
        DType::F64 => 2e-8,
        DType::F32 if gradient => 3e-6,
        DType::F32 | DType::BF16 | DType::F16 => 1e-3,
        _ => {
            assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?);
            return Ok(());
        }
    };
    if matches!(actual.dtype(), DType::BF16 | DType::F16) {
        let a = narrow_words(&actual).await?;
        let b = narrow_words(&expected).await?;
        if a.iter().zip(b).all(|(&x, y)| narrow_ulps(x, y) <= 1) {
            return Ok(());
        }
    }
    let a = actual.to_dtype(DType::F64).await?;
    let b = expected.to_dtype(DType::F64).await?;
    for (i, (&x, &y)) in a.as_slice::<f64>()?.iter().zip(b.as_slice::<f64>()?.iter()).enumerate() {
        assert!(
            (x - y).abs() <= tolerance * y.abs().max(1.),
            "gradient={gradient} [{i}] {x} vs CPU {y}"
        );
    }
    Ok(())
}

async fn run(case: &Case, owner: &Device) -> Result<()> {
    // An odd origin and tail also exercise the packed byte and half-word lanes.
    let values: Vec<_> = (0..150)
        .map(|i| (i % 25) as f32 * 0.125 + if case.positive { 0.25 } else { -1.5 })
        .collect();
    let host = Tensor::from_slice(&values, &[150])?.to_dtype(case.dtype).await?;
    let device = host.to_device(owner).await?;
    for (entry, stride) in case.forward.into_iter().zip([1, 2]) {
        eprintln!("WGPU_UNARY {entry} {:?}", case.backward);
        let view = |x: &Tensor| -> Result<Tensor> {
            let view = x.view(DynLayout::strided(&[73], &[stride])?, 1)?;
            match case.backward {
                Some((dtype, _)) => view.with_grad_dtype(dtype),
                None => Ok(view),
            }
        };
        let (cpu, gpu) = (view(&host)?, view(&device)?);
        let expected = (case.apply)(&cpu).await?;
        let actual = (case.apply)(&gpu).await?;
        compare(&actual, &expected, owner, false).await?;
        let Some((dtype, _)) = case.backward else { continue };
        let seeds: Vec<_> = (0..150).map(|i| (i % 7) as f32 * 0.25 - 0.75).collect();
        let seeds = Tensor::from_slice(&seeds, &[150])?.to_dtype(dtype).await?;
        let moved = seeds.to_device(owner).await?;
        let (mut reference, mut gradients) = (GradStore::new(), GradStore::new());
        // First overwrite, then add a different contribution to the initialized destination.
        for offset in [1, 2] {
            let seed = |x: &Tensor| x.view(DynLayout::strided(&[73], &[stride])?, offset);
            reference.accumulate(&expected, Some(&seed(&seeds)?)).await?;
            gradients.accumulate(&actual, Some(&seed(&moved)?)).await?;
            let grad = gradients.get(&gpu)?.unwrap();
            assert_eq!(grad.dtype(), dtype);
            compare(grad, reference.get(&cpu)?.unwrap(), owner, true).await?;
        }
    }
    Ok(())
}

fn full_half_affine(case: &Case) -> bool {
    case.forward[0] == <Affine<F16> as UnaryKernel<F16>>::CONTIGUOUS.name()
}

async fn exercise(selected: impl Fn(&Case) -> bool) -> Result<()> {
    let owner = device()?;
    let Device::Dynamic(dynamic) = &owner else {
        unreachable!()
    };
    let features = clumsy_wgpu_backend::device_features(dynamic.erased()).unwrap();
    assert!(features.contains(clumsy_wgpu_backend::SHADER_PASSTHROUGH));
    log_shaders(&owner, &["unary"]);
    let cases = cases()?;
    let mut selected = cases.iter().filter(|case| selected(case)).peekable();
    assert!(selected.peek().is_some(), "empty unary test group");
    for case in selected {
        run(case, &owner).await?;
    }
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and the unary, binary and data families"]
async fn float() -> Result<()> {
    exercise(|case| case.dtype == DType::F32).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and the unary and data families"]
async fn narrow() -> Result<()> {
    exercise(|case| {
        matches!(case.dtype, DType::BF16 | DType::F16 | DType::F8E4M3FN | DType::F8E5M2) && !full_half_affine(case)
    })
    .await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V, Float64 and independent F16/F64 denormal modes"]
async fn mixed_precision_affine() -> Result<()> {
    exercise(full_half_affine).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V, native Float64 and its float controls"]
async fn double() -> Result<()> {
    exercise(|case| case.dtype == DType::F64).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires Vulkan SPIR-V and the unary family"]
async fn integer() -> Result<()> {
    exercise(|case| {
        matches!(
            case.dtype,
            DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::I8 | DType::I16 | DType::I32 | DType::I64
        )
    })
    .await
}
