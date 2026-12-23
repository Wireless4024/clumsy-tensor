//! Native execution through Tensor's registered provider and the store-built
//! family entries (`cargo xtask spirv`).
#![cfg(feature = "wgpu")]

#[path = "wgpu_backend/conv.rs"]
mod conv;
#[path = "wgpu_backend/coverage.rs"]
mod coverage;
#[path = "wgpu_backend/data.rs"]
mod data;
#[path = "wgpu_backend/indexing.rs"]
mod indexing;
#[path = "wgpu_backend/nn.rs"]
mod nn;
#[path = "wgpu_backend/optim.rs"]
mod optim;
#[path = "wgpu_backend/pointwise.rs"]
mod pointwise;
#[path = "wgpu_backend/reduce.rs"]
mod reduce;
#[path = "wgpu_backend/timing.rs"]
mod timing;
#[path = "wgpu_backend/unary.rs"]
mod unary;

use clumsy_compute::{
    BF16,
    F4E2M1FN,
    F8E8M0FNU,
    F16,
    TypedKernel,
    U24,
    element::packet::{
        Axes,
        Dividers,
    },
    ops::{
        Abs,
        Affine,
        Ceil,
        Clamp,
        Cos,
        Cube,
        Elu,
        Erf,
        Exp,
        Floor,
        Gelu,
        Identity,
        Log,
        Log1p,
        Log10,
        Neg,
        NormCdf,
        Recip,
        Relu,
        Round,
        RoundMode,
        Rsqrt,
        Sigmoid,
        Sign,
        Silu,
        Sin,
        Sqr,
        Sqrt,
        Tanh,
        UAdd,
        UDiv,
        UMul,
        UPowf,
        UPowi,
        USub,
        backward::recipe::{
            DerivativeExp,
            DerivativeSign,
        },
    },
    raw_tensor::MapWork,
};
use clumsy_kernels::{
    backend::UnsupportedOperation,
    binary::arguments::BinaryArgs,
};
use clumsy_kernels_data::{
    arguments::CopyArgs,
    exports::{
        clumsy_copy_u8,
        clumsy_copy_u8_inline,
        clumsy_copy_u32,
    },
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation::from_slice_aligned;
use clumsy_tensor::operation::reduction;
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    DType,
    Device,
    DropoutReplay,
    DynLayout,
    Module,
    Result,
    Rng,
    StorageFormat,
    Tensor,
    TensorElement,
    TensorError,
    TensorMut,
    ValueSpec,
    operation::kernel::{
        Input,
        Kernel,
        Output,
        Scratch,
    },
};
use std::{
    cell::Cell,
    future::Future,
    task::{
        Context,
        Poll,
        Waker,
    },
};

const LENGTHS: [usize; 5] = [0, 1, 17, 73, 257];

fn vulkan(families: &[&'static str]) -> Result<Device> {
    let owner = device()?;
    let Device::Dynamic(dynamic) = &owner else {
        unreachable!()
    };
    assert!(
        clumsy_wgpu_backend::device_features(dynamic.erased())
            .unwrap()
            .contains(clumsy_wgpu_backend::SHADER_PASSTHROUGH)
    );
    log_shaders(&owner, families);
    Ok(owner)
}

fn device() -> Result<Device> {
    let owner = Device::from_env()?;
    // Each test states its own permission, whatever CLUMSY_AUTO_TRANSFER armed.
    clumsy_tensor::transfer::set_auto_transfer(false);
    anyhow::ensure!(
        matches!(&owner, Device::Dynamic(value) if value.erased().backend().name() == "wgpu"),
        "select the WGPU provider through CLUMSY_DEVICE=wgpu"
    );
    if let Device::Dynamic(value) = &owner {
        let info = clumsy_wgpu_backend::adapter_info(value.erased()).expect("selected WGPU owner");
        let features = clumsy_wgpu_backend::device_features(value.erased()).expect("selected WGPU owner");
        assert!(
            (clumsy_wgpu_backend::SHADER_PASSTHROUGH
                | clumsy_wgpu_backend::OPTIONAL_SHADER_FEATURES
                | clumsy_wgpu_backend::TIMESTAMP_QUERY)
                .contains(features),
            "unexpected WGPU device features: {features:?}"
        );
        eprintln!("WGPU_TENSOR_ADAPTER {info:?} features={features:?}");
    }
    Ok(owner)
}

async fn f32_values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn registered_wgpu_add_preserves_offsets_inputs_and_readonly_aliases() -> Result<()> {
    let owner = device()?;
    for len in LENGTHS {
        let lhs: Vec<f32> = (0..len + 10).map(|at| at as f32 * 0.5 - 64.).collect();
        let rhs: Vec<f32> = (0..len + 11).map(|at| 128. - at as f32 * 0.25).collect();
        let left = Tensor::from_slice(&lhs, &[lhs.len()])?
            .view(DynLayout::contiguous(&[len])?, 1)?
            .to_device(&owner)
            .await?;
        let right = Tensor::from_slice(&rhs, &[rhs.len()])?
            .view(DynLayout::contiguous(&[len])?, 2)?
            .to_device(&owner)
            .await?;
        assert_eq!(left.start_offset(), 1);
        assert_eq!(right.start_offset(), 2);
        assert!(left.to_device(&owner).await?.shares_storage(&left));
        let expected: Vec<f32> = (0..len).map(|at| lhs[1 + at] + rhs[2 + at]).collect();
        let output = left.add(&right).await?;
        assert!(output.device().same_device(&owner.as_ref()));
        assert_eq!(f32_values(&output).await?, expected, "Add len={len}");
        // Both readonly slots may name one buffer; writable storage declarations
        // would make this an invalid WebGPU bind group even if no writes occur.
        let doubled = left.add(&left).await?;
        assert_eq!(
            f32_values(&doubled).await?,
            lhs[1..1 + len].iter().map(|value| value + value).collect::<Vec<_>>()
        );
        assert_eq!(
            f32_values(&left.view(DynLayout::contiguous(&[lhs.len()])?, 0)?).await?,
            lhs,
            "Add changed complete LHS backing"
        );
        assert_eq!(
            f32_values(&right.view(DynLayout::contiguous(&[rhs.len()])?, 0)?).await?,
            rhs,
            "Add changed complete RHS backing"
        );
    }
    owner.synchronize().await?;
    Ok(())
}

/// The distance between two finite F32 values in representable values.
fn ulps(actual: f32, expected: f32) -> u32 {
    let ordered = |value: f32| {
        let bits = value.to_bits() as i32;
        if bits < 0 { i32::MIN - bits } else { bits }
    };
    ordered(actual).abs_diff(ordered(expected))
}

/// The 16-bit words of a dense BF16 tensor.
async fn narrow_words(tensor: &Tensor) -> Result<Vec<u16>> {
    let bytes = to_le_bytes(tensor).await?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect())
}

/// The distance between two finite BF16 values in representable values.
fn narrow_ulps(actual: u16, expected: u16) -> u16 {
    let ordered = |bits: u16| {
        let bits = bits as i16;
        if bits < 0 { i16::MIN - bits } else { bits }
    };
    ordered(actual).abs_diff(ordered(expected))
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_built_in_unary_runs_its_family_entry() -> Result<()> {
    let owner = device()?;
    for len in LENGTHS {
        let values: Vec<f32> = (0..len + 3).map(|at| at as f32 * 0.0625 - 2.).collect();
        let host = Tensor::from_slice(&values, &[values.len()])?.view(DynLayout::contiguous(&[len])?, 3)?;
        let input = host.to_device(&owner).await?;
        assert_eq!(input.start_offset(), 3);
        // Repeated multiplication, compared bit for bit with the CPU's result.
        let cubed = input.apply(UPowi(3)).await?;
        assert!(cubed.device().same_device(&owner.as_ref()));
        assert_eq!(cubed.start_offset(), 0);
        assert_eq!(
            f32_values(&cubed).await?,
            f32_values(&host.apply(UPowi(3)).await?).await?,
            "UPowi len={len}"
        );
        // The CPU and the device evaluate the same built-in `erff` adapter, the
        // device as its shader build. Four ULP between them is this test's own
        // allowance; the observed distance is printed.
        let actual = f32_values(&input.apply(Erf).await?).await?;
        let expected = f32_values(&host.apply(Erf).await?).await?;
        let distance = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| ulps(*actual, *expected))
            .max()
            .unwrap_or(0);
        eprintln!("WGPU_UNARY Erf len={len} max_ulp={distance}");
        assert_eq!(actual.len(), len);
        assert!(distance <= 4, "Erf len={len} differs from the CPU by {distance} ULP");
        assert_eq!(
            f32_values(&input.view(DynLayout::contiguous(&[values.len()])?, 0)?).await?,
            values,
            "a unary operation changed its input's backing"
        );
    }
    owner.synchronize().await?;
    Ok(())
}

/// Every published unary operation against the CPU's result for the same
/// values, through its contiguous entry and through its strided entry on
/// permuted axes behind a logical origin. Operations
/// built from exact or correctly rounded steps, and the ported error
/// functions and `DerivativeExp::Libm`, are gated in ULP. Division and the rest evaluate the device's
/// native shader math, whose accuracy is the platform's: their distance is
/// printed, and only finite results within a loose error are required.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_published_unary_operations_agree_with_the_cpu() -> Result<()> {
    /// The loose error a natively evaluated operation may show, relative to
    /// the larger of one and the expected magnitude.
    const NATIVE_ERROR: f32 = 1e-3;
    let owner = device()?;
    let signed: Vec<f32> = (0..257).map(|at| at as f32 * 0.0625 - 8.).collect();
    // Positive values keep the logarithms and the real power defined.
    let positive: Vec<f32> = (0..257).map(|at| 0.03125 + at as f32 * 0.0390625).collect();
    let mut failures = Vec::new();
    macro_rules! compare {
        ($values:expr, $budget:expr, $($op:expr),+ $(,)?) => {$({
            let host = Tensor::from_slice(&$values, &[$values.len()])?;
            let input = host.to_device(&owner).await?;
            let turned = |tensor: &Tensor| tensor.view(DynLayout::contiguous(&[4, 8, 8])?, 1)?.permute(&[2, 0, 1]);
            let strided = ("strided", turned(&host)?, turned(&input)?);
            for (layout, host, input) in [("contiguous", host, input), strided] {
                let actual = f32_values(&input.apply($op).await?).await?;
                let expected = f32_values(&host.apply($op).await?).await?;
                assert_eq!(actual.len(), expected.len(), "{} {layout}", stringify!($op));
                let pairs = || actual.iter().zip(&expected);
                let distance = pairs().map(|(actual, expected)| ulps(*actual, *expected)).max().unwrap_or(0);
                let error = pairs()
                    .map(|(actual, expected)| (actual - expected).abs() / expected.abs().max(1.))
                    .fold(0f32, f32::max);
                let budget: Option<u32> = $budget;
                eprintln!(
                    "WGPU_UNARY {} {layout} max_ulp={distance} max_error={error:e} gate={budget:?}",
                    stringify!($op)
                );
                let passed = match budget {
                    Some(budget) => distance <= budget,
                    None => actual.iter().all(|value| value.is_finite()) && error <= NATIVE_ERROR,
                };
                if !passed {
                    failures.push(format!("{} {layout} max_ulp={distance} max_error={error:e}", stringify!($op)));
                }
            }
        })+};
    }
    compare!(
        signed,
        Some(0),
        Abs,
        Ceil,
        Floor,
        Neg,
        Relu,
        Sign,
        DerivativeSign,
        Identity,
        Sqr,
        Cube,
        UAdd(1.5f32),
        USub(0.25f32),
        UMul(3f32),
        UPowi(3),
    );
    compare!(signed, Some(0), Clamp::new(-1.5f32, 2.25)?);
    // Ties included: the values step by a sixteenth.
    compare!(
        signed,
        Some(0),
        Round(RoundMode::NearestEven),
        Round(RoundMode::NearestAway),
        Round(RoundMode::TowardZero),
        Round(RoundMode::Up),
        Round(RoundMode::Down),
    );
    compare!(signed, Some(4), Erf, NormCdf);
    compare!(
        signed,
        None,
        Affine {
            mul: 1.5f32,
            add: -0.25
        }
    );
    compare!(positive, None, Sqrt::default(), Recip::default(), Rsqrt::default());
    compare!(signed, None, Cos, Sin, Exp, Elu(1f32), UDiv(3f32));
    compare!(
        signed,
        None,
        Gelu::default(),
        Sigmoid::default(),
        Silu::default(),
        Tanh::default(),
    );
    compare!(positive, None, Log, Log10, Log1p, UPowf(1.5f32));
    // The ported exponential reads constants from a table. The native one
    // for negative exponents takes what it is promised: none above zero.
    compare!(signed, Some(4), DerivativeExp::Libm);
    compare!(signed, None, DerivativeExp::Accurate, DerivativeExp::Native);
    let nonpositive: Vec<f32> = (0..257).map(|at| at as f32 * -0.0625).collect();
    compare!(nonpositive, None, DerivativeExp::NativeNegative);
    // Both zeros, fractions beside a half, ties, and the last values with a
    // fraction bit, the first without one and its neighbours. Only the first
    // record of an F32 entry that computes in floats asks a device to keep the
    // sign of a zero, and a device that does not honor that runs the other, so
    // a zero of the other sign is counted and printed, not refused.
    let edges = [
        0f32,
        -0.,
        0.3,
        -0.3,
        0.49999997,
        -0.49999997,
        0.5,
        -0.5,
        1.5,
        -2.5,
        8388607.5,
        -8388607.5,
        8388608.,
        -8388608.,
        8388609.,
        -8388609.,
        16777216.,
    ];
    let host = Tensor::from_slice(&edges, &[edges.len()])?;
    let input = host.to_device(&owner).await?;
    for mode in [
        RoundMode::NearestEven,
        RoundMode::NearestAway,
        RoundMode::TowardZero,
        RoundMode::Up,
        RoundMode::Down,
    ] {
        let actual = f32_values(&input.apply(Round(mode)).await?).await?;
        let expected = f32_values(&host.apply(Round(mode)).await?).await?;
        let zero_signs = actual
            .iter()
            .zip(&expected)
            .filter(|(actual, expected)| actual == expected && actual.to_bits() != expected.to_bits())
            .count();
        eprintln!("WGPU_UNARY Round({mode:?}) edges {actual:?} zero_signs_differing={zero_signs}");
        if actual != expected {
            failures.push(format!("Round({mode:?}) edges {actual:?}, the CPU has {expected:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    owner.synchronize().await?;
    Ok(())
}

/// The published BF16 unary entries against the CPU, in both layouts. The
/// first group must give the CPU's bits: each is exact on these inputs, on
/// the stored bits or in F32. The others hold ported and native F32 math and
/// Affine's fused multiply-add. One of those passes where every result is
/// finite and its worst value lies within one BF16 value of the CPU's, or
/// within the loose error the F32 entries are held to, which is where GELU's
/// negative tail lands: beside zero a small absolute error is many units in
/// the last place. The distance counts the two zeros as one value.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_published_bf16_unary_operations_agree_with_the_cpu() -> Result<()> {
    /// The loose error an operation outside the exact group may show,
    /// relative to the larger of one and the expected magnitude.
    const NATIVE_ERROR: f32 = 1e-3;
    let owner = device()?;
    let narrow = BF16::from_f32;
    let signed: Vec<f32> = (0..257).map(|at| at as f32 * 0.0625 - 8.).collect();
    // Positive values keep the logarithm and the real power defined.
    let positive: Vec<f32> = (0..257).map(|at| 0.03125 + at as f32 * 0.0390625).collect();
    let mut failures = Vec::new();
    macro_rules! compare {
        ($values:expr, $exact:expr, $($op:expr),+ $(,)?) => {$({
            let host = Tensor::from_slice(&$values, &[$values.len()])?
                .to_dtype(DType::BF16)
                .await?;
            let input = host.to_device(&owner).await?;
            let turned = |tensor: &Tensor| tensor.view(DynLayout::contiguous(&[4, 8, 8])?, 1)?.permute(&[2, 0, 1]);
            let strided = ("strided", turned(&host)?, turned(&input)?);
            for (layout, host, input) in [("contiguous", host, input), strided] {
                let result = input.apply($op).await?;
                assert_eq!(result.dtype(), DType::BF16, "{} {layout}", stringify!($op));
                assert!(result.device().same_device(&owner.as_ref()), "{} {layout}", stringify!($op));
                let actual = narrow_words(&result).await?;
                let expected = narrow_words(&host.apply($op).await?).await?;
                assert_eq!(actual.len(), expected.len(), "{} {layout}", stringify!($op));
                let pairs = || actual.iter().zip(&expected);
                let distance = pairs().map(|(actual, expected)| narrow_ulps(*actual, *expected)).max().unwrap_or(0);
                let differing = pairs().filter(|(actual, expected)| actual != expected).count();
                let values = |bits: &u16| BF16::from_bits(*bits).to_f32();
                let error = pairs()
                    .map(|(actual, expected)| (values(actual) - values(expected)).abs() / values(expected).abs().max(1.))
                    .fold(0f32, f32::max);
                let exact: bool = $exact;
                eprintln!(
                    "WGPU_UNARY_BF16 {} {layout} max_ulp={distance} max_error={error:e} differing={differing}/{} exact={exact}",
                    stringify!($op),
                    actual.len()
                );
                let passed = if exact {
                    distance == 0
                } else {
                    actual.iter().all(|bits| values(bits).is_finite()) && (distance <= 1 || error <= NATIVE_ERROR)
                };
                if !passed {
                    failures.push(format!(
                        "{} {layout} max_ulp={distance} max_error={error:e} differing={differing}",
                        stringify!($op)
                    ));
                }
            }
        })+};
    }
    compare!(
        signed,
        true,
        Abs,
        Ceil,
        Floor,
        Neg,
        Relu,
        Sign,
        Identity,
        Sqr,
        Cube,
        UAdd(narrow(1.5)),
        USub(narrow(0.25)),
        UMul(narrow(3.)),
        UPowi(3),
    );
    compare!(signed, true, Clamp::new(narrow(-1.5), narrow(2.25))?);
    // Ties included: the values step by a sixteenth.
    compare!(
        signed,
        true,
        Round(RoundMode::NearestEven),
        Round(RoundMode::NearestAway),
        Round(RoundMode::TowardZero),
        Round(RoundMode::Up),
        Round(RoundMode::Down),
    );
    compare!(
        signed,
        false,
        Erf,
        NormCdf,
        Affine {
            mul: narrow(1.5),
            add: narrow(-0.25)
        },
        Exp,
        Elu(1f32),
        UDiv(narrow(3.)),
        Gelu::default(),
        Sigmoid::default(),
        Silu::default(),
        Tanh::default(),
    );
    compare!(
        positive,
        false,
        Sqrt::default(),
        Recip::default(),
        Rsqrt::default(),
        Log,
        UPowf(1.5f32),
    );
    assert!(failures.is_empty(), "{failures:#?}");
    owner.synchronize().await?;
    Ok(())
}

/// Every published binary operation against the CPU's result: on same-shape
/// contiguous operands, on a permuted left operand and on a right operand
/// broadcast along the first axis. Sums, differences, products and the
/// comparisons are exact for these values and compare bit for bit. Division
/// is the device's native shader division: its distance is printed and a
/// loose relative error is required.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_published_binary_operations_agree_with_the_cpu() -> Result<()> {
    let owner = device()?;
    // Multiples of a quarter: every sum, difference and product is exact.
    let left: Vec<f32> = (0..24).map(|at| at as f32 * 0.5 - 6.).collect();
    // No zero, and some values equal to the left operand's.
    let right: Vec<f32> = (0..24).map(|at| ((at * 7) % 11) as f32 * 0.75 - 3.25).collect();
    let row: Vec<f32> = (0..6).map(|at| at as f32 * 0.5 - 1.25).collect();
    let host = |values: &[f32], dims: &[usize]| Tensor::from_slice(values, dims);
    let turned = |tensor: &Tensor| tensor.view(DynLayout::contiguous(&[6, 4])?, 0)?.permute(&[1, 0]);
    let (a, b, c) = (host(&left, &[4, 6])?, host(&right, &[4, 6])?, host(&row, &[6])?);
    let on = [
        a.to_device(&owner).await?,
        b.to_device(&owner).await?,
        c.to_device(&owner).await?,
    ];
    let cases = [
        ("contiguous", a.clone(), b.clone(), on[0].clone(), on[1].clone()),
        ("strided", turned(&a)?, b.clone(), turned(&on[0])?, on[1].clone()),
        ("broadcast", a.clone(), c.clone(), on[0].clone(), on[2].clone()),
    ];
    let mut failures = Vec::new();
    for (layout, lhs, rhs, device_lhs, device_rhs) in &cases {
        macro_rules! exact {
            ($element:ty, $bits:expr, $($method:ident),+) => {$({
                let actual = device_lhs.$method(device_rhs).await?.to_device(&Device::Cpu).await?;
                let expected = lhs.$method(rhs).await?;
                assert_eq!(actual.shape(), expected.shape(), "{} {layout}", stringify!($method));
                let bits = |tensor: &Tensor| -> Result<Vec<u32>> {
                    Ok(tensor.as_slice::<$element>()?.iter().copied().map($bits).collect())
                };
                eprintln!("WGPU_BINARY {} {layout}", stringify!($method));
                if bits(&actual)? != bits(&expected.to_device(&Device::Cpu).await?)? {
                    failures.push(format!("{} {layout}", stringify!($method)));
                }
            })+};
        }
        exact!(f32, f32::to_bits, add, sub, mul, maximum, minimum);
        exact!(u8, u32::from, eq, ne, lt, le, gt, ge);
        let actual = f32_values(&device_lhs.div(device_rhs).await?).await?;
        let expected = f32_values(&lhs.div(rhs).await?).await?;
        let pairs = || actual.iter().zip(&expected);
        let distance = pairs()
            .map(|(actual, expected)| ulps(*actual, *expected))
            .max()
            .unwrap_or(0);
        let error = pairs()
            .map(|(actual, expected)| (actual - expected).abs() / expected.abs().max(1.))
            .fold(0f32, f32::max);
        eprintln!("WGPU_BINARY div {layout} max_ulp={distance} max_error={error:e}");
        if actual.len() != expected.len() || !actual.iter().all(|value| value.is_finite()) || error > 1e-5 {
            failures.push(format!("div {layout} max_ulp={distance} max_error={error:e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert_eq!(
        f32_values(&on[0]).await?,
        left,
        "a binary operation changed its input's backing"
    );
    owner.synchronize().await?;
    Ok(())
}

/// One mask and value dtype through the selection entries: equal contiguous
/// shapes, a permuted mask, false values broadcast from a row, views that
/// start at elements a narrow dtype does not align to a word, one buffer bound
/// as both values, and one element broadcast across ranks. Every selected
/// value is the CPU's, bit for bit.
async fn selection_matches<I: TensorElement, T: TensorElement, B: PartialEq + std::fmt::Debug>(
    owner: &Device,
    mask: &[I],
    yes: &[T],
    no: &[T],
    bits: fn(T) -> B,
) -> Result<()> {
    let host = [
        Tensor::from_slice(mask, &[4, 6])?,
        Tensor::from_slice(yes, &[4, 6])?,
        Tensor::from_slice(no, &[4, 6])?,
        Tensor::from_slice(&no[..6], &[6])?,
    ];
    let mut on = Vec::new();
    for tensor in &host {
        on.push(tensor.to_device(owner).await?);
    }
    let layouts = |from: &[Tensor]| -> Result<Vec<(&'static str, [Tensor; 3])>> {
        let at = |tensor: &Tensor, dims: &[usize], origin: usize| tensor.view(DynLayout::contiguous(dims)?, origin);
        let whole = |index: usize| from[index].clone();
        Ok(vec![
            ("contiguous", [whole(0), whole(1), whole(2)]),
            (
                "strided",
                [at(&from[0], &[6, 4], 0)?.permute(&[1, 0])?, whole(1), whole(2)],
            ),
            ("broadcast", [whole(0), whole(1), whole(3)]),
            (
                "origins",
                [
                    at(&from[0], &[3, 5], 1)?,
                    at(&from[1], &[3, 5], 3)?,
                    at(&from[2], &[3, 5], 6)?,
                ],
            ),
            (
                "strided origins",
                [
                    at(&from[0], &[5, 3], 2)?.permute(&[1, 0])?,
                    at(&from[1], &[3, 5], 1)?,
                    at(&from[2], &[3, 5], 5)?,
                ],
            ),
            ("one buffer for both values", [whole(0), whole(1), whole(1)]),
            // The mask's fifth element selects and its fourth does not.
            (
                "one element",
                [
                    at(&from[0], &[1], 4)?,
                    at(&from[1], &[1, 1], 5)?,
                    at(&from[2], &[1, 1], 7)?,
                ],
            ),
            (
                "one element unselected",
                [
                    at(&from[0], &[1], 3)?,
                    at(&from[1], &[1, 1], 5)?,
                    at(&from[2], &[1, 1], 7)?,
                ],
            ),
        ])
    };
    let read =
        |tensor: &Tensor| -> Result<Vec<B>> { Ok(tensor.as_slice::<T>()?.iter().map(|&value| bits(value)).collect()) };
    for ((layout, cpu), (_, device)) in layouts(&host)?.into_iter().zip(layouts(&on)?) {
        let expected = cpu[0].where_cond(&cpu[1], &cpu[2]).await?;
        let actual = device[0].where_cond(&device[1], &device[2]).await?;
        assert!(actual.device().same_device(&on[1].device()));
        let actual = actual.to_device(&Device::Cpu).await?;
        assert_eq!(actual.shape(), expected.shape(), "{layout}");
        eprintln!("WGPU_WHERE {} {layout}", std::any::type_name::<(I, T)>());
        assert_eq!(
            read(&actual)?,
            read(&expected)?,
            "{} {layout}",
            std::any::type_name::<(I, T)>()
        );
    }
    Ok(())
}

/// Selection through the ternary module's entries for every published mask
/// and value dtype, then with a mask that starts on the host: the device is
/// asked before the mask moves, and the result is the CPU's.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_selection_agrees_with_the_cpu() -> Result<()> {
    let owner = device()?;
    let pattern = |at: usize| if at % 3 == 0 { 0 } else { at as u32 + 1 };
    let yes: Vec<f32> = (0..24).map(|at| at as f32 * 0.5 - 6.).collect();
    let no: Vec<f32> = (0..24).map(|at| -(at as f32) - 100.25).collect();
    macro_rules! words {
        ($mask:expr; $($word:ty),+) => {$({
            let yes: Vec<$word> = (0..24).map(|at| (at * 7 + 1) as $word).collect();
            let no: Vec<$word> = (0..24).map(|at| (200 - at) as $word).collect();
            selection_matches(&owner, $mask, &yes, &no, |value| value).await?;
        })+};
    }
    macro_rules! masks {
        ($($mask:ty),+) => {$({
            let mask: Vec<$mask> = (0..24).map(|at| pattern(at) as $mask).collect();
            selection_matches(&owner, &mask, &yes, &no, f32::to_bits).await?;
            let halves = |values: &[f32]| values.iter().map(|&value| F16::from_f32(value)).collect::<Vec<_>>();
            selection_matches(&owner, &mask, &halves(&yes), &halves(&no), F16::to_bits).await?;
            let brains = |values: &[f32]| values.iter().map(|&value| BF16::from_f32(value)).collect::<Vec<_>>();
            selection_matches(&owner, &mask, &brains(&yes), &brains(&no), BF16::to_bits).await?;
            words!(&mask; u8, u16, u32);
        })+};
    }
    masks!(u8, u16, u32);
    let mask: Vec<u8> = (0..24).map(|at| pattern(at) as u8).collect();
    let host_mask = Tensor::from_slice(&mask, &[4, 6])?;
    let (host_yes, host_no) = (Tensor::from_slice(&yes, &[4, 6])?, Tensor::from_slice(&no, &[4, 6])?);
    let (device_yes, device_no) = (host_yes.to_device(&owner).await?, host_no.to_device(&owner).await?);
    let expected = f32_values(&host_mask.where_cond(&host_yes, &host_no).await?).await?;
    let moved = {
        let _scope = clumsy_tensor::transfer::auto_transfer_scope(true);
        host_mask.where_cond(&device_yes, &device_no).await?
    };
    assert!(moved.device().same_device(&device_yes.device()));
    assert_eq!(f32_values(&moved).await?, expected);
    // A comparison's U8 result selects without leaving the device.
    let chosen = device_yes
        .gt(&device_no)
        .await?
        .where_cond(&device_yes, &device_no)
        .await?;
    assert_eq!(f32_values(&chosen).await?, yes);
    // One buffer bound as the mask and as both values.
    let words: Vec<u32> = (0..24).map(pattern).collect();
    let bound = Tensor::from_slice(&words, &[4, 6])?.to_device(&owner).await?;
    let same = bound.where_cond(&bound, &bound).await?;
    assert_eq!(*same.to_device(&Device::Cpu).await?.as_slice::<u32>()?, words[..]);
    // 4,213,697 elements: 65,535 workgroups of 64 invocations reach 4,194,240
    // of them in their first pass, through the contiguous entry and the
    // indexed one.
    let count = 1031 * 67 * 61;
    let wide = [
        Tensor::from_slice(&(0..count).map(|at| (at % 5) as u8).collect::<Vec<_>>(), &[count])?,
        Tensor::from_slice(&(0..count).map(|at| at as f32).collect::<Vec<_>>(), &[count])?,
        Tensor::from_slice(&(0..count).map(|at| -(at as f32) - 1.).collect::<Vec<_>>(), &[count])?,
    ];
    let mut wide_on = Vec::new();
    for tensor in &wide {
        wide_on.push(tensor.to_device(&owner).await?);
    }
    let layouts = |from: &[Tensor]| -> Result<[(&'static str, [Tensor; 3]); 2]> {
        let boxed = |tensor: &Tensor| tensor.view(DynLayout::contiguous(&[61, 1031, 67])?, 0);
        Ok([
            ("contiguous", [from[0].clone(), from[1].clone(), from[2].clone()]),
            (
                "strided",
                [
                    from[0]
                        .view(DynLayout::contiguous(&[1031, 67, 61])?, 0)?
                        .permute(&[2, 0, 1])?,
                    boxed(&from[1])?,
                    boxed(&from[2])?,
                ],
            ),
        ])
    };
    for ((layout, cpu), (_, device)) in layouts(&wide)?.into_iter().zip(layouts(&wide_on)?) {
        let expected = cpu[0].where_cond(&cpu[1], &cpu[2]).await?;
        let actual = device[0].where_cond(&device[1], &device[2]).await?;
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert!(
            bits(f32_values(&actual).await?) == bits(f32_values(&expected).await?),
            "{layout} selection past one pass of the grid"
        );
    }
    // A full-width mask must test both halves. An operand on another
    // owner without leave to move it remains a mismatch.
    let long = Tensor::from_slice(&[1i64 << 40, 0, -1, 1], &[4])?;
    let (four_yes, four_no) = (
        device_yes.view(DynLayout::contiguous(&[4])?, 0)?,
        device_no.view(DynLayout::contiguous(&[4])?, 0)?,
    );
    let selected = long.to_device(&owner).await?.where_cond(&four_yes, &four_no).await?;
    assert!(selected.device().same_device(&four_yes.device()));
    let expected = long
        .where_cond(
            &four_yes.to_device(&Device::Cpu).await?,
            &four_no.to_device(&Device::Cpu).await?,
        )
        .await?;
    assert_eq!(to_le_bytes(&selected).await?, to_le_bytes(&expected).await?);
    let error = host_mask.where_cond(&device_yes, &device_no).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<TensorError>(),
        Some(&TensorError::BackendMismatch),
        "{error:#}"
    );
    owner.synchronize().await?;
    Ok(())
}

/// Fused multiply-add through the ternary module's entries under both
/// policies: equal contiguous shapes, a permuted input, a broadcast addend,
/// views behind an origin, one buffer bound three times, one element
/// broadcast across ranks, and more elements than one pass of a capped grid
/// covers. Whether a shader's `fma` rounds once is the device's choice, so
/// results are held to a relative bound and the distance is printed; a
/// product that separates the two roundings reports which the device gave.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_fused_multiply_add_agrees_with_the_cpu() -> Result<()> {
    use clumsy_compute::ops::{
        Fma,
        Policy,
    };
    use clumsy_tensor::operation;
    let owner = device()?;
    // Every product and sum of these is exact in F32.
    let input: Vec<f32> = (0..24).map(|at| at as f32 * 0.375 - 4.).collect();
    let multiplier: Vec<f32> = (0..24).map(|at| ((at * 5) % 13) as f32 * 0.5 - 2.75).collect();
    let addend: Vec<f32> = (0..24).map(|at| 1.5 - at as f32 * 0.0625).collect();
    let host = [
        Tensor::from_slice(&input, &[4, 6])?,
        Tensor::from_slice(&multiplier, &[4, 6])?,
        Tensor::from_slice(&addend, &[4, 6])?,
        Tensor::from_slice(&addend[..6], &[6])?,
    ];
    let mut on = Vec::new();
    for tensor in &host {
        on.push(tensor.to_device(&owner).await?);
    }
    let layouts = |from: &[Tensor]| -> Result<Vec<(&'static str, [Tensor; 3])>> {
        let at = |tensor: &Tensor, dims: &[usize], origin: usize| tensor.view(DynLayout::contiguous(dims)?, origin);
        let whole = |index: usize| from[index].clone();
        Ok(vec![
            ("contiguous", [whole(0), whole(1), whole(2)]),
            (
                "strided",
                [at(&from[0], &[6, 4], 0)?.permute(&[1, 0])?, whole(1), whole(2)],
            ),
            ("broadcast", [whole(0), whole(1), whole(3)]),
            (
                "origins",
                [
                    at(&from[0], &[3, 5], 1)?,
                    at(&from[1], &[3, 5], 3)?,
                    at(&from[2], &[3, 5], 6)?,
                ],
            ),
            (
                "strided origins",
                [
                    at(&from[0], &[5, 3], 2)?.permute(&[1, 0])?,
                    at(&from[1], &[3, 5], 1)?,
                    at(&from[2], &[3, 5], 5)?,
                ],
            ),
            ("one buffer three times", [whole(0), whole(0), whole(0)]),
            (
                "one element",
                [
                    at(&from[0], &[1], 4)?,
                    at(&from[1], &[1, 1], 5)?,
                    at(&from[2], &[1], 7)?,
                ],
            ),
        ])
    };
    for policy in [Policy::Full, Policy::Approx] {
        for ((layout, cpu), (_, device)) in layouts(&host)?.into_iter().zip(layouts(&on)?) {
            let expected = operation::invoke(Fma(policy), &cpu).await?;
            let output = operation::invoke(Fma(policy), &device).await?;
            assert!(output.device().same_device(&on[1].device()));
            assert_eq!(output.shape(), expected.shape(), "{policy:?} {layout}");
            let (actual, expected) = (f32_values(&output).await?, f32_values(&expected).await?);
            let pairs = || actual.iter().zip(&expected);
            let distance = pairs()
                .map(|(actual, expected)| ulps(*actual, *expected))
                .max()
                .unwrap_or(0);
            let error = pairs()
                .map(|(actual, expected)| (actual - expected).abs() / expected.abs().max(1.))
                .fold(0f32, f32::max);
            eprintln!("WGPU_FMA {policy:?} {layout} max_ulp={distance} max_error={error:e}");
            assert!(
                error <= 1e-5,
                "{policy:?} {layout} max_ulp={distance} max_error={error:e}"
            );
        }
    }
    // 4,213,697 elements: 65,535 workgroups of 64 invocations reach 4,194,240
    // of them in their first pass, through the contiguous entry and the
    // indexed one. Whole numbers below 2^24 keep every result exact.
    let count = 1031 * 67 * 61;
    let wide = [
        Tensor::from_slice(&(0..count).map(|at| at as f32).collect::<Vec<_>>(), &[count])?,
        Tensor::from_slice(&(0..count).map(|at| (at % 4) as f32 - 1.).collect::<Vec<_>>(), &[count])?,
        Tensor::from_slice(&(0..count).map(|at| (at % 3) as f32 - 1.).collect::<Vec<_>>(), &[count])?,
    ];
    let mut wide_on = Vec::new();
    for tensor in &wide {
        wide_on.push(tensor.to_device(&owner).await?);
    }
    let layouts = |from: &[Tensor]| -> Result<[(&'static str, [Tensor; 3]); 2]> {
        let boxed = |tensor: &Tensor| tensor.view(DynLayout::contiguous(&[61, 1031, 67])?, 0);
        Ok([
            ("contiguous", [from[0].clone(), from[1].clone(), from[2].clone()]),
            (
                "strided",
                [
                    from[0]
                        .view(DynLayout::contiguous(&[1031, 67, 61])?, 0)?
                        .permute(&[2, 0, 1])?,
                    boxed(&from[1])?,
                    boxed(&from[2])?,
                ],
            ),
        ])
    };
    for ((layout, cpu), (_, device)) in layouts(&wide)?.into_iter().zip(layouts(&wide_on)?) {
        let expected = f32_values(&operation::invoke(Fma(Policy::Full), &cpu).await?).await?;
        let actual = f32_values(&operation::invoke(Fma(Policy::Full), &device).await?).await?;
        assert!(actual == expected, "{layout} FMA past one pass of the grid");
    }
    // (1 + 2^-13)(1 - 2^-13) is 1 - 2^-26, which rounds to 1 as an F32: with
    // -1 added, one rounding gives -2^-26 and a rounded product gives 0.
    let (a, b, c) = (1. + 2f32.powi(-13), 1. - 2f32.powi(-13), -1f32);
    let (once, twice) = (a.mul_add(b, c), a * b + c);
    assert_eq!((once, twice), (-(2f32.powi(-26)), 0.));
    let rounding = |value: f32| match value {
        value if value == once => "one rounding",
        value if value == twice => "a rounded product",
        _ => "neither",
    };
    let separating = [
        Tensor::from_slice(&[a; 4], &[4])?,
        Tensor::from_slice(&[b; 4], &[4])?,
        Tensor::from_slice(&[c; 4], &[4])?,
    ];
    let separating_on = [
        separating[0].to_device(&owner).await?,
        separating[1].to_device(&owner).await?,
        separating[2].to_device(&owner).await?,
    ];
    for policy in [Policy::Full, Policy::Approx] {
        let cpu = f32_values(&operation::invoke(Fma(policy), &separating).await?).await?;
        let device = f32_values(&operation::invoke(Fma(policy), &separating_on).await?).await?;
        eprintln!(
            "WGPU_FMA_ROUNDING {policy:?} device={:e} ({}) cpu={:e} ({})",
            device[0],
            rounding(device[0]),
            cpu[0],
            rounding(cpu[0])
        );
        assert!(
            device.iter().all(|value| (value - cpu[0]).abs() <= 1e-5),
            "{policy:?} {device:?}"
        );
    }
    owner.synchronize().await?;
    Ok(())
}

/// A dense tensor's values as the words that store them.
fn dense_words(tensor: &Tensor) -> Result<Vec<u32>> {
    macro_rules! words {
        ($element:ty, $word:expr) => {
            tensor
                .as_slice::<$element>()?
                .iter()
                .copied()
                .map($word)
                .collect()
        };
    }
    Ok(match tensor.dtype() {
        DType::U8 => words!(u8, u32::from),
        DType::I8 => words!(i8, |value| u32::from(value as u8)),
        DType::U16 => words!(u16, u32::from),
        DType::I16 => words!(i16, |value| u32::from(value as u16)),
        DType::U32 => words!(u32, |value| value),
        DType::I32 => words!(i32, |value| value as u32),
        DType::F16 => words!(F16, |value: F16| u32::from(value.to_bits())),
        DType::BF16 => words!(BF16, |value: BF16| u32::from(value.to_bits())),
        DType::F32 => words!(f32, f32::to_bits),
        dtype => anyhow::bail!("{dtype:?} has no word form here"),
    })
}

/// Casts between the nine published dtypes of 32 bits and below, from a
/// contiguous source, bit for bit as on the CPU: values in and out of every
/// target's range, fractions, and integers wide enough to round into a half,
/// from the start of a tensor and from partway into it, and for more elements
/// than one pass of a capped grid covers. Permuted inputs pack on the device.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_casts_agree_with_the_cpu() -> Result<()> {
    let owner = device()?;
    let values = [
        -70000.5f32,
        -32768.,
        -130.75,
        -3.5,
        -1.,
        -0.25,
        0.,
        0.5,
        1.,
        2.5,
        100.,
        127.,
        128.,
        255.,
        256.,
        300.25,
        2049.,
        4097.,
        32767.,
        40000.,
        65535.,
        70000.5,
        16777217.,
        2147483648.,
    ];
    const DTYPES: [DType; 9] = [
        DType::U8,
        DType::I8,
        DType::U16,
        DType::I16,
        DType::U32,
        DType::I32,
        DType::F16,
        DType::BF16,
        DType::F32,
    ];
    let host = Tensor::from_slice(&values, &[4, 6])?;
    let mut failures = Vec::new();
    for from in DTYPES {
        let source = host.to_dtype(from).await?;
        let moved = source.to_device(&owner).await?;
        for to in DTYPES {
            if from == to {
                continue;
            }
            let expected = source.to_dtype(to).await?;
            let actual = moved.to_dtype(to).await?;
            assert!(actual.device().same_device(&moved.device()));
            assert_eq!(actual.dtype(), to);
            eprintln!("WGPU_CAST {from:?} {to:?}");
            if dense_words(&actual.to_device(&Device::Cpu).await?)? != dense_words(&expected)? {
                failures.push(format!("{from:?} to {to:?}"));
            }
            // A source that starts at its fourth element, which a narrow
            // dtype does not align to a word.
            let partway = |tensor: &Tensor| tensor.view(DynLayout::contiguous(&[3, 5])?, 3);
            let expected = partway(&source)?.to_dtype(to).await?;
            let actual = partway(&moved)?.to_dtype(to).await?;
            if dense_words(&actual.to_device(&Device::Cpu).await?)? != dense_words(&expected)? {
                failures.push(format!("{from:?} to {to:?} from an origin"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    // 4,213,697 elements: 65,535 workgroups of 64 invocations reach 4,194,240
    // of them in their first pass. Narrow values are read and written here.
    let count = 1031 * 67 * 61;
    let bytes = Tensor::from_slice(&(0..count).map(|at| (at % 251) as u8).collect::<Vec<_>>(), &[count])?;
    for (from, to) in [
        (DType::U8, DType::U16),
        (DType::U16, DType::F32),
        (DType::F32, DType::U8),
    ] {
        let source = if from == DType::U8 {
            bytes.clone()
        } else {
            bytes.to_dtype(from).await?
        };
        let expected = source.to_dtype(to).await?;
        let actual = source.to_device(&owner).await?.to_dtype(to).await?;
        assert!(
            dense_words(&actual.to_device(&Device::Cpu).await?)? == dense_words(&expected)?,
            "{from:?} to {to:?} past one pass of the grid"
        );
    }
    let turned = host.to_device(&owner).await?.permute(&[1, 0])?;
    let actual = turned.to_dtype(DType::I32).await?;
    let expected = host.permute(&[1, 0])?.to_dtype(DType::I32).await?;
    assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?);
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_dense_attention_streams_visible_keys_on_owner() -> Result<()> {
    use clumsy_tensor::paged::{
        sdpa,
        sdpa_masked_noncausal,
        sdpa_masked_window,
        sdpa_noncausal,
        sdpa_padded_prefix,
    };
    let owner = vulkan(&["nn", "data"])?;
    let rows = async |tokens: usize, phase: f32| -> Result<Tensor> {
        let values = (0..tokens * 2 * 64)
            .map(|index| (index as f32 * 0.37 + phase).sin())
            .collect::<Vec<_>>();
        Tensor::from_slice(&values, &[tokens, 2, 64])?
            .to_dtype(DType::BF16)
            .await
    };
    let host = [rows(9, 0.1).await?, rows(17, 0.7).await?, rows(17, 1.3).await?];
    let mut moved = Vec::new();
    for tensor in &host {
        moved.push(tensor.to_device(&owner).await?);
    }
    let computed = sdpa(&moved[0], &moved[1], &moved[2], 8, 0.125, None).await?;
    let expected = sdpa(&host[0], &host[1], &host[2], 8, 0.125, None).await?;
    assert!(computed.device().same_device(&owner.as_ref()));
    assert_eq!(to_le_bytes(&computed).await?, to_le_bytes(&expected).await?);
    // Strided grouped K/V, unequal Q/K lengths, and more than one key block.
    let run = async |device: &Device| -> Result<Vec<Tensor>> {
        let q = host[0].to_device(device).await?;
        let k = rows(139, 0.7).await?.to_device(device).await?.narrow(1, 0, 1)?;
        let v = rows(139, 1.3).await?.to_device(device).await?.narrow(1, 1, 1)?;
        Ok(vec![
            sdpa(&q.to_dtype(DType::F32).await?, &k, &v, 130, 0.125, Some(13)).await?,
            sdpa_masked_window(&q, &k, &v, 0.125, 4).await?,
            sdpa_noncausal(&q, &k, &v, 0.125).await?,
            sdpa_masked_noncausal(&q, &k, &v, 0.125).await?,
            sdpa_padded_prefix(&q, &k, &v, 0.125).await?,
        ])
    };
    for (actual, expected) in run(&owner).await?.iter().zip(run(&Device::Cpu).await?) {
        assert!(actual.device().same_device(&owner.as_ref()));
        assert_eq!(to_le_bytes(actual).await?, to_le_bytes(&expected).await?);
    }
    for result in [
        sdpa(&moved[0].with_grad()?, &moved[1], &moved[2], 8, 0.125, None).await,
        sdpa_noncausal(&moved[0], &moved[1].with_grad()?, &moved[2], 0.125).await,
        sdpa_padded_prefix(&moved[0], &moved[1], &moved[2].with_grad()?, 0.125).await,
    ] {
        let error = result.unwrap_err();
        assert!(error.is::<UnsupportedOperation>(), "{error:#}");
    }
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_paged_attention_appends_and_decodes_on_owner() -> Result<()> {
    use clumsy_tensor::paged::{
        KvSequence,
        PagedKv,
    };
    async fn run<const BF: bool>(owner: &Device, dtype: DType) -> Result<()> {
        let mut cache = PagedKv::<BF>::new(2, 3, 2, 1, 3, owner).await?;
        let blocks = [2, 0, 1];
        let rows = async |values: &[f32]| {
            Tensor::from_slice_on(values, &[values.len() / 3, 1, 3], owner)
                .await?
                .to_dtype(dtype)
                .await
        };
        let k = rows(&[0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.]).await?;
        let v = rows(&[1., 2., 3., 3., 4., 5., 5., 6., 7., 7., 8., 9.]).await?;
        let batch = cache
            .prepare_capacity(
                &[KvSequence {
                    position: 0,
                    count: 3,
                    blocks: &blocks,
                }],
                6,
            )
            .await?;
        let q = rows(&[0.; 9]).await?.broadcast_as(&[3, 2, 3])?;
        let first = cache
            .append_attention(1, &batch, &q, &k.narrow(0, 0, 3)?, &v.narrow(0, 0, 3)?, 1.)
            .await?;
        assert!(first.device().same_device(&owner.as_ref()));
        let values = f32_values(&first.to_dtype(DType::F32).await?).await?;
        for (i, value) in values.iter().enumerate() {
            assert!((*value - (1 + i / 6 + i % 3) as f32).abs() < 1e-6);
        }
        let batch = cache
            .prepare(&[KvSequence {
                position: 3,
                count: 1,
                blocks: &blocks,
            }])
            .await?;
        cache
            .append_kv(1, &batch, &k.narrow(0, 3, 1)?, &v.narrow(0, 3, 1)?)
            .await?;
        let q = rows(&[0., 0., 1.]).await?;
        let result = cache.attention(1, &batch, &q, 1., BF.then_some(2)).await?;
        assert!(result.device().same_device(&owner.as_ref()));
        let actual = f32_values(&result.to_dtype(DType::F32).await?).await?;
        let e = 1f32.exp();
        let base = if BF {
            (5. + 7. * e) / (1. + e)
        } else {
            (9. + 7. * e) / (3. + e)
        };
        for (i, value) in actual.iter().enumerate() {
            assert!(
                (*value - (base + i as f32)).abs() <= if BF { 0.032 } else { 1e-6 },
                "{actual:?}"
            );
        }
        if BF && dtype == DType::BF16 {
            let error = cache.attention(1, &batch, &q.with_grad()?, 1., None).await.unwrap_err();
            assert!(error.is::<UnsupportedOperation>(), "{error:#}");
        } else if !BF {
            assert!(cache.attention(1, &batch, &q, 1., Some(2)).await.is_err());
        }
        Ok(())
    }
    let owner = vulkan(&["nn", "reduce", "data"])?;
    run::<false>(&owner, DType::F32).await?;
    run::<true>(&owner, DType::BF16).await?;
    run::<true>(&owner, DType::F32).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_cached_rotary_tracks_the_input_on_owner() -> Result<()> {
    let owner = device()?;
    log_shaders(&owner, &["nn", "data"]);
    let values = (0..512)
        .map(|i| BF16::from_f32((i % 121 + 1) as f32))
        .collect::<Vec<_>>();
    let x = Tensor::from_slice_on(&values, &[1, 2, 256], &owner)
        .await?
        .with_grad()?;
    let c = Tensor::from_slice_on(&[BF16::ZERO; 33], &[1, 1, 33], &owner)
        .await?
        .narrow(2, 1, 32)?;
    let s = Tensor::from_slice_on(&[BF16::from_f32(1.); 32], &[1, 1, 32], &owner).await?;
    let y = clumsy_tensor::operation::rotary_split_half(&x, &c, &s, true).await?;
    assert!(y.device().same_device(&owner.as_ref()));
    let gradients = backward(&y, None, BackwardMode::Detached).await?;
    let dx = f32_values(gradients.get(&x)?.unwrap()).await?;
    let output = y.to_device(&Device::Cpu).await?;
    for (i, &v) in output.as_slice::<BF16>()?.iter().enumerate() {
        let (expected, grad) = match i % 256 {
            0..32 => (-values[i + 32].to_f32(), 1.),
            32..64 => (values[i - 32].to_f32(), -1.),
            _ => (values[i].to_f32(), 1.),
        };
        assert_eq!((v.to_f32(), dx[i]), (expected, grad));
    }
    Ok(())
}

/// The strided unary entry on the layouts its packet carries inline: permuted,
/// stepped and repeated axes, six of them, behind a logical origin, and more
/// elements than one pass of a capped grid covers. Every result is the CPU's
/// bit for bit, or equal in value where an operation can give a zero. The
/// entry divides each index by its prepared dividers: a device that grants
/// 64-bit integers runs the record that takes a quotient from a 64-bit
/// product, any other the record that assembles it from 16-bit halves. In
/// that record `Round` also tests its packet's axes tag on the tag's two
/// words.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_strided_unary_follows_its_layout() -> Result<()> {
    let owner = device()?;
    if let Device::Dynamic(value) = &owner {
        let features = clumsy_wgpu_backend::device_features(value.erased()).expect("selected WGPU owner");
        eprintln!("WGPU_STRIDED_UNARY features={features:?}");
    }
    // Every value, its sum with 1.5 and its rounding are exact in F32.
    let values: Vec<f32> = (0..4_213_700).map(|at| at as f32 * 0.25 - 300.).collect();
    let host = Tensor::from_slice(&values, &[values.len()])?;
    let input = host.to_device(&owner).await?;
    let permuted = |dims: &'static [usize], axes: &'static [usize], origin: usize| {
        move |tensor: &Tensor| tensor.view(DynLayout::contiguous(dims)?, origin)?.permute(axes)
    };
    let stepped = |dims: &'static [usize], strides: &'static [usize], origin: usize| {
        move |tensor: &Tensor| tensor.view(DynLayout::strided(dims, strides)?, origin)
    };
    let layouts: [(&str, Box<dyn Fn(&Tensor) -> Result<Tensor>>); 8] = [
        ("3x5x7 as 7x3x5", Box::new(permuted(&[3, 5, 7], &[2, 0, 1], 2))),
        ("3x5x7 as 5x7x3", Box::new(permuted(&[3, 5, 7], &[1, 2, 0], 0))),
        ("17x3x11 as 3x17x11", Box::new(permuted(&[17, 3, 11], &[1, 0, 2], 5))),
        // 4,213,697 elements: 65,535 workgroups of 64 invocations reach
        // 4,194,240 of them in their first pass.
        (
            "1031x67x61 as 61x1031x67",
            Box::new(permuted(&[1031, 67, 61], &[2, 0, 1], 3)),
        ),
        (
            "six axes reversed",
            Box::new(permuted(&[2, 3, 2, 2, 3, 2], &[5, 4, 3, 2, 1, 0], 1)),
        ),
        ("every other column", Box::new(stepped(&[4, 3], &[6, 2], 1))),
        ("a repeated row", Box::new(stepped(&[5, 4], &[0, 3], 3))),
        ("a repeated column", Box::new(stepped(&[6, 9], &[7, 0], 4))),
    ];
    for (name, layout) in &layouts {
        let (host, input) = (layout(&host)?, layout(&input)?);
        assert!(!input.layout().is_contiguous(), "{name}");
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let negated = input.apply(Neg).await?;
        assert_eq!(negated.start_offset(), 0, "{name}");
        assert_eq!(negated.shape(), host.shape(), "{name}");
        assert_eq!(
            bits(f32_values(&negated).await?),
            bits(f32_values(&host.apply(Neg).await?).await?),
            "Neg {name}"
        );
        // A parameter follows the axes in the packet.
        assert_eq!(
            bits(f32_values(&input.apply(UAdd(1.5f32)).await?).await?),
            bits(f32_values(&host.apply(UAdd(1.5f32)).await?).await?),
            "UAdd {name}"
        );
        // A zero's sign is the device's, so these compare values.
        assert_eq!(
            f32_values(&input.apply(Round(RoundMode::NearestAway)).await?).await?,
            f32_values(&host.apply(Round(RoundMode::NearestAway)).await?).await?,
            "Round {name}"
        );
    }
    assert_eq!(
        f32_values(&input).await?,
        values,
        "a unary operation changed its input's backing"
    );
    owner.synchronize().await?;
    Ok(())
}

/// A device copy of `values` and a fill with the last of them, read back and
/// compared through `bits`.
async fn fill_and_copy_match<T: TensorElement, B: PartialEq + std::fmt::Debug>(
    owner: &Device,
    values: &[T],
    bits: fn(T) -> B,
) -> Result<()> {
    let source = Tensor::from_slice(values, &[values.len()])?.to_device(owner).await?;
    let copy = TensorMut::copy(&source).await?;
    assert!(!copy.as_tensor().shares_storage(&source));
    let host = copy.as_tensor().to_device(&Device::Cpu).await?;
    let actual: Vec<B> = host.as_slice::<T>()?.iter().map(|&value| bits(value)).collect();
    let expected: Vec<B> = values.iter().map(|&value| bits(value)).collect();
    assert_eq!(actual, expected);
    let value = values[values.len() - 1];
    let filled = TensorMut::full(value, &[values.len()], owner).await?;
    let host = filled.as_tensor().to_device(&Device::Cpu).await?;
    let actual: Vec<B> = host.as_slice::<T>()?.iter().map(|&value| bits(value)).collect();
    assert!(actual.iter().all(|stored| *stored == bits(value)), "{actual:?}");
    Ok(())
}

/// Fills and copies of dense scalars of every width the data module's word
/// entries move, read back bit for bit. U24 has no word: its bytes are an
/// axis of a byte copy and its fill a copy of one broadcast value. The odd
/// lengths leave a partial last word.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_fill_and_copy_cover_every_word_width() -> Result<()> {
    let owner = device()?;
    fn same<T>(value: T) -> T {
        value
    }
    let bytes: Vec<i8> = (0..73).map(|at| (at * 7 - 128) as i8).collect();
    fill_and_copy_match(&owner, &bytes, same).await?;
    let shorts: Vec<i16> = (0..73).map(|at| (at * 811 - 30_000) as i16).collect();
    fill_and_copy_match(&owner, &shorts, same).await?;
    let words: Vec<i32> = (0..73).map(|at| at * 29_000_001 - 1_000_000_000).collect();
    fill_and_copy_match(&owner, &words, same).await?;
    let doubles: Vec<_> = (0..73).map(|at| f64::from_bits(0xfff8_1234_5678_0000 + at)).collect();
    fill_and_copy_match(&owner, &doubles, f64::to_bits).await?;
    let halves: Vec<F16> = (0..73).map(|at| F16::from_bits(0x3c00 + at * 257)).collect();
    fill_and_copy_match(&owner, &halves, F16::to_bits).await?;
    let brains: Vec<BF16> = (0..73).map(|at| BF16::from_bits(0x3c00 + at * 257)).collect();
    fill_and_copy_match(&owner, &brains, BF16::to_bits).await?;
    let triples: Vec<U24> = (0..73).map(|at| U24::new(at * 229_931)).collect();
    fill_and_copy_match(&owner, &triples, U24::get).await?;
    let nibbles: Vec<F4E2M1FN> = (0..73).map(F4E2M1FN::from_bits).collect();
    fill_and_copy_match(&owner, &nibbles, F4E2M1FN::to_bits).await?;
    let scales: Vec<F8E8M0FNU> = (0..73).map(|at| F8E8M0FNU::from_bits(at * 3)).collect();
    fill_and_copy_match(&owner, &scales, F8E8M0FNU::to_bits).await?;
    // Three bytes per value add an inner word axis beyond the four inline axes.
    let grid = Tensor::from_slice(&triples[..72], &[2, 2, 3, 6])?
        .to_device(&owner)
        .await?;
    let turned = TensorMut::copy(&grid.permute(&[3, 0, 2, 1])?).await?;
    let host = turned.as_tensor().to_device(&Device::Cpu).await?;
    let expected = Tensor::from_slice(&triples[..72], &[2, 2, 3, 6])?.permute(&[3, 0, 2, 1])?;
    let expected = TensorMut::copy(&expected).await?;
    let actual: Vec<u32> = host.as_slice::<U24>()?.iter().map(|value| value.get()).collect();
    let expected: Vec<u32> = expected
        .as_tensor()
        .as_slice::<U24>()?
        .iter()
        .map(|value| value.get())
        .collect();
    assert_eq!(actual, expected);
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_fill_runs_the_data_family_entry() -> Result<()> {
    let owner = device()?;
    for len in LENGTHS {
        let mut filled = TensorMut::full(1.5f32, &[len], &owner).await?;
        assert!(filled.as_tensor().device().same_device(&owner.as_ref()));
        assert_eq!(f32_values(filled.as_tensor()).await?, vec![1.5; len], "full len={len}");
        filled.fill(-2.25f32).await?;
        assert_eq!(
            f32_values(filled.as_tensor()).await?,
            vec![-2.25; len],
            "fill len={len}"
        );
        let words = TensorMut::full(0xa5a5_0001u32, &[len], &owner).await?;
        let words = words.as_tensor().to_device(&Device::Cpu).await?;
        assert_eq!(
            &*words.as_slice::<u32>()?,
            vec![0xa5a5_0001u32; len],
            "full U32 len={len}"
        );
    }
    // A dtype mismatch is refused before any launch.
    let mut filled = TensorMut::full(0f32, &[4], &owner).await?;
    let error = filled.fill(1u32).await.unwrap_err();
    assert!(
        matches!(error.downcast_ref::<TensorError>(), Some(TensorError::DType { .. })),
        "{error:#}"
    );
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_random_constructors_and_dropout_share_full_width_streams() -> Result<()> {
    use sha2::{
        Digest,
        Sha256,
    };

    let owner = device()?;
    let Device::Dynamic(dynamic) = &owner else {
        unreachable!()
    };
    let shaders = clumsy_kernels::catalogue::with_variant(&clumsy_kernels::DATA, dynamic.erased().backend(), |_, v| {
        v.and_then(clumsy_kernels::Variant::shaders)
    })
    .expect("embedded DATA shaders");
    eprintln!("WGPU_RNG data_spirv_sha256={:02x?}", &Sha256::digest(shaders.spirv)[..]);

    let seed = 0x1234_5678_9abc_def0;
    Rng::seed_thread_default(seed);
    let rng = Rng::thread_default();
    let cpu = Rng::new(seed);
    let shape = &[37, 7];
    let uniform = Rng::thread_default()
        .uniform(shape, DType::F32, &owner, 0., 1.)
        .await?
        .into_tensor();
    let host = cpu.uniform(shape, DType::F32, &Device::Cpu, 0., 1.).await?;
    assert!(uniform.device().same_device(&owner.as_ref()));
    assert_eq!(to_le_bytes(&uniform).await?, to_le_bytes(&host).await?);
    let normal = Rng::thread_default()
        .normal(shape, DType::BF16, &owner, 0., 1.)
        .await?
        .into_tensor();
    let reference = cpu.normal(shape, DType::BF16, &Device::Cpu, 0., 1.).await?;
    let actual = normal.to_device(&Device::Cpu).await?;
    for (&a, &b) in actual
        .as_slice::<BF16>()?
        .iter()
        .zip(reference.as_slice::<BF16>()?.iter())
    {
        assert!((a.to_f32() - b.to_f32()).abs() <= 0.03125);
    }
    assert_eq!(rng.position(), 2);

    // Logical order, including a partial Philox block at the end.
    let source = uniform.permute(&[1, 0])?;
    let (dropped, replay) = rng.clone().dropout(&source, 0.3).await?;
    assert_eq!(replay.stream(), 2);
    assert!(dropped.device().same_device(&owner.as_ref()));
    let expected = replay.apply(&host.permute(&[1, 0])?).await?;
    assert_eq!(to_le_bytes(&dropped).await?, to_le_bytes(&expected).await?);
    assert_eq!(
        to_le_bytes(&replay.apply(&source).await?).await?,
        to_le_bytes(&expected).await?
    );

    // Replay also accepts stream IDs above 32 bits. These contiguous views
    // start one element into the allocation and use the packed output path.
    let high = DropoutReplay::new(seed, (1 << 40) + 2, 256, 0.5)?;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let base = host.to_dtype(dtype).await?;
        let view = |x: &Tensor| x.view(DynLayout::contiguous(&[256])?, 1);
        let expected = high.apply(&view(&base)?).await?;
        let actual = high.apply(&view(&base.to_device(&owner).await?)?).await?;
        assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?, "{dtype:?}");
    }
    let special = Tensor::from_slice_on(&[f32::NAN, f32::INFINITY, -0.], &[3], &owner).await?;
    assert!(rng.dropout(&special, 0.).await?.0.shares_storage(&special));
    assert_eq!(to_le_bytes(&rng.dropout(&special, 1.).await?.0).await?, [0; 12]);
    let empty = rng.uniform(&[0, 3], DType::F32, &owner, 0., 1.).await?;
    assert!(rng.dropout(&empty, 0.3).await?.1.is_empty());
    let constant = rng.normal(&[3], DType::F32, &owner, 2., 0.).await?;
    assert_eq!(f32_values(&constant).await?, [2.; 3]);
    let tracked = replay.apply(&source.with_grad()?).await?;
    assert!(tracked.requires_grad());
    assert_eq!(to_le_bytes(&tracked.detach()).await?, to_le_bytes(&expected).await?);
    let features = clumsy_wgpu_backend::device_features(dynamic.erased()).unwrap();
    if !features.intersects(clumsy_wgpu_backend::OPTIONAL_SHADER_FEATURES) {
        // Even a published entry needs a runnable record. This includes
        // the reverse conversion for a tracked F32 -> BF16 cast.
        let wide = Tensor::from_slice_on(&[1f64; 3], &[3], &owner).await?;
        for error in [
            source
                .with_grad_dtype(DType::F64)?
                .to_dtype(DType::BF16)
                .await
                .unwrap_err(),
            rng.normal(&[3], DType::F64, &owner, 0., 1.).await.unwrap_err(),
            rng.dropout(&wide, 0.5).await.unwrap_err(),
            rng.dropout(&wide.with_grad()?, 0.5).await.unwrap_err(),
        ] {
            assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
        }
    }
    assert_eq!(rng.position(), 3);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_copy_runs_the_data_family_entries() -> Result<()> {
    let owner = device()?;
    for len in LENGTHS {
        let values: Vec<f32> = (0..len + 4).map(|at| at as f32 - 7.5).collect();
        let source = Tensor::from_slice(&values, &[values.len()])?
            .view(DynLayout::contiguous(&[len])?, 2)?
            .to_device(&owner)
            .await?;
        let copy = TensorMut::copy(&source).await?;
        assert!(copy.as_tensor().device().same_device(&owner.as_ref()));
        assert!(!copy.as_tensor().shares_storage(&source));
        assert_eq!(
            f32_values(copy.as_tensor()).await?,
            values[2..2 + len],
            "copy len={len}"
        );
    }
    // A strided source takes the entry with inline axes: every other column
    // of a 4x6 matrix, from its second value.
    let values: Vec<f32> = (0..24).map(|at| at as f32).collect();
    let dense = Tensor::from_slice_on(&values, &[4, 6], &owner).await?;
    let strided = dense.view(DynLayout::strided(&[4, 3], &[6, 2])?, 1)?;
    let expected: Vec<f32> = (0..4)
        .flat_map(|row| (0..3).map(move |column| (1 + row * 6 + column * 2) as f32))
        .collect();
    let packed = TensorMut::copy(&strided).await?;
    assert_eq!(f32_values(packed.as_tensor()).await?, expected);
    // A region that is not contiguous in its destination is written one
    // contiguous block at a time, and the values around it stay.
    let mut target = TensorMut::full(-1f32, &[4, 6], &owner).await?;
    target.set_region(&[0, 3], packed.as_tensor()).await?;
    let written: Vec<f32> = (0..4)
        .flat_map(|row| {
            let source = &expected;
            (0..6).map(move |column| if column < 3 { -1. } else { source[row * 3 + column - 3] })
        })
        .collect();
    assert_eq!(f32_values(target.as_tensor()).await?, written);
    // Row gathers, row writes and concatenation are copies into one output.
    let rows = shape::gather_rows(&dense, &[3, 0, 3]).await?;
    assert!(rows.device().same_device(&owner.as_ref()));
    let gathered: Vec<f32> = [3, 0, 3]
        .iter()
        .flat_map(|row| values[row * 6..row * 6 + 6].iter().copied())
        .collect();
    assert_eq!(f32_values(&rows).await?, gathered);
    let mut rewritten = TensorMut::full(0f32, &[4, 6], &owner).await?;
    rewritten.set_rows(&[2, 1, 0], &rows).await?;
    let mut expected_rows = vec![0f32; 24];
    for (source, row) in [2usize, 1, 0].into_iter().enumerate() {
        expected_rows[row * 6..row * 6 + 6].copy_from_slice(&gathered[source * 6..source * 6 + 6]);
    }
    assert_eq!(f32_values(rewritten.as_tensor()).await?, expected_rows);
    let joined = shape::cat(&[&dense, &rows], 0).await?;
    assert_eq!(joined.layout().dims().collect::<Vec<_>>(), [7, 6]);
    assert_eq!(f32_values(&joined).await?, [&values[..], &gathered[..]].concat());
    // Joining along the last axis packs through a strided copy.
    let beside = shape::cat(&[&dense, &dense], 1).await?;
    let doubled: Vec<f32> = values
        .chunks(6)
        .flat_map(|row| row.iter().chain(row).copied())
        .collect();
    assert_eq!(f32_values(&beside).await?, doubled);
    assert_eq!(f32_values(&dense).await?, values, "a copy changed its source");
    owner.synchronize().await?;
    Ok(())
}

fn log_shaders(owner: &Device, families: &[&'static str]) {
    use sha2::{
        Digest,
        Sha256,
    };
    let Device::Dynamic(dynamic) = owner else {
        unreachable!()
    };
    for &family in families {
        let module = Module::registered(family);
        let shaders = clumsy_kernels::catalogue::with_variant(&module, dynamic.erased().backend(), |_, v| {
            v.and_then(clumsy_kernels::Variant::shaders)
        })
        .expect("embedded shaders");
        eprintln!("WGPU {family} spirv_sha256={:02x?}", &Sha256::digest(shaders.spirv)[..]);
    }
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_wide_pointwise_packs_broadcast_views_on_device() -> Result<()> {
    use clumsy_compute::ops::{
        Fma,
        Policy,
    };
    use clumsy_tensor::operation;
    let owner = device()?;
    log_shaders(&owner, &["data", "unary", "binary", "ternary"]);
    // Seven axes that neither drop nor merge. Every source starts inside
    // its backing and the final two-value row broadcasts over six axes.
    let values: Vec<_> = (0..130).map(|x| x as f32 - 63.).collect();
    let host = Tensor::from_slice(&values, &[130])?;
    let run = async |base: &Tensor| -> Result<Vec<Vec<u8>>> {
        let wide = base
            .view(DynLayout::contiguous(&[2; 7])?, 1)?
            .permute(&[6, 5, 4, 3, 2, 1, 0])?;
        let row = base.view(DynLayout::contiguous(&[2])?, 63)?;
        let mask = wide.gt(&row).await?;
        let mut results = Vec::new();
        for result in [
            wide.copy().await?,
            wide.to_dtype(DType::BF16).await?,
            wide.apply(Neg).await?,
            wide.add(&row).await?,
            wide.maximum(&wide).await?,
            mask.where_cond(&wide, &row).await?,
            operation::invoke(Fma(Policy::Full), &[wide.clone(), row, wide]).await?,
        ] {
            assert!(result.device().same_device(&base.device()));
            assert!(result.layout().is_contiguous());
            assert!(result.layout().dims().eq([2; 7]));
            results.push(to_le_bytes(&result).await?);
        }
        Ok(results)
    };
    let expected = run(&host).await?;
    let got = run(&host.to_device(&owner).await?).await?;
    for (index, (actual, expected)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(actual, expected, "operation {index}");
    }
    let wide = host
        .to_device(&owner)
        .await?
        .view(DynLayout::contiguous(&[2; 7])?, 1)?
        .permute(&[6, 5, 4, 3, 2, 1, 0])?;
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("wide", &wide)?;
        wide.apply(Neg).await
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.trace.nodes[0].operation.kind, "clumsy.math.neg");
    assert_eq!(to_le_bytes(&captured.output).await?, expected[2]);
    assert!(
        clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("wide", &wide)?;
            wide.to_device(&Device::Cpu).await
        })
        .await
        .is_err()
    );
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn unsupported_wgpu_traversals_and_operations_return_capability_errors() -> Result<()> {
    let owner = device()?;
    let dense = Tensor::from_slice_on(&[1f32, 2., 3., 4., 5., 6.], &[2, 3], &owner).await?;
    type Decimal = clumsy_compute::BigDecimal<3>;
    let empty = Tensor::from_slice_on::<Decimal>(&[], &[0, 2, 2, 2, 2, 2, 2], &owner).await?;
    let copy = empty.copy().await?;
    assert_eq!(copy.dtype(), DType::DECIMAL128);
    assert!(copy.is_empty() && copy.device().same_device(&owner.as_ref()));
    let mask = Tensor::from_slice_on(&[1u8; 128], &[2; 7], &owner).await?;
    let scalar = Tensor::from_slice_on(&[Decimal::ONE], &[], &owner).await?;
    let oversized = scalar.broadcast_as(&[isize::MAX as usize / size_of::<Decimal>() + 1])?;
    assert_eq!(
        oversized.copy().await.unwrap_err().downcast_ref::<TensorError>(),
        Some(&TensorError::Layout(clumsy_tensor::LayoutError::ArithmeticOverflow))
    );
    // Seven stepped axes stay seven in any order: no one's extent is the
    // next one's stride.
    let stepped = Tensor::from_slice_on(&[0f32; 10_923], &[10_923], &owner)
        .await?
        .view(DynLayout::strided(&[2; 7], &[8192, 2048, 512, 128, 32, 8, 2])?, 0)?;
    for error in [
        mask.where_cond(&scalar, &scalar).await.unwrap_err(),
        // Full sums still carry at most six axes inline.
        stepped.sum(.., false).await.unwrap_err(),
        scalar.broadcast_as(&[4])?.softmax(-1).await.unwrap_err(),
    ] {
        assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    }
    // A published forward-only entry is not a derivative.
    let tracked = Tensor::from_slice_on(&[1f32, 2.], &[2], &owner).await?.with_grad()?;
    let error = tracked.apply(Log10).await.unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<TensorError>(),
            Some(TensorError::BackwardNotSupported { .. })
        ) || error.downcast_ref::<UnsupportedOperation>().is_some(),
        "{error:#}"
    );
    let erf = tracked.apply(Erf).await?;
    let error = backward(&erf, None, BackwardMode::Recorded).await.unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<TensorError>(),
            Some(TensorError::HigherOrderNotSupported { .. })
        ),
        "{error:#}"
    );
    let Device::Dynamic(dynamic) = &owner else {
        unreachable!()
    };
    if !clumsy_wgpu_backend::device_features(dynamic.erased())
        .unwrap()
        .intersects(clumsy_wgpu_backend::OPTIONAL_SHADER_FEATURES)
    {
        let wide = Tensor::from_slice_on(&[1f64, 2.], &[2], &owner).await?.with_grad()?;
        let error = wide.silu().await.unwrap_err();
        assert_eq!(
            error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
            "clumsy_silu_f64_backward"
        );
    }
    let narrow = Tensor::from_slice(&[1f32, 2.], &[2])?
        .to_dtype(DType::BF16)
        .await?
        .to_device(&owner)
        .await?
        .with_grad()?;
    {
        let _scope = clumsy_tensor::transfer::auto_transfer_scope(true);
        // No implicit transfer of a tracked operand, even when its shader
        // extent is too large. Refuse before packing this broadcast.
        let error = narrow.broadcast_as(&[1 << 30, 2])?.softmax(-1).await.unwrap_err();
        assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    }
    assert_eq!(f32_values(&dense).await?, [1., 2., 3., 4., 5., 6.]);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_byte_transfers_preserve_regions_reinterpret_views_and_cancellation() -> Result<()> {
    let owner = device()?;
    let bytes = Tensor::from_slice_on(&[9u8, 1, 2, 3, 4, 8, 7], &[7], &owner).await?;
    // SAFETY: the initialized interior U8 range contains every bit pattern.
    let region = unsafe { bytes.storage_region(1..5, StorageFormat::Dense(DType::U8), &[4])? };
    drop(bytes);
    assert_eq!(region.to_device(&Device::Cpu).await?.as_slice::<u8>()?, [1, 2, 3, 4]);
    let bits: Vec<u8> = [99f32, 1., 2., 3.].into_iter().flat_map(f32::to_ne_bytes).collect();
    let view = from_slice_aligned(&bits, &[bits.len()], 64)?
        .reinterpret(DType::F32)?
        .view(DynLayout::contiguous(&[3])?, 1)?;
    let moved = view.to_device(&owner).await?;
    assert_eq!(moved.storage().format(), StorageFormat::Dense(DType::U8));
    assert_eq!(moved.start_offset(), 1);
    assert_eq!(f32_values(&moved).await?, [1., 2., 3.]);
    let empty = Tensor::from_slice_on::<u8>(&[], &[0], &owner).await?;
    assert!(empty.to_device(&Device::Cpu).await?.is_empty());

    let payload: Vec<u8> = (0..65_537)
        .map(|at| (at as u8).wrapping_mul(73).wrapping_add(19))
        .collect();
    let mut source = TensorMut::from_slice_on(&payload, &[payload.len()], &owner).await?;
    let alias = source.to_tensor();
    let mut pending = Box::pin(alias.to_device(&Device::Cpu));
    match pending.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Pending => {
            let error = source.set_slice(&payload).await.unwrap_err();
            assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
            drop(pending);
            source.set_slice(&payload).await?;
            eprintln!("WGPU_READBACK_CANCELLED_WHILE_PENDING");
        }
        Poll::Ready(result) => {
            assert_eq!(result?.as_slice::<u8>()?, payload);
            eprintln!("WGPU_READBACK_COMPLETED_BEFORE_CANCELLATION");
        }
    }
    assert_eq!(alias.to_device(&Device::Cpu).await?.as_slice::<u8>()?, payload);
    owner.synchronize().await?;
    Ok(())
}

/// Binds the data family's copy packets the way any owner's launch does, and
/// records what it was bound to.
struct CopyWork {
    count: usize,
    output_origin: usize,
    bindings: Cell<usize>,
    initialized: Cell<bool>,
}
impl CopyWork {
    fn new(count: usize, output_origin: usize) -> Self {
        Self {
            count,
            output_origin,
            bindings: Cell::new(0),
            initialized: Cell::new(false),
        }
    }
    /// The source at its logical origin and the output `output_origin` bytes in.
    fn operands(
        &self,
        inputs: &[Input<'_>],
        outputs: &[Output<'_>],
        scratch: &[Scratch],
    ) -> Result<(*const u8, *mut u8)> {
        assert_eq!(inputs.len(), 1);
        assert_eq!(outputs.len(), 1);
        assert!(scratch.is_empty());
        assert_eq!(inputs[0].dtype(), DType::U8);
        assert_eq!(outputs[0].dtype(), DType::U8);
        self.bindings.set(self.bindings.get() + 1);
        self.initialized.set(outputs[0].is_initialized());
        Ok((
            inputs[0].dense()?,
            outputs[0].dense::<u8>()?.wrapping_add(self.output_origin),
        ))
    }
    fn bytes(&self, inputs: &[Input<'_>], outputs: &[Output<'_>], scratch: &[Scratch]) -> Result<CopyArgs<u8>> {
        let (source, output) = self.operands(inputs, outputs, scratch)?;
        Ok(CopyArgs::new(source, output, self.count))
    }
    fn stride2(
        &self,
        inputs: &[Input<'_>],
        outputs: &[Output<'_>],
        scratch: &[Scratch],
    ) -> Result<CopyArgs<u8, Axes<2, 4>>> {
        let len = u32::try_from(self.count)?;
        Ok(self
            .bytes(inputs, outputs, scratch)?
            .with_inline(Axes::<2, 4>::inline(&[len], [&[2]], Dividers::None)))
    }
    /// A U32 view two bytes past a word boundary has no shader form.
    fn misaligned_words(
        &self,
        inputs: &[Input<'_>],
        outputs: &[Output<'_>],
        scratch: &[Scratch],
    ) -> Result<CopyArgs<u32>> {
        let (source, output) = self.operands(inputs, outputs, scratch)?;
        Ok(CopyArgs::new(source.wrapping_add(2).cast(), output.cast(), self.count))
    }
}

#[derive(Clone, Copy)]
enum CopyEntry {
    Bytes,
    Stride2,
}
impl CopyEntry {
    fn source_bytes(self, count: usize) -> usize {
        match self {
            Self::Bytes => count,
            Self::Stride2 => count.saturating_sub(1) * 2 + usize::from(count != 0),
        }
    }
    fn expected(self, input: &[u8], count: usize) -> Vec<u8> {
        match self {
            Self::Bytes => input[..count].to_vec(),
            Self::Stride2 => (0..count).map(|at| input[at * 2]).collect(),
        }
    }
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_refuses_packets_its_entries_cannot_represent() -> Result<()> {
    let owner = device()?;
    let module = Module::registered("data");
    let entry = clumsy_copy_u32::TYPED;
    let kernel = Kernel::new(&owner, &module, &entry);
    let count = 8;
    let source: Vec<u8> = (0..count * 4 + 2).map(|at| at as u8).collect();
    let input = Tensor::from_slice_on(&source, &[source.len()], &owner).await?;
    let initial = vec![0xa5u8; count * 4];
    let mut output = TensorMut::from_slice_on(&initial, &[initial.len()], &owner).await?;
    let work = CopyWork::new(count, 0);
    // SAFETY: both views hold the complete span. The entry would return
    // without running on the misaligned source view, so the provider refuses
    // the launch before any access.
    let error = unsafe {
        kernel
            .write_into(&[&input], &mut [&mut output], &[], &(), |inputs, outputs, scratch| {
                work.misaligned_words(inputs, outputs, scratch)
            })
            .await
    }
    .unwrap_err();
    assert!(format!("{error:#}").contains("cannot take this packet"), "{error:#}");
    assert_eq!(work.bindings.get(), 1);
    assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<u8>()?, initial);
    owner.synchronize().await?;
    Ok(())
}

/// Copy between byte origins of every residue, with guard bytes on both sides.
async fn copies_preserve_origins<A>(
    owner: &Device,
    kind: CopyEntry,
    entry: TypedKernel<A>,
    bind: impl Fn(&CopyWork, &[Input<'_>], &[Output<'_>], &[Scratch]) -> Result<A>,
) -> Result<()> {
    let module = Module::registered("data");
    let kernel = Kernel::new(owner, &module, &entry);
    let cases = (0..4)
        .flat_map(|input| (0..4).map(move |output| (73, input, output)))
        .chain([0, 1, 17, 257].map(|count| (count, 1, 3)));
    for (count, input_residue, output_residue) in cases {
        let input_origin = 8 + input_residue;
        let output_origin = 12 + output_residue;
        let span = kind.source_bytes(count);
        let source: Vec<u8> = (0..input_origin + span + 10)
            .map(|at| (at as u8).wrapping_mul(73).wrapping_add(19))
            .collect();
        let root = Tensor::from_slice_on(&source, &[source.len()], owner).await?;
        // SAFETY: every byte of this U8 range is initialized. The retained
        // logical origin of one is separate from the physical region origin.
        let region = unsafe {
            root.storage_region(
                input_origin..input_origin + span + 2,
                StorageFormat::Dense(DType::U8),
                &[span + 2],
            )?
        };
        let input = region.view(DynLayout::contiguous(&[span])?, 1)?;
        drop(region);
        let initial = vec![0xa5u8; output_origin + count + 9];
        let mut expected = initial.clone();
        expected[output_origin..output_origin + count]
            .copy_from_slice(&kind.expected(&source[input_origin + 1..], count));
        let mut output = TensorMut::from_slice_on(&initial, &[initial.len()], owner).await?;
        let work = CopyWork::new(count, output_origin);
        // SAFETY: the initialized output includes the complete bounded
        // payload and guard bytes. Source/destination physical words are
        // disjoint; the packet selects the tested entry's exact byte span.
        let written = unsafe {
            kernel
                .write_into(&[&input], &mut [&mut output], &[], &(), |inputs, outputs, scratch| {
                    bind(&work, inputs, outputs, scratch)
                })
                .await
        };
        assert_eq!(work.bindings.get(), 1);
        assert!(work.initialized.get());
        if count == 0 {
            // As on every owner, a packet with no work cannot serve a nonempty destination.
            let error = written.unwrap_err();
            assert!(format!("{error:#}").contains("skipped initialization"), "{error:#}");
        } else {
            written?;
        }
        assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<u8>()?, expected);
        assert_eq!(root.to_device(&Device::Cpu).await?.as_slice::<u8>()?, source);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_byte_kernels_preserve_physical_origins_and_guard_bytes() -> Result<()> {
    let owner = device()?;
    copies_preserve_origins(&owner, CopyEntry::Bytes, clumsy_copy_u8::TYPED, CopyWork::bytes).await?;
    copies_preserve_origins(
        &owner,
        CopyEntry::Stride2,
        clumsy_copy_u8_inline::TYPED,
        CopyWork::stride2,
    )
    .await?;
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_kernel_allocation_and_prepared_replay_retain_guards_and_queued_resources() -> Result<()> {
    let owner = device()?;
    let module = Module::registered("data");
    let entry = clumsy_copy_u8_inline::TYPED;
    let kernel = Kernel::new(&owner, &module, &entry);
    let source: Vec<u8> = (0..514).map(|at| (at as u8).wrapping_mul(17)).collect();
    let input = Tensor::from_slice_on(&source, &[source.len()], &owner).await?;
    let work = CopyWork::new(257, 0);
    // SAFETY: the stride-two source has every selected initialized byte and the
    // entry completely initializes the fresh 257-byte output. Backend-owned
    // allocation padding satisfies its masked-word access contract.
    let [allocated] = unsafe {
        kernel
            .allocate(
                &[&input],
                [ValueSpec::dense::<u8>(&[257], owner.clone())?],
                &[],
                &(),
                |inputs, outputs, scratch| work.stride2(inputs, outputs, scratch),
            )
            .await?
    };
    assert_eq!(work.bindings.get(), 1);
    assert!(!work.initialized.get());
    assert_eq!(
        allocated.to_device(&Device::Cpu).await?.as_slice::<u8>()?,
        CopyEntry::Stride2.expected(&source, 257)
    );

    let expected: Vec<u8> = (0..73 * 4 + 1)
        .map(|at| (at as u8).wrapping_mul(19).wrapping_add(7))
        .collect();
    let queued_output = {
        let mut source = TensorMut::from_slice_on(&expected, &[expected.len()], &owner).await?;
        let input = source.to_tensor();
        let initial = vec![0u8; expected.len()];
        let mut destination = TensorMut::from_slice_on(&initial, &[initial.len()], &owner).await?;
        let output = destination.to_tensor();
        let entry = clumsy_copy_u8::TYPED;
        let kernel = Kernel::new(&owner, &module, &entry);
        let work = CopyWork::new(expected.len(), 0);
        let mut outputs = [&mut destination];
        // SAFETY: the input is fully initialized and read leased; the complete
        // independent output is exclusively writable through each replay.
        let mut prepared = unsafe {
            kernel
                .prepare_into(&[&input], &mut outputs, &[], &(), |inputs, outputs, scratch| {
                    work.bytes(inputs, outputs, scratch)
                })
                .await?
        };
        assert_eq!(work.bindings.get(), 1);
        assert!(work.initialized.get());
        let error = source.set_slice(&expected).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
        let error = output.to_device(&Device::Cpu).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
        let ids = Tensor::from_slice_on(&[0u32], &[1], &owner).await?;
        let error = output.index_select(&ids, 0).await.unwrap_err();
        assert_eq!(error.downcast_ref::<TensorError>(), Some(&TensorError::StorageBorrow));
        #[cfg(feature = "fastrace")]
        let before = clumsy_kernels::profiling::discovery_counters();
        prepared.run()?;
        prepared.run()?;
        assert_eq!(work.bindings.get(), 1);
        #[cfg(feature = "fastrace")]
        assert_eq!(clumsy_kernels::profiling::discovery_counters(), before);
        drop(prepared);
        // No synchronization/readback precedes releasing the input wrappers and
        // retained command. The provider must keep already queued resources live.
        output
    };
    assert_eq!(queued_output.to_device(&Device::Cpu).await?.as_slice::<u8>()?, expected);
    owner.synchronize().await?;
    Ok(())
}

/// Codes of a sixteen-bit float format: the listed ones, then a fixed
/// pseudo-random fill.
fn narrow_codes(special: &[u16]) -> Vec<u16> {
    let mut state = 0x2545_f491u32;
    special
        .iter()
        .copied()
        .chain(std::iter::repeat_with(move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) as u16
        }))
        .take(192)
        .collect()
}

/// A sixteen-bit float format as the CPU converts it. `settled` says whether
/// the device's result for an F32 value is established at all.
struct Narrow<T> {
    codes: Vec<u16>,
    from_bits: fn(u16) -> T,
    widen: fn(T) -> f32,
    narrow: fn(f32) -> T,
    to_bits: fn(T) -> u16,
    settled: fn(f32) -> bool,
}

/// Every pair of the format's codes through one binary entry, against
/// `expected` on the pair's F32 values. A NaN is compared as a NaN, not by its bits.
async fn narrow_pairs_match<T: TensorElement, P: Copy>(
    owner: &Device,
    entry: TypedKernel<BinaryArgs<T, T, P>, MapWork>,
    parameter: P,
    format: &Narrow<T>,
    expected: fn(f32, f32) -> f32,
) -> Result<()> {
    let module = Module::registered("binary");
    let kernel = Kernel::new(owner, &module, &entry);
    let codes = &format.codes;
    let pairs = codes.len() * codes.len();
    let lhs: Vec<T> = codes
        .iter()
        .flat_map(|&a| codes.iter().map(move |_| (format.from_bits)(a)))
        .collect();
    let rhs: Vec<T> = codes
        .iter()
        .flat_map(|_| codes.iter().map(|&b| (format.from_bits)(b)))
        .collect();
    let left = Tensor::from_slice_on(&lhs, &[pairs], owner).await?;
    let right = Tensor::from_slice_on(&rhs, &[pairs], owner).await?;
    let mut output = TensorMut::from_slice_on(&vec![(format.from_bits)(0x5a5a); pairs], &[pairs], owner).await?;
    // SAFETY: both inputs hold `pairs` initialized elements and the entry
    // writes exactly the `pairs` elements of the separate output.
    unsafe {
        kernel
            .write_into(
                &[&left, &right],
                &mut [&mut output],
                &[],
                &MapWork::scalar(pairs as u64),
                |inputs, outputs, _| {
                    Ok(
                        BinaryArgs::new(inputs[0].dense()?, inputs[1].dense()?, outputs[0].dense::<T>()?, pairs)
                            .with_parameter(parameter),
                    )
                },
            )
            .await?;
    }
    let output = output.to_device(&Device::Cpu).await?;
    let mut checked = 0;
    for (index, &got) in output.as_slice::<T>()?.iter().enumerate() {
        let (a, b) = ((format.widen)(lhs[index]), (format.widen)(rhs[index]));
        let exact = expected(a, b);
        if !((format.settled)(a) && (format.settled)(b) && (format.settled)(exact)) {
            continue;
        }
        checked += 1;
        let got = (format.to_bits)(got);
        if exact.is_nan() {
            assert!(
                (format.widen)((format.from_bits)(got)).is_nan(),
                "{} of {a:e} and {b:e}: {got:#06x}",
                entry.name()
            );
        } else {
            assert_eq!(
                got,
                (format.to_bits)((format.narrow)(exact)),
                "{} of {a:e} ({:#06x}) and {b:e} ({:#06x})",
                entry.name(),
                (format.to_bits)(lhs[index]),
                (format.to_bits)(rhs[index])
            );
        }
    }
    assert!(
        checked > pairs / 2,
        "{} checked only {checked} of {pairs} pairs",
        entry.name()
    );
    Ok(())
}

/// A shader converts F16 and BF16 through the codec's U32 forms and computes
/// in F32. On a device whose F32 addition, subtraction and multiplication
/// round to nearest, ties to even, and keep signed zeros, infinities and
/// NaNs, every result that is not a NaN is the CPU's bit for bit, and a NaN
/// is a NaN: this covers the rounding of the
/// narrowing, ties included, and its overflow to infinity. A device's F32
/// subnormals are not established, which excludes the BF16 pairs that meet one.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_narrow_float_arithmetic_rounds_as_the_cpu_does() -> Result<()> {
    use clumsy_compute::ops::{
        Add,
        Mul,
        Sub,
    };
    use clumsy_kernels::binary::exports::{
        clumsy_add_bf16_contiguous,
        clumsy_add_f16_contiguous,
        clumsy_mul_bf16_contiguous,
        clumsy_mul_f16_contiguous,
        clumsy_sub_bf16_contiguous,
        clumsy_sub_f16_contiguous,
    };
    let owner = device()?;
    // Zeros, the subnormal range's ends, one and its neighbours, the largest
    // finite value, infinities and NaNs, of both signs.
    let half = Narrow {
        codes: narrow_codes(&[
            0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x0401, 0x3bff, 0x3c00, 0x3c01, 0xbc00, 0x3c03, 0x3e00,
            0x4000, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x3555, 0x0155, 0x7800, 0x0c00,
        ]),
        from_bits: F16::from_bits,
        widen: F16::to_f32,
        narrow: F16::from_f32,
        to_bits: F16::to_bits,
        settled: |_| true,
    };
    narrow_pairs_match(&owner, clumsy_add_f16_contiguous::TYPED, Add, &half, |a, b| a + b).await?;
    narrow_pairs_match(&owner, clumsy_sub_f16_contiguous::TYPED, Sub, &half, |a, b| a - b).await?;
    narrow_pairs_match(&owner, clumsy_mul_f16_contiguous::TYPED, Mul, &half, |a, b| a * b).await?;
    let brain = Narrow {
        codes: narrow_codes(&[
            0x0000, 0x8000, 0x0080, 0x8080, 0x0081, 0x3f7f, 0x3f80, 0x3f81, 0xbf80, 0x3f83, 0x3fc0, 0x4000, 0x7f7f,
            0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc1, 0x3eab, 0x1f80, 0x5f80, 0x7f00, 0x0100, 0x6f55, 0x7b00,
        ]),
        from_bits: BF16::from_bits,
        widen: BF16::to_f32,
        narrow: BF16::from_f32,
        to_bits: BF16::to_bits,
        settled: |value| value == 0.0 || !value.is_subnormal(),
    };
    narrow_pairs_match(&owner, clumsy_add_bf16_contiguous::TYPED, Add, &brain, |a, b| a + b).await?;
    narrow_pairs_match(&owner, clumsy_sub_bf16_contiguous::TYPED, Sub, &brain, |a, b| a - b).await?;
    narrow_pairs_match(&owner, clumsy_mul_bf16_contiguous::TYPED, Mul, &brain, |a, b| a * b).await?;
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_fp8_encodes_and_decodes_on_owner() -> Result<()> {
    use clumsy_compute::encoding::{
        BlockError,
        ScaledF8E4M3FN,
        ScaledF8E5M2,
    };
    use clumsy_tensor::Fp8Scale;
    use sha2::{
        Digest,
        Sha256,
    };

    let owner = device()?;
    let Device::Dynamic(device) = &owner else {
        unreachable!()
    };
    let shaders =
        clumsy_kernels::catalogue::with_variant(&clumsy_kernels::DATA, device.erased().backend(), |_, variant| {
            variant.and_then(clumsy_kernels::Variant::shaders)
        })
        .expect("embedded data shaders");
    eprintln!("WGPU_FP8 data_spirv_sha256={:02x?}", &Sha256::digest(shaders.spirv)[..]);

    async fn compare(cpu: Tensor, gpu: Tensor, owner: &Device) -> Result<()> {
        assert!(gpu.device().same_device(&owner.as_ref()));
        assert_eq!(gpu.format(), cpu.format());
        assert_eq!(gpu.dtype(), cpu.dtype());
        assert_eq!(gpu.shape(), cpu.shape());
        assert!(gpu.storage().alignment() >= gpu.format().storage_alignment());
        assert_eq!(
            clumsy_tensor::quantized::encoded_bytes(&gpu).await?,
            clumsy_tensor::quantized::encoded_bytes(&cpu).await?
        );
        let cpu = cpu.permute(&[1, 0])?;
        let gpu = gpu.permute(&[1, 0])?;
        for (decoded, expected) in [
            (
                clumsy_tensor::quantized::dequantize::<f32>(&gpu).await?,
                clumsy_tensor::quantized::dequantize::<f32>(&cpu).await?,
            ),
            (
                clumsy_tensor::quantized::dequantize::<F16>(&gpu).await?,
                clumsy_tensor::quantized::dequantize::<F16>(&cpu).await?,
            ),
            (
                clumsy_tensor::quantized::dequantize::<BF16>(&gpu).await?,
                clumsy_tensor::quantized::dequantize::<BF16>(&cpu).await?,
            ),
        ] {
            assert!(decoded.device().same_device(&owner.as_ref()));
            assert_eq!(to_le_bytes(&decoded).await?, to_le_bytes(&expected).await?);
        }
        Ok(())
    }

    let mut values = (0..3 * 133).map(|i| ((i * 71) % 257) as f32 - 128.).collect::<Vec<_>>();
    values[1..6].copy_from_slice(&[-0., 0., 1.0625, -1.1875, 448.]);
    values[134..263].fill(0.);
    let host = Tensor::from_slice(&values, &[3, 133])?;
    for dtype in [DType::F32, DType::BF16, DType::F16] {
        let cpu = host.to_dtype(dtype).await?.narrow(1, 1, 129)?;
        let gpu = cpu.to_device(&owner).await?;
        for scale in [Fp8Scale::Value(0.25), Fp8Scale::AbsMax] {
            eprintln!("WGPU_FP8 {dtype:?} {scale:?}");
            compare(
                clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&cpu, scale).await?,
                clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&gpu, scale).await?,
                &owner,
            )
            .await?;
            compare(
                clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&cpu, scale).await?,
                clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&gpu, scale).await?,
                &owner,
            )
            .await?;
        }
        eprintln!("WGPU_FP8 {dtype:?} grid");
        compare(
            clumsy_tensor::quantized::quantize_fp8_blockwise(&cpu).await?,
            clumsy_tensor::quantized::quantize_fp8_blockwise(&gpu).await?,
            &owner,
        )
        .await?;
        compare(
            clumsy_tensor::quantized::quantize_fp8_groupwise(&cpu).await?,
            clumsy_tensor::quantized::quantize_fp8_groupwise(&gpu).await?,
            &owner,
        )
        .await?;
        compare(
            clumsy_tensor::quantized::quantize_fp8_rowwise(&cpu).await?,
            clumsy_tensor::quantized::quantize_fp8_rowwise(&gpu).await?,
            &owner,
        )
        .await?;
    }
    // The first peak distinguishes F32 division from a rounded reciprocal;
    // the second needs a subnormal decode scale and overflows the weight multiplier.
    for peak in [36f32, 1e-37] {
        let cpu = Tensor::from_slice(&[peak, -peak / 2., -0.], &[1, 3])?;
        let gpu = cpu.to_device(&owner).await?;
        for scale in [Fp8Scale::Value(peak / 448.), Fp8Scale::AbsMax] {
            eprintln!("WGPU_FP8 peak={peak:e} {scale:?}");
            compare(
                clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&cpu, scale).await?,
                clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&gpu, scale).await?,
                &owner,
            )
            .await?;
        }
        eprintln!("WGPU_FP8 peak={peak:e} blockwise");
        compare(
            clumsy_tensor::quantized::quantize_fp8_blockwise(&cpu).await?,
            clumsy_tensor::quantized::quantize_fp8_blockwise(&gpu).await?,
            &owner,
        )
        .await?;
    }
    let empty = Tensor::from_slice_on::<f32>(&[], &[2, 0], &owner).await?;
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&clumsy_tensor::quantized::quantize_fp8_rowwise(&empty).await?)
            .await?
            .len(),
        32
    );
    let header = clumsy_tensor::quantized::encoded_bytes(
        &clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&empty, Fp8Scale::AbsMax).await?,
    )
    .await?;
    assert_eq!(&header[..4], &1f32.to_le_bytes());
    for invalid in [f32::NAN, f32::INFINITY] {
        let bad = Tensor::from_slice_on(&[0., 1., invalid], &[1, 3], &owner).await?;
        for error in [
            clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&bad, Fp8Scale::AbsMax)
                .await
                .unwrap_err(),
            clumsy_tensor::quantized::quantize_with::<ScaledF8E5M2>(&bad, Fp8Scale::Value(1.))
                .await
                .unwrap_err(),
            clumsy_tensor::quantized::quantize_fp8_blockwise(&bad)
                .await
                .unwrap_err(),
        ] {
            assert!(
                matches!(error.downcast_ref::<BlockError>(), Some(BlockError::NonFinite)),
                "{error:#}"
            );
        }
    }
    let tracked = Tensor::from_slice_on(&[3f32, 2., 1.], &[1, 3], &owner)
        .await?
        .with_grad()?;
    let encoded = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(&tracked, Fp8Scale::AbsMax).await?;
    let seed = Tensor::from_slice_on(&[1f32, 2., 3.], &[1, 3], &owner).await?;
    let gradients = backward(&encoded, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(f32_values(gradients.get(&tracked)?.unwrap()).await?, [1., 2., 3.]);
    assert!(
        clumsy_tensor::capture::with_capture(async {
            clumsy_tensor::capture::input("source", &tracked)?;
            clumsy_tensor::quantized::quantize_fp8_groupwise(&tracked).await
        })
        .await
        .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_fp8_import_preserves_codes_and_strided_scales() -> Result<()> {
    use clumsy_tensor::F8E4M3FN;
    let owner = device()?;
    let codes = (0..=255).map(F8E4M3FN::from_bits).collect::<Vec<_>>();
    let codes = Tensor::from_slice_on(&codes, &[1, 256], &owner).await?;
    let grid = Tensor::from_slice_on(&[0.5f32, 0., 2., 0.], &[2, 2], &owner)
        .await?
        .permute(&[1, 0])?
        .narrow(0, 0, 1)?;
    let imported = clumsy_tensor::quantized::with_fp8_block_scales(&codes, &grid).await?;
    assert_eq!(
        clumsy_tensor::quantized::fp8_block_parts(&imported).await?,
        ((0..=255).collect(), vec![0.5, 2.])
    );
    let scaled = clumsy_tensor::quantized::with_fp8_scale(&codes.reshape(&[2, 128])?.narrow(1, 1, 7)?, 0.5).await?;
    assert_eq!(
        &clumsy_tensor::quantized::encoded_bytes(&scaled).await?[16..],
        &[1, 2, 3, 4, 5, 6, 7, 129, 130, 131, 132, 133, 134, 135]
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_grouped_causal_conv1d_preserves_bf16_views() -> Result<()> {
    use clumsy_tensor::operation::spatial::conv1d;
    use clumsy_tensor::{
        Conv1dConfig,
        Conv1dPadding,
    };

    let owner = device()?;
    log_shaders(&owner, &["conv"]);
    let values = (0..18).map(|i| BF16::from_f32(i as f32 - 8.)).collect::<Vec<_>>();
    let input = Tensor::from_slice(&values, &[1, 6, 3])?
        .narrow(1, 1, 5)?
        .permute(&[0, 2, 1])?;
    let weight = Tensor::from_slice(&values[1..13], &[3, 1, 4])?;
    let config = Conv1dConfig {
        groups: 3,
        padding: Conv1dPadding::Causal,
        ..Default::default()
    };
    let expected = conv1d(&input, &weight, config).await?;
    let input = input.to_device(&owner).await?;
    let weight = weight.to_device(&owner).await?;
    assert_eq!(input.start_offset(), 3);
    assert!(!input.layout().is_contiguous());
    let result = conv1d(&input, &weight, config).await?;
    assert!(result.device().same_device(&owner.as_ref()));
    assert_eq!(result.shape(), expected.shape());
    assert_eq!(to_le_bytes(&result).await?, to_le_bytes(&expected).await?);
    let tracked = conv1d(&input.with_grad()?, &weight, config).await?;
    assert_eq!(tracked.gradient_spec().unwrap().dtype(), DType::F32);
    assert_eq!(to_le_bytes(&tracked).await?, to_le_bytes(&expected).await?);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_unit_lower_solve_on_owner() -> Result<()> {
    use clumsy_tensor::operation::linalg::solve_lower_unit;

    let owner = device()?;
    log_shaders(&owner, &["nn"]);
    let rows = (0..33 * 64).map(|i| (i % 11) as f32 - 5.).collect::<Vec<_>>();

    // Cross the fine band's eight-column boundary and the local row limit.
    for (n, k) in [(64, 11), (257, 2)] {
        let mut lower = vec![0f32; 2 * n * n];
        for row in 1..n {
            lower[row * n + row - 1] = 1.;
            lower[n * n + row * n + row - 1] = -1.;
        }
        let a = Tensor::from_slice(&lower, &[2, n, n])?;
        let b = Tensor::from_slice(&rows[..2 * n * k], &[2, n, k])?;
        let expected = solve_lower_unit(&a, &b).await?;
        let a = a.to_device(&owner).await?;
        let b = b.to_device(&owner).await?;
        let x = solve_lower_unit(&a, &b).await?;
        assert!(x.device().same_device(&owner.as_ref()));
        assert_eq!(f32_values(&x).await?, f32_values(&expected).await?);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_extrema_follow_physical_strides_and_return_logical_indices() -> Result<()> {
    let owner = device()?;
    log_shaders(&owner, &["reduce", "binary", "data"]);
    let scores = [0., 4., 4., 2., 3., f32::NAN, 5., f32::NAN].map(BF16::from_f32);
    let scores = Tensor::from_slice_on(&scores, &[2, 4], &owner).await?;
    let winners = reduction::extreme_index_on_owner(&scores, 1, reduction::Extremum::Max, true).await?;
    assert!(winners.device().same_device(&owner.as_ref()));
    assert_eq!(winners.to_device(&Device::Cpu).await?.as_slice::<u32>()?, [1, 1]);
    let data: Vec<_> = (0..200_007).map(|i| ((i * 179) % 200_009) as f32 - 100_000.).collect();
    let host = Tensor::from_slice(&data, &[data.len()])?;
    let moved = host.to_device(&owner).await?;
    for (dims, strides, axis) in [
        (&[200_003usize][..], &[1usize][..], 0),
        (&[11, 135], &[139, 1], 1),
        (&[11, 135], &[1, 11], 1),
        (&[3, 7, 32], &[0, 33, 1], 1),
        (&[2; 7], &[8192, 2048, 512, 128, 32, 8, 2], 0),
    ] {
        let layout = DynLayout::strided(dims, strides)?;
        let cpu = host.view(layout.clone(), 3)?;
        let gpu = moved.view(layout, 3)?;
        for (actual, expected) in [
            (gpu.max(.., false).await?, cpu.max(.., false).await?),
            (gpu.min(axis, false).await?, cpu.min(axis, false).await?),
            (gpu.max(axis, true).await?, cpu.max(axis, true).await?),
            (gpu.argmin(axis).await?, cpu.argmin(axis).await?),
            (gpu.argmax(axis).await?, cpu.argmax(axis).await?),
        ] {
            assert!(actual.device().same_device(&owner.as_ref()));
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(actual.dtype(), expected.dtype());
            assert_eq!(to_le_bytes(&actual).await?, to_le_bytes(&expected).await?, "{dims:?}");
        }
    }
    let narrow = Tensor::from_slice_on(&[BF16::from_f32(3.), BF16::from_f32(-2.)], &[1, 2], &owner).await?;
    for (index, expected) in [(narrow.argmax(1).await?, 0u32), (narrow.argmin(1).await?, 1)] {
        assert_eq!(index.to_device(&Device::Cpu).await?.as_slice::<u32>()?, [expected]);
    }
    let empty = Tensor::from_slice_on::<f32>(&[], &[2, 0], &owner).await?;
    assert_eq!(f32_values(&empty.min(1, false).await?).await?, [f32::INFINITY; 2]);
    assert_eq!(f32_values(&empty.max(1, false).await?).await?, [f32::NEG_INFINITY; 2]);
    assert_eq!(
        empty
            .argmin(1)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?,
        [0; 2]
    );
    let scalar = Tensor::from_slice_on(&[3f32], &[], &owner).await?;
    assert_eq!(f32_values(&scalar.max(.., false).await?).await?, [3.]);
    let nan = Tensor::from_slice_on(&[1., f32::NAN, 2.], &[3], &owner).await?;
    assert!(f32_values(&nan.max(.., false).await?).await?[0].is_nan());
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("source", &moved)?;
        moved.max(.., false).await
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.trace.nodes[0].operation.kind, "clumsy.view.max_to");
    let x = Tensor::from_slice_on(&[0f32, 1., -2., 3., 3., 3., -2.], &[7], &owner)
        .await?
        .view(DynLayout::strided(&[2, 3], &[1, 2])?, 1)?
        .with_grad()?;
    assert!(!x.argmax(1).await?.requires_grad());
    let seed = Tensor::from_slice_on(&[4f32, -8.], &[2], &owner).await?;
    for (value, expected) in [
        (x.min(1, false).await?, [4., 0., 0., -4., 0., -4.]),
        (x.max(1, false).await?, [0., 2., 2., 0., -8., 0.]),
    ] {
        let grads = backward(&value, Some(&seed), BackwardMode::Detached).await?;
        let dx = grads.get(&x)?.unwrap();
        assert!(dx.device().same_device(&owner.as_ref()));
        assert_eq!(dx.shape(), x.shape());
        assert_eq!(f32_values(dx).await?, expected);
    }
    let nan = nan.with_grad()?;
    let grads = backward(&nan.max(.., false).await?, None, BackwardMode::Detached).await?;
    assert!(f32_values(grads.get(&nan)?.unwrap()).await?.iter().all(|x| x.is_nan()));
    let empty = empty.with_grad()?;
    let grads = backward(&empty.min(1, false).await?, None, BackwardMode::Detached).await?;
    assert_eq!(grads.get(&empty)?.unwrap().shape(), [2, 0]);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_axis_reductions_and_broadcasts_accumulate_gradients() -> Result<()> {
    let owner = device()?;
    log_shaders(&owner, &["reduce", "unary", "binary", "data"]);
    let x = Tensor::from_slice_on(&[0f32, 1., 2., 3., 4., 5., 6.], &[7], &owner)
        .await?
        .view(DynLayout::strided(&[2, 3], &[1, 2])?, 1)?
        .with_grad()?;
    let bias = Tensor::from_slice_on(&[1f32, -2., 3.], &[3], &owner)
        .await?
        .with_grad()?;
    let reduced = x.sum(0, false).await?.add(&x.mean(0, false).await?).await?;
    let twice = bias.broadcast_as(&[2, 3])?.add(&bias).await?;
    let y = twice.add(&reduced).await?;
    assert!(y.requires_grad() && y.device().same_device(&owner.as_ref()));
    assert_eq!(f32_values(&y).await?, [6.5, 6.5, 22.5, 6.5, 6.5, 22.5]);

    let seed = Tensor::from_slice_on(&[2f32, -4., 8., -4., 8., 8.], &[2, 3], &owner)
        .await?
        .with_grad()?;
    // Each x row receives 1.5 times the column sums. Both broadcasts
    // contribute those sums to bias, one explicit and one implicit.
    let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    for (leaf, expected) in [(&x, &[-3., 6., 24., -3., 6., 24.][..]), (&bias, &[-4., 8., 32.][..])] {
        let grad = grads.get(leaf)?.unwrap();
        assert!(grad.device().same_device(&owner.as_ref()));
        assert_eq!(grad.shape(), leaf.shape());
        assert_eq!(f32_values(grad).await?, expected);
    }
    let graph = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
    let second = backward(graph.get(&x)?.unwrap(), None, BackwardMode::Detached).await?;
    assert_eq!(f32_values(second.get(&seed)?.unwrap()).await?, [3.; 6]);
    let empty = backward(&bias.broadcast_as(&[0, 3])?, None, BackwardMode::Detached).await?;
    assert_eq!(f32_values(empty.get(&bias)?.unwrap()).await?, [0.; 3]);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_sums_retained_axes_using_the_sources_strides() -> Result<()> {
    let owner = device()?;
    // Small integers keep every partial exact regardless of the reduction tree.
    let data: Vec<_> = (0..10_930).map(|i| (i % 31) as f32 - 15.).collect();
    let host = Tensor::from_slice(&data, &[data.len()])?;
    let moved = host.to_device(&owner).await?;
    for (dims, strides, axes) in [
        (&[9usize, 5, 8][..], &[40usize, 8, 1][..], &[0usize, 2][..]),
        (&[5, 9, 8], &[0, 1, 13], &[1][..]),
        (&[2; 7], &[8192, 2048, 512, 128, 32, 8, 2], &[0, 3, 5][..]),
        // More retained rows than the capped grid can cover in one pass.
        (&[65_539, 3], &[0, 2], &[1][..]),
    ] {
        let layout = DynLayout::strided(dims, strides)?;
        let cpu = host.view(layout.clone(), 3)?;
        let gpu = moved.view(layout, 3)?;
        let expected = cpu.sum(axes, false).await?;
        let actual = gpu.sum(axes, false).await?;
        assert!(actual.device().same_device(&owner.as_ref()));
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(f32_values(&actual).await?, &*expected.as_slice::<f32>()?, "{dims:?}");
    }
    let grid = moved.view(DynLayout::strided(&[3, 5], &[23, 2])?, 1)?;
    let kept = grid.sum(0, true).await?;
    assert_eq!(kept.shape(), [1, 5]);
    let reduced = reduction::sum_to_shape(&grid, &[5]).await?;
    assert_eq!(reduced.shape(), [5]);
    assert_eq!(f32_values(&kept).await?, f32_values(&reduced).await?);
    let mean = grid.mean(0, false).await?;
    assert!(mean.device().same_device(&owner.as_ref()));
    for (actual, sum) in f32_values(&mean).await?.into_iter().zip(f32_values(&kept).await?) {
        assert!(ulps(actual, sum / 3.) <= 1);
    }
    assert_eq!(f32_values(&moved).await?, data);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_softmax_uses_packed_rows_and_restores_axis_order() -> Result<()> {
    let owner = device()?;
    log_shaders(&owner, &["reduce", "binary", "data"]);
    // Exercise persistent, register and streaming entries with a nonzero
    // source origin and a trailing partial group of rows.
    for cols in [1, 3, 113, 129, 2048, 2065, 9217] {
        let data: Vec<_> = (0..11 * cols + 2).map(|i| (i * 17 % 97) as f32 / 6. - 8.).collect();
        let backing = Tensor::from_slice_on(&data, &[data.len()], &owner).await?;
        let input = backing.view(DynLayout::contiguous(&[11, cols])?, 1)?;
        let result = input.softmax(-1).await?;
        assert!(result.device().same_device(&owner.as_ref()));
        assert_eq!(result.shape(), [11, cols]);
        let actual = f32_values(&result).await?;
        for (row, values) in data[1..=11 * cols].chunks_exact(cols).enumerate() {
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum: f64 = values.iter().map(|&x| (x as f64 - max).exp()).sum();
            for (col, &x) in values.iter().enumerate() {
                let expected = (x as f64 - max).exp() / sum;
                let value = actual[row * cols + col] as f64;
                assert!(
                    (value - expected).abs() <= 1e-7 + 1e-5 * expected,
                    "{cols} [{row},{col}]: {value} vs {expected}"
                );
            }
        }
    }
    let host = Tensor::from_slice(&[3f32, 5., -2., 2., -5., 1.], &[2, 3])?;
    let x = host.to_device(&owner).await?.with_grad()?;
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("x", &x)?;
        x.softmax(0).await
    })
    .await?;
    assert!(
        captured
            .trace
            .nodes
            .iter()
            .any(|n| n.operation.kind == "clumsy.view.softmax")
    );
    let result = captured.output;
    assert!(result.device().same_device(&owner.as_ref()));
    assert_eq!(result.shape(), [2, 3]);
    let expected = host.softmax(0).await?.contiguous().await?;
    for (value, &expected) in f32_values(&result.contiguous().await?)
        .await?
        .into_iter()
        .zip(expected.as_slice::<f32>()?.iter())
    {
        assert!((value - expected).abs() <= 1e-7 + 1e-5 * expected);
    }
    let seed = Tensor::from_slice_on(&[1f32, 0., -2., -1., 1., 1.], &[2, 3], &owner).await?;
    let grads = backward(&result, Some(&seed), BackwardMode::Detached).await?;
    let dx = grads.get(&x)?.unwrap();
    assert!(dx.device().same_device(&owner.as_ref()));
    assert_eq!(dx.shape(), [2, 3]);
    let dx = f32_values(dx).await?;
    // Each column is an independent two-way softmax.
    for (col, (gap, delta)) in [(1f64, 2.), (10., -1.), (-3., -3.)].into_iter().enumerate() {
        let p = 1. / (1. + (-gap).exp());
        let expected = p * (1. - p) * delta;
        for actual in [dx[col], -dx[col + 3]] {
            assert!((actual as f64 - expected).abs() <= 1e-7 + 1e-5 * expected.abs());
        }
    }
    for shape in [[0, 3], [2, 0]] {
        let x = Tensor::from_slice_on::<f32>(&[], &shape, &owner).await?.with_grad()?;
        let empty = x.softmax(-1).await?;
        assert!(empty.device().same_device(&owner.as_ref()));
        assert_eq!(empty.shape(), shape);
        assert_eq!(
            backward(&empty, None, BackwardMode::Detached)
                .await?
                .get(&x)?
                .unwrap()
                .shape(),
            shape
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_sums_every_element_of_dense_and_strided_layouts() -> Result<()> {
    let owner = device()?;
    if let Device::Dynamic(value) = &owner {
        use sha2::{
            Digest,
            Sha256,
        };
        let shaders =
            clumsy_kernels::catalogue::with_variant(&clumsy_kernels::REDUCE, value.erased().backend(), |_, variant| {
                variant.and_then(clumsy_kernels::Variant::shaders)
            })
            .expect("embedded reduce shaders");
        let features = clumsy_wgpu_backend::device_features(value.erased()).expect("selected WGPU owner");
        eprintln!(
            "WGPU_SUM features={features:?} reduce_spirv_sha256={:02x?}",
            &Sha256::digest(shaders.spirv)[..]
        );
    }
    // Small integers in a zero-sum cycle: their partial sums stay far below
    // 2^24 in the entry's order and in the loop's below, so both are exact.
    let data: Vec<f32> = (0..1_200_000).map(|at| (at % 251) as f32 - 125.).collect();
    let input = Tensor::from_slice(&data, &[data.len()])?.to_device(&owner).await?;
    // One element, less than a logical subgroup, less than a workgroup, one pass,
    // two passes and more parts than one workgroup folds at once; then stepped, pitched,
    // transposed and repeated views of the device's buffer.
    for (dims, strides, offset) in [
        (&[1usize][..], &[1usize][..], 3usize),
        (&[5][..], &[1][..], 0),
        (&[63][..], &[1][..], 1),
        (&[16_000][..], &[1][..], 7),
        (&[1_200_000][..], &[1][..], 0),
        (&[400][..], &[3][..], 2),
        (&[100_000][..], &[11][..], 9),
        (&[100, 300][..], &[400, 1][..], 5),
        (&[300, 100][..], &[1, 300][..], 0),
        (&[50, 60, 4][..], &[1000, 5, 1][..], 11),
        (&[2, 3, 2, 2, 3, 2][..], &[9000, 800, 90, 20, 3, 1][..], 4),
        (&[5, 4][..], &[0, 3][..], 3),
    ] {
        let view = input.view(DynLayout::strided(dims, strides)?, offset)?;
        assert_eq!(view.layout().is_contiguous(), strides == [1], "{dims:?} {strides:?}");
        let mut expected = 0f32;
        for index in 0..view.numel() {
            let (mut rest, mut at) = (index, offset);
            for axis in (0..dims.len()).rev() {
                at += rest % dims[axis] * strides[axis];
                rest /= dims[axis];
            }
            expected += data[at];
        }
        let sum = view.sum(.., false).await?;
        assert!(sum.device().same_device(&owner.as_ref()));
        assert_eq!(f32_values(&sum).await?, [expected], "{dims:?} {strides:?}");
    }
    // Naming every axis is the same reduction; a kept axis has extent one.
    let grid = input.view(DynLayout::strided(&[100, 300], &[400, 1])?, 5)?;
    let all = f32_values(&grid.sum(.., false).await?).await?;
    let named = grid.sum([0usize, 1], false).await?;
    assert_eq!(named.layout().rank(), 0);
    assert_eq!(f32_values(&named).await?, all);
    let kept = grid.sum([0usize, 1], true).await?;
    assert_eq!(kept.layout().dims().collect::<Vec<_>>(), [1, 1]);
    assert_eq!(f32_values(&kept).await?, all);
    // A mean of every element is that sum divided on the device by the count.
    let mean = f32_values(&grid.mean(.., false).await?).await?;
    assert_eq!(mean.len(), 1);
    assert!(ulps(mean[0], all[0] / 30_000.) <= 1, "{mean:?} of {all:?}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_sums_of_no_elements_are_positive_zero() -> Result<()> {
    let owner = device()?;
    let empty = Tensor::from_slice_on::<f32>(&[], &[0, 3], &owner).await?;
    // Every output a reduction over no elements has is positive zero.
    for (sum, dims, len) in [
        (empty.sum(.., false).await?, &[][..], 1),
        (empty.sum([0usize, 1], true).await?, &[1, 1][..], 1),
        (empty.sum(0, false).await?, &[3][..], 3),
        (empty.sum(0, true).await?, &[1, 3][..], 3),
        (empty.sum(1, false).await?, &[0][..], 0),
    ] {
        assert_eq!(sum.shape(), dims);
        assert!(sum.device().same_device(&owner.as_ref()));
        let values = f32_values(&sum).await?;
        assert_eq!(values.len(), len);
        assert!(
            values.iter().all(|value| value.to_bits() == 0),
            "{values:?} for {dims:?}"
        );
    }
    // The mean of no elements is that zero over zero on the device. Only a
    // record that keeps NaNs promises one, so the quotient is printed.
    let mean = f32_values(&empty.mean(.., false).await?).await?;
    assert_eq!(mean.len(), 1);
    eprintln!("WGPU_EMPTY_MEAN bits={:#010x}", mean[0].to_bits());
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_layer_norm_binds_independent_statistics_and_packs_views() -> Result<()> {
    use clumsy_tensor::operation::normalization::layer_norm;

    let owner = device()?;
    // Aligned vector packets, a misaligned origin, a scalar tail, a
    // transposed view and both kinds of empty input.
    for (rows, cols, offset, transpose) in [
        (3, 516, 4, false),
        (3, 516, 1, false),
        (5, 513, 0, false),
        (7, 33, 0, true),
        // Contiguous transposes with noncanonical singleton or empty strides.
        (1, 4, 0, true),
        (0, 32, 0, true),
        (0, 32, 0, false),
        (3, 0, 0, false),
    ] {
        let data: Vec<f32> = (0..rows * cols + offset).map(|i| (i % 127) as f32 / 16. - 4.).collect();
        let layout = if transpose {
            DynLayout::strided(&[rows, cols], &[1, rows])?
        } else {
            DynLayout::contiguous(&[rows, cols])?
        };
        let source = Tensor::from_slice(&data, &[data.len()])?.view(layout, offset)?;
        let weights: Vec<f32> = (0..cols).map(|i| 0.75 + (i % 7) as f32 / 16.).collect();
        let biases: Vec<f32> = (0..cols).map(|i| -0.25 + (i % 5) as f32 / 16.).collect();
        let weight = Tensor::from_slice(&weights, &[cols])?;
        let bias = Tensor::from_slice(&biases, &[cols])?;
        let expected = layer_norm(&source, &weight, &bias, 1e-6).await?;
        let moved = source.to_device(&owner).await?;
        assert_eq!(moved.start_offset(), offset);
        let result = layer_norm(
            &moved,
            &weight.to_device(&owner).await?,
            &bias.to_device(&owner).await?,
            1e-6,
        )
        .await?;
        assert!(result.device().same_device(&owner.as_ref()));
        assert_eq!(result.layout(), &DynLayout::contiguous(&[rows, cols])?);
        assert!(!result.shares_storage(&moved));
        let actual = f32_values(&result).await?;
        for (i, (&a, &b)) in actual.iter().zip(expected.as_slice::<f32>()?.iter()).enumerate() {
            assert!(
                (a as f64 - b as f64).abs() <= 1e-6 + 1e-5 * (b as f64).abs(),
                "{rows}x{cols} offset={offset} at {i}: {a} != {b}"
            );
        }
    }
    // With only the bias tracked, no statistics save is required.
    let narrow = Tensor::from_slice_on(&[BF16::from_f32(1.); 4], &[4], &owner).await?;
    let bias = narrow.with_grad()?;
    let result = layer_norm(&narrow, &narrow, &bias, 1e-6).await?;
    let gradients = backward(&result, None, BackwardMode::Detached).await?;
    assert_eq!(f32_values(gradients.get(&bias)?.unwrap()).await?, [1.; 4]);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_layer_norm_backward_uses_both_planes_and_reduces_affine_gradients() -> Result<()> {
    use clumsy_tensor::autograd::{
        ConstantOutputs::Reject,
        jvp_graph,
        vjp,
    };
    use clumsy_tensor::operation::normalization::layer_norm;

    let owner = device()?;
    log_shaders(&owner, &["reduce", "binary", "unary", "data"]);
    let x = Tensor::from_slice_on(&[-1f32, -1., 1., 1., 1., 1., 5., 5.], &[2, 4], &owner)
        .await?
        .with_grad()?;
    let w = Tensor::from_slice_on(&[1f32, 2., -1., 0.5], &[4], &owner)
        .await?
        .with_grad()?;
    let b = Tensor::from_slice_on(&[0f32; 4], &[4], &owner).await?.with_grad()?;
    let captured = clumsy_tensor::capture::with_capture(async {
        for (name, value) in [("x", &x), ("w", &w), ("b", &b)] {
            clumsy_tensor::capture::input(name, value)?;
        }
        layer_norm(&x, &w, &b, 0.).await
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.trace.nodes[0].operation.kind, "clumsy.function.layer_norm");
    let seed = Tensor::from_slice_on(&[1f32, 2., 3., -4., 2., -1., 0., 2.], &[2, 4], &owner).await?;
    let grads = backward(&captured.output, Some(&seed), BackwardMode::Detached).await?;
    // Both rows normalize to [-1, -1, 1, 1], with inverse scales 1 and 1/2.
    // Projection subtracts each pair's mean from the weighted seed.
    for (leaf, expected) in [
        (&x, &[-1.5, 1.5, -0.5, 0.5, 1., -1., -0.25, 0.25][..]),
        (&w, &[-3., -1., 3., -2.][..]),
        (&b, &[3., 1., 3., -2.][..]),
    ] {
        let grad = grads.get(leaf)?.unwrap();
        assert!(grad.device().same_device(&owner.as_ref()));
        assert_eq!(grad.shape(), leaf.shape());
        assert_eq!(f32_values(grad).await?, expected);
    }
    // With eps = 0, J(x)x = 0 by scale invariance. At v = x the two
    // partials of J(x)v are opposite, not zero: both histories must survive.
    let v = x.detach().with_grad()?;
    let tangent = jvp_graph(&[&captured.output], &[&x], &[&v], Reject).await?;
    assert_eq!(f32_values(&tangent[0]).await?, [0.; 8]);
    let mixed = vjp(&[(&tangent[0], &seed)], &[&x, &v], Reject).await?;
    let dx = f32_values(grads.get(&x)?.unwrap()).await?;
    assert_eq!(f32_values(&mixed[1]).await?, dx);
    assert_eq!(f32_values(&mixed[0]).await?, dx.iter().map(|g| -g).collect::<Vec<_>>());
    for shape in [[0, 4], [2, 0]] {
        let x = Tensor::from_slice_on::<f32>(&[], &shape, &owner).await?.with_grad()?;
        let w = Tensor::from_slice_on(&vec![1f32; shape[1]], &[shape[1]], &owner)
            .await?
            .with_grad()?;
        let b = w.detach().with_grad()?;
        let grads = backward(&layer_norm(&x, &w, &b, 1e-5).await?, None, BackwardMode::Detached).await?;
        assert_eq!(grads.get(&x)?.unwrap().shape(), shape);
        for leaf in [&w, &b] {
            assert_eq!(f32_values(grads.get(leaf)?.unwrap()).await?, vec![0.; shape[1]]);
        }
    }
    Ok(())
}

/// Expose the vector entry's statistics as fresh results rather than scratch.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_layer_norm_vector_publishes_three_distinct_outputs() -> Result<()> {
    use clumsy_kernels::reduce::{
        LayerNormPlan,
        arguments::RowKernel,
    };

    let owner = device()?;
    let x = Tensor::from_slice_on(&[-1f32, -1., 1., 1., 1., 1., 5., 5.], &[2, 4], &owner).await?;
    let ones = Tensor::from_slice_on(&[1f32; 4], &[4], &owner).await?;
    let entry = f32::LAYERNORM_VECTOR.unwrap();
    let plan = LayerNormPlan::new(2, 4)?;
    // SAFETY: two aligned four-value rows, tied read-only parameters and
    // three disjoint, completely written destinations. No scratch or replay.
    let [output, mean, rstd] = unsafe {
        Kernel::new(&owner, &clumsy_kernels::REDUCE, &entry)
            .allocate(
                &[&x, &ones, &ones],
                [
                    ValueSpec::dense::<f32>(&[2, 4], owner.clone())?,
                    ValueSpec::dense::<f32>(&[2], owner.clone())?,
                    ValueSpec::dense::<f32>(&[2], owner.clone())?,
                ],
                &[],
                &(),
                |i, o, _| {
                    let passes = plan.bind_statistics(
                        i[0].dense::<f32>()?,
                        i[1].dense()?,
                        i[2].dense()?,
                        o[0].dense()?,
                        [o[1].dense()?, o[2].dense()?],
                        0.,
                    );
                    assert!(passes.second().is_none());
                    Ok(passes.first().1)
                },
            )
            .await?
    };
    assert!(!output.shares_storage(&mean) && !output.shares_storage(&rstd) && !mean.shares_storage(&rstd));
    assert_eq!(f32_values(&output).await?, [0., 0., 2., 2., 0., 0., 2., 2.]);
    assert_eq!(f32_values(&mean).await?, [0., 3.]);
    assert_eq!(f32_values(&rstd).await?, [1., 0.5]);
    assert_eq!(f32_values(&ones).await?, [1.; 4]);
    Ok(())
}

/// RMSNorm through the reduce family's workgroup entries. BF16 cases cover
/// the minimum width, a tail after groups of four, rows wider than a workgroup
/// can cover in one pass, and more rows than a capped grid has workgroups.
/// The entry rounds twice, as the CPU does: the normalized value to
/// BF16, then its product with the weight. A device's F32 working values can
/// differ from the CPU's in their last places, which now and then rounds a
/// normalized value to the neighbouring BF16 value; the product of that
/// neighbour then rounds at most two BF16 values from the CPU's. F32 rows
/// take the same shapes through their own entry, where nothing coarser
/// rounds a result: each row's scale is read back through a one under a
/// weight of one, and a scale some F32 values from the CPU's bounds the row's
/// other values at four times as many through the two multiplies.
#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_rms_norm_runs_the_reduce_family_entries() -> Result<()> {
    // The F32 values a row's scale, the reciprocal root of its mean square,
    // may lie from the CPU's. The order and contraction of a device's sum and
    // the accuracy of its mean, square root and reciprocal are its
    // environment's; a fold that lost one worker's sum would move the scale
    // thousands of values.
    const SCALE_ULPS: u32 = 4;
    use clumsy_tensor::operation::normalization::{
        rms_norm,
        rms_norm_unit_offset,
    };
    let owner = device()?;
    let narrow = async |values: Vec<f32>, dims: &[usize]| -> Result<Tensor> {
        Tensor::from_slice(&values, dims)?.to_dtype(DType::BF16).await
    };
    for (dims, cols) in [
        (&[1usize, 128][..], 128usize),
        (&[3, 131][..], 131),
        (&[2, 5, 576][..], 576),
        (&[7, 1030][..], 1030),
        (&[1, 2048][..], 2048),
        (&[2, 4099][..], 4099),
        (&[70_000, 128][..], 128),
    ] {
        let count = dims.iter().product::<usize>();
        let host = narrow(
            (0..count)
                .map(|at| ((at % 8191) as f32 * 0.37).sin() * (1. + (at % 13) as f32))
                .collect(),
            dims,
        )
        .await?;
        let scale = narrow((0..cols).map(|at| 0.5 + (at % 29) as f32 * 0.0625).collect(), &[cols]).await?;
        let expected = narrow_words(&rms_norm(&host, &scale, 1e-6).await?).await?;
        let result = rms_norm(&host.to_device(&owner).await?, &scale.to_device(&owner).await?, 1e-6).await?;
        assert!(result.device().same_device(&owner.as_ref()), "{dims:?}");
        assert_eq!(result.dtype(), DType::BF16);
        assert_eq!(result.shape(), dims);
        let actual = narrow_words(&result).await?;
        assert_eq!(actual.len(), expected.len(), "{dims:?}");
        let distances = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| narrow_ulps(*actual, *expected));
        let (distance, differing) = (
            distances.clone().max().unwrap_or(0),
            distances.filter(|distance| *distance != 0).count(),
        );
        eprintln!("WGPU_RMS_NORM dims={dims:?} max_ulp={distance} differing={differing}/{count}");
        assert!(distance <= 2, "{dims:?}: {distance} BF16 values apart");
    }
    // A source that is not dense is first copied dense on the device.
    let host = narrow(
        (0..131 * 3).map(|at| (at as f32 * 0.23).sin() * 3.).collect(),
        &[131, 3],
    )
    .await?
    .transpose(-2, -1)?;
    let scale = narrow((0..131).map(|at| 1. + (at % 5) as f32 * 0.25).collect(), &[131]).await?;
    let turned = host.to_device(&owner).await?;
    assert!(!turned.layout().is_contiguous());
    let result = rms_norm(&turned, &scale.to_device(&owner).await?, 1e-6).await?;
    assert!(result.device().same_device(&owner.as_ref()));
    let expected = narrow_words(&rms_norm(&host, &scale, 1e-6).await?).await?;
    let distance = narrow_words(&result)
        .await?
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| narrow_ulps(*actual, *expected))
        .max();
    eprintln!("WGPU_RMS_NORM turned max_ulp={distance:?}");
    assert!(distance.is_some_and(|distance| distance <= 2), "{distance:?}");
    // Dense rows behind a logical origin that is no multiple of a word.
    let host = narrow(
        (0..3 * 131).map(|at| (at as f32 * 0.19).cos() * 2.).collect(),
        &[3, 131],
    )
    .await?;
    let later = |tensor: &Tensor| tensor.view(DynLayout::contiguous(&[2, 131])?, 131);
    let result = rms_norm(
        &later(&host.to_device(&owner).await?)?,
        &scale.to_device(&owner).await?,
        1e-6,
    )
    .await?;
    assert!(result.device().same_device(&owner.as_ref()));
    let expected = narrow_words(&rms_norm(&later(&host)?, &scale, 1e-6).await?).await?;
    let distance = narrow_words(&result)
        .await?
        .iter()
        .zip(&expected)
        .map(|(actual, expected)| narrow_ulps(*actual, *expected))
        .max();
    eprintln!("WGPU_RMS_NORM origin max_ulp={distance:?}");
    assert!(distance.is_some_and(|distance| distance <= 2), "{distance:?}");
    // Unit-offset scaling must match the same device's F32 composition exactly,
    // both for fused rows at a nonzero origin and for the strided fallback.
    let weight = scale.to_device(&owner).await?;
    let affine = weight.to_dtype(DType::F32).await?.add_scalar(1f32).await?;
    for source in [later(&host.to_device(&owner).await?)?, turned] {
        let expected = rms_norm(&source.to_dtype(DType::F32).await?, &affine, 1e-6)
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let result = rms_norm_unit_offset(&source, &weight, 1e-6).await?;
        assert!(result.device().same_device(&owner.as_ref()));
        assert_eq!(narrow_words(&result).await?, narrow_words(&expected).await?);
    }
    // F32 rows use the same workgroup algorithm in their own entry. Nothing rounds an
    // F32 result to a coarser type, so a scale that differs in its last place
    // shows in most values of its row.
    for dims in [
        &[1usize, 128][..],
        &[3, 131],
        &[7, 1030],
        &[1, 2048],
        &[2, 4099],
        &[70000, 128],
    ] {
        let (cols, count) = (dims[dims.len() - 1], dims.iter().product::<usize>());
        let mut values: Vec<f32> = (0..count)
            .map(|at| ((at % 8191) as f32 * 0.37).sin() * (1. + (at % 13) as f32))
            .collect();
        let mut weights: Vec<f32> = (0..cols).map(|at| 0.5 + (at % 29) as f32 * 0.0625).collect();
        // A one under a weight of one comes out as its row's scale.
        values.iter_mut().step_by(cols).for_each(|first| *first = 1.);
        weights[0] = 1.;
        let (source, scale) = (
            Tensor::from_slice(&values, dims)?,
            Tensor::from_slice(&weights, &[cols])?,
        );
        let expected = f32_values(&rms_norm(&source, &scale, 1e-6).await?).await?;
        let result = rms_norm(&source.to_device(&owner).await?, &scale.to_device(&owner).await?, 1e-6).await?;
        assert!(result.device().same_device(&owner.as_ref()), "{dims:?}");
        assert_eq!(result.dtype(), DType::F32);
        assert_eq!(result.shape(), dims);
        let actual = f32_values(&result).await?;
        assert_eq!(actual.len(), expected.len(), "{dims:?}");
        let ordered = |value: f32| {
            let bits = value.to_bits() as i32;
            if bits < 0 { i32::MIN - bits } else { bits }
        };
        let distances = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| ordered(*actual).abs_diff(ordered(*expected)));
        let scale = distances.clone().step_by(cols).max().unwrap_or(0);
        let (distance, differing) = (
            distances.clone().max().unwrap_or(0),
            distances.filter(|distance| *distance != 0).count(),
        );
        eprintln!("WGPU_RMS_NORM_F32 dims={dims:?} max_ulp={distance} scale_ulp={scale} differing={differing}/{count}");
        assert!(scale <= SCALE_ULPS, "{dims:?}: a row's scale {scale} F32 values apart");
        // Each of the two multiplies after it, rounded once in the entry's
        // order, at most doubles the distance of a row's scale, counted in the
        // values of its own result.
        for (row, (actual, expected)) in actual.chunks(cols).zip(expected.chunks(cols)).enumerate() {
            let apart = |at: usize| ordered(actual[at]).abs_diff(ordered(expected[at]));
            let furthest = (0..cols).map(apart).max().unwrap_or(0);
            assert!(
                furthest <= 4 * apart(0),
                "{dims:?} row {row}: {furthest} F32 values apart"
            );
        }
    }
    // Short rows use the regular entry. Unit-offset stays in F32 until the final cast.
    let short = narrow((0..3 * 127).map(|at| (at as f32 * 0.11).cos()).collect(), &[3, 127]).await?;
    let scale = narrow(vec![1.25; 127], &[127]).await?;
    let wide = Tensor::from_slice(&[0.5f32; 254], &[2, 127])?;
    let ones = Tensor::from_slice(&[1f32; 127], &[127])?;
    let moved = [
        short.to_device(&owner).await?,
        scale.to_device(&owner).await?,
        wide.to_device(&owner).await?,
        ones.to_device(&owner).await?,
    ];
    let tracked = narrow(vec![0.5; 256], &[2, 128])
        .await?
        .to_device(&owner)
        .await?
        .with_grad()?;
    let weight = narrow(vec![1.; 128], &[128]).await?.to_device(&owner).await?;
    // The unit-offset operation keeps the original F32 graph in both modes.
    assert!(rms_norm_unit_offset(&tracked, &weight, 1e-6).await?.requires_grad());
    let detached = tracked.detach();
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("source", &detached)?;
        clumsy_tensor::capture::input("weight", &weight)?;
        rms_norm_unit_offset(&detached, &weight, 1e-6).await
    })
    .await?;
    assert!(
        captured
            .trace
            .nodes
            .iter()
            .any(|n| n.operation.kind == "clumsy.function.rms_norm")
    );
    assert!(rms_norm(&tracked, &weight, 1e-6).await?.requires_grad());
    coverage::compare(
        &rms_norm(&moved[2], &moved[3], 1e-6).await?,
        &rms_norm(&wide, &ones, 1e-6).await?,
        &owner,
        false,
    )
    .await?;
    coverage::compare(
        &rms_norm_unit_offset(&moved[0], &moved[1], 1e-6).await?,
        &rms_norm_unit_offset(&short, &scale, 1e-6).await?,
        &owner,
        false,
    )
    .await?;
    let computed = {
        let _scope = clumsy_tensor::transfer::auto_transfer_scope(true);
        rms_norm(&moved[0], &moved[1], 1e-6).await?
    };
    assert!(computed.device().same_device(&owner.as_ref()));
    assert_eq!(
        to_le_bytes(&computed).await?,
        to_le_bytes(&rms_norm(&short, &scale, 1e-6).await?).await?
    );
    owner.synchronize().await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_rms_norm_f32_vjp_keeps_input_weight_and_seed_dependencies() -> Result<()> {
    use clumsy_tensor::autograd::{
        ConstantOutputs::Reject,
        vjp,
        vjp_graph,
    };
    use clumsy_tensor::operation::normalization::rms_norm;
    let owner = device()?;
    log_shaders(&owner, &["reduce", "binary", "unary", "data"]);
    // With eps = 15 the two inverse scales are exactly 1/4 and 1/8.
    // The transposed input requires packing; the weight adjoint sums both rows.
    let host = Tensor::from_slice(&[1f32, -7., -1., 7.].repeat(64), &[128, 2])?.transpose(-2, -1)?;
    let weights = Tensor::from_slice(&[1f32, -0.5, 2., 1.].repeat(32), &[128])?;
    let incoming = Tensor::from_slice(&[2f32, -1., 0., 3.].repeat(64), &[2, 128])?;
    let x = host.to_device(&owner).await?.with_grad()?;
    let w = weights.to_device(&owner).await?.with_grad()?;
    let seed = incoming.to_device(&owner).await?.with_grad()?;
    let host = host.with_grad()?;
    let weights = weights.with_grad()?;
    let expected = rms_norm(&host, &weights, 15.).await?;
    let reference = vjp(&[(&expected, &incoming)], &[&host, &weights], Reject).await?;
    let y = rms_norm(&x, &w, 15.).await?;
    assert!(y.requires_grad() && y.device().same_device(&owner.as_ref()));
    let first = vjp(&[(&y, &seed)], &[&x, &w], Reject).await?;
    // Differentiating <dw, w> must recover dx through rsqrt and y through the seed.
    let graph = vjp_graph(&[(&y, &seed)], &[&w], Reject).await?;
    let second = vjp(&[(&graph[0], &w)], &[&x, &seed], Reject).await?;
    for (actual, expected) in [
        (&first[0], &reference[0]),
        (&first[1], &reference[1]),
        (&second[0], &reference[0]),
        (&second[1], &expected),
    ] {
        assert!(actual.device().same_device(&owner.as_ref()));
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(f32_values(actual).await?, f32_values(expected).await?);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_f32_products_preserve_precision_layout_and_capture() -> Result<()> {
    use clumsy_tensor::{
        Gemm,
        capture,
    };

    let owner = device()?;
    log_shaders(&owner, &["nn"]);
    let matrix = |dims: &[usize], seed: usize| {
        let values = (0..dims.iter().product())
            .map(|at| ((at * seed + 3) % 37) as f32 * 0.125 - 2.)
            .collect::<Vec<_>>();
        Tensor::from_slice(&values, dims)
    };
    // Tile tails in all three dimensions, both right-hand orientations.
    let host = matrix(&[2, 35, 37], 5)?;
    let lhs = host.to_device(&owner).await?;
    for (rows, cols, transpose) in [(37, 131, false), (131, 37, true)] {
        let stored = matrix(&[rows, cols], 7)?;
        let rhs = stored.to_device(&owner).await?;
        let orient = |b: Tensor| if transpose { b.permute(&[1, 0]) } else { Ok(b) };
        let rhs = orient(rhs)?;
        let expected = host.matmul(&orient(stored)?, None).await?;
        let captured = capture::with_capture(async {
            capture::input("lhs", &lhs)?;
            capture::state("rhs", &rhs)?;
            lhs.matmul(&rhs, None).await
        })
        .await?;
        assert_eq!(captured.trace.nodes.len(), 1);
        assert_eq!(captured.trace.nodes[0].operation.shape, capture::ShapeRule::Matmul);
        let output = captured.output;
        assert!(output.device().same_device(&owner.as_ref()));
        assert_eq!(output.shape(), [2, 35, 131]);
        assert_eq!(f32_values(&output).await?, &*expected.as_slice::<f32>()?);
    }
    // Each operand broadcasts a different axis. The left view starts inside
    // a row, so a worker ignoring the logical origin or pitch reads a guard.
    let a = matrix(&[2, 1, 3, 7], 5)?;
    let b = matrix(&[1, 4, 5, 6], 11)?;
    let expected = a.narrow(3, 1, 5)?.matmul(&b, None).await?;
    let left = a.to_device(&owner).await?.narrow(3, 1, 5)?;
    let right = b.to_device(&owner).await?;
    let product = left.matmul(&right, None).await?;
    assert_eq!(product.shape(), [2, 4, 3, 6]);
    assert_eq!(f32_values(&product).await?, &*expected.as_slice::<f32>()?);

    // Neither precision permission should discard the low bits of an F32 input.
    let fine = 1. + f32::EPSILON;
    let x = Tensor::from_slice_on(&[fine], &[1, 1], &owner).await?;
    for reduced_precision in [false, true] {
        let policy = Gemm {
            reduced_precision,
            reduced_accumulator_precision: true,
        };
        assert_eq!(
            f32_values(&clumsy_tensor::operation::linalg::gemm(&x, &x, policy).await?).await?,
            [fine * fine]
        );
    }
    let a = matrix(&[3, 0], 3)?.to_device(&owner).await?;
    let b = matrix(&[0, 4], 3)?.to_device(&owner).await?;
    assert_eq!(to_le_bytes(&a.matmul(&b, None).await?).await?, [0; 48]);
    assert_eq!(
        b.matmul(&matrix(&[4, 1], 3)?.to_device(&owner).await?, None)
            .await?
            .shape(),
        [0, 1]
    );
    let error = x.with_grad_dtype(DType::F64)?.matmul(&x, None).await.unwrap_err();
    assert!(error.is::<UnsupportedOperation>(), "{error:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_f32_matmul_backward_checks_each_broadcast_and_retains_history() -> Result<()> {
    use clumsy_tensor::{
        Gemm,
        autograd::{
            ConstantOutputs::Reject,
            jvp,
            jvp_graph,
            vjp,
        },
        capture,
    };

    let owner = device()?;
    log_shaders(&owner, &["nn", "reduce", "data", "binary"]);
    // Each operand broadcasts a different batch axis. Keep guards in the
    // left rows so the saved transpose must retain both pitch and origin.
    let x = Tensor::from_slice_on(&[99f32, 1., 2., 99., 3., 4.], &[2, 1, 1, 3], &owner)
        .await?
        .narrow(3, 1, 2)?
        .with_grad()?;
    let w = Tensor::from_slice_on(&[5f32, 6., 7., 8.], &[1, 2, 2, 1], &owner)
        .await?
        .with_grad()?;
    let seed = Tensor::from_slice_on(&[1f32, 3., 2., 4.], &[2, 2, 1, 1], &owner)
        .await?
        .transpose(0, 1)?
        .with_grad()?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        capture::input("w", &w)?;
        x.matmul(&w, None).await
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.trace.nodes[0].operation.shape, capture::ShapeRule::Matmul);
    let y = captured.output;
    assert_eq!(f32_values(&y).await?, [17., 23., 39., 53.]);
    let policy = Gemm {
        reduced_precision: true,
        reduced_accumulator_precision: false,
    };
    let configured = clumsy_tensor::operation::linalg::gemm(&x, &w, policy).await?;
    assert!(
        capture::with_capture(async {
            capture::input("x", &x)?;
            capture::input("w", &w)?;
            clumsy_tensor::operation::linalg::gemm(&x, &w, policy).await
        })
        .await
        .is_err()
    );
    for value in [&y, &configured] {
        let grads = backward(value, Some(&seed), BackwardMode::Detached).await?;
        for (leaf, expected) in [(&x, [19., 22., 43., 50.]), (&w, [10., 14., 14., 20.])] {
            let grad = grads.get(leaf)?.unwrap();
            assert!(grad.device().same_device(&owner.as_ref()));
            assert_eq!(grad.shape(), leaf.shape());
            assert_eq!(f32_values(grad).await?, expected);
        }
    }
    assert!(
        backward(&configured, Some(&seed), BackwardMode::Recorded)
            .await
            .is_err()
    );
    // Differentiating <dW, W> recovers dX and the product through the seed.
    let graph = backward(&y, Some(&seed), BackwardMode::Recorded).await?;
    let second = vjp(&[(graph.get(&w)?.unwrap(), &w)], &[&x, &seed], Reject).await?;
    assert_eq!(f32_values(&second[0]).await?, [19., 22., 43., 50.]);
    assert_eq!(f32_values(&second[1]).await?, [17., 23., 39., 53.]);
    let direction = x.detach().with_grad()?;
    let tangent = jvp_graph(&[&y], &[&x], &[&direction], Reject).await?;
    let mixed = vjp(&[(&tangent[0], &seed)], &[&direction, &w], Reject).await?;
    assert_eq!(f32_values(&mixed[0]).await?, [19., 22., 43., 50.]);
    assert_eq!(f32_values(&mixed[1]).await?, [10., 14., 14., 20.]);

    // A shared scalar weight takes a full sum, or a fill for zero batches.
    let scale = Tensor::from_slice_on(&[2f32], &[1, 1], &owner).await?.with_grad()?;
    for batches in [0, 3] {
        let input = Tensor::from_slice_on(&vec![3f32; batches], &[batches, 1, 1], &owner).await?;
        let grads = backward(&input.matmul(&scale, None).await?, None, BackwardMode::Detached).await?;
        assert_eq!(f32_values(grads.get(&scale)?.unwrap()).await?, [3. * batches as f32]);
    }
    // Only dW needs five batch axes: forward can fold the innermost
    // batch into rows, and dX reads the contiguous cotangent.
    let view = Tensor::from_slice_on(&[1f32; 342], &[342], &owner)
        .await?
        .view(
            DynLayout::strided(&[2, 2, 2, 2, 2, 1, 1], &[256, 64, 16, 4, 1, 1, 1])?,
            0,
        )?
        .with_grad()?;
    let fixed = scale.detach();
    let y = view.matmul(&fixed, None).await?;
    let grads = backward(&y, None, BackwardMode::Detached).await?;
    assert_eq!(f32_values(grads.get(&view)?.unwrap()).await?, [2.; 32]);
    // Reversing the five equal batch axes prevents folding until the
    // cotangent or direction is packed. Keep implicit transfers disabled.
    let reversed = y.detach().permute([4, 3, 2, 1, 0, 5, 6])?;
    let configured = clumsy_tensor::operation::linalg::gemm(&view, &fixed, policy).await?;
    let right_input = y.detach().with_grad()?;
    let right = fixed.matmul(&right_input, None).await?;
    for (product, input) in [(&y, &view), (&configured, &view), (&right, &right_input)] {
        let grads = backward(product, Some(&reversed), BackwardMode::Detached).await?;
        assert_eq!(f32_values(grads.get(input)?.unwrap()).await?, [4.; 32]);
    }
    let tangent = jvp(&[&y], &[&view], &[&reversed], Reject).await?;
    assert_eq!(f32_values(&tangent[0]).await?, [4.; 32]);
    // The prospective weight adjoint must still fit before recording.
    let _permit = clumsy_tensor::transfer::auto_transfer_scope(true);
    let error = view.matmul(&scale, None).await.unwrap_err();
    assert!(error.is::<UnsupportedOperation>(), "{error:#}");

    // A scalar view costs one word. Its dense zero-batch adjoint would
    // need 2^31 bytes, or even 2^32 elements. Don't allocate either one.
    let empty = Tensor::from_slice_on::<f32>(&[], &[0, 1, 65536], &owner).await?;
    for columns in [8192, 65536] {
        let weight = scale.detach().broadcast_as(&[65536, columns])?.with_grad()?;
        let error = empty.matmul(&weight, None).await.unwrap_err();
        assert_eq!(
            error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
            "clumsy_fill_u32"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_f32_products_decode_scaled_weights_at_the_requested_precision() -> Result<()> {
    use clumsy_compute::encoding::ScaledF8E4M3FN;
    use clumsy_tensor::Fp8Scale;

    let owner = device()?;
    log_shaders(&owner, &["data", "nn"]);
    let x = Tensor::from_slice(&[1f32, -2., 0.5, 2., 4., 0.25], &[2, 3])?;
    // Exactly representable in F32 but not F16 or BF16.
    let scale = 0.25 + 1. / 8192.;
    let weight = clumsy_tensor::quantized::quantize_with::<ScaledF8E4M3FN>(
        &Tensor::from_slice(&[1f32, 2., 4., -8., 6., -3.], &[2, 3])?,
        Fp8Scale::Value(scale),
    )
    .await?
    .permute(&[1, 0])?;
    for (activation, reconstruction) in [
        (DType::F32, DType::F32),
        (DType::F32, DType::F16),
        (DType::F16, DType::F16),
        (DType::F16, DType::BF16),
        (DType::BF16, DType::F32),
    ] {
        let x = x.to_dtype(activation).await?;
        let weight = weight.with_dequant_dtype(reconstruction)?;
        let product = x
            .to_device(&owner)
            .await?
            .matmul(&weight.to_device(&owner).await?, None)
            .await?;
        assert_eq!(product.dtype(), activation);
        assert!(product.device().same_device(&owner.as_ref()));
        assert_eq!(
            to_le_bytes(&product).await?,
            to_le_bytes(&x.matmul(&weight, None).await?).await?
        );
    }
    let codes = Tensor::from_slice_on(&[1u32; 3], &[1, 3], &owner).await?;
    let error = codes.matmul(&weight.to_device(&owner).await?, None).await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<TensorError>(),
        Some(TensorError::UnsupportedOperation { dtype: DType::U32, .. })
    ));
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_narrow_matmul_preserves_the_requested_accumulator() -> Result<()> {
    use clumsy_tensor::Gemm;

    let owner = device()?;
    log_shaders(&owner, &["nn"]);
    // The middle term in 2048 + 1 - 2048 disappears in an F16 accumulator.
    // Cross both tile edges and leave the last storage word partly filled.
    let left = Tensor::from_slice(&[64f32, 1., 64.].repeat(65), &[65, 3])?;
    let right = Tensor::from_slice(&[32f32, 1., -32.].repeat(131), &[131, 3])?;
    for dtype in [DType::F16, DType::F8E4M3FN, DType::F8E5M2] {
        let lhs = left.to_dtype(dtype).await?.to_device(&owner).await?;
        let rhs = right.to_dtype(dtype).await?.to_device(&owner).await?.transpose(0, 1)?;
        let product = clumsy_tensor::operation::linalg::gemm(&lhs, &rhs, Gemm::default()).await?;
        assert!(product.device().same_device(&owner.as_ref()));
        assert_eq!(product.shape(), [65, 131]);
        assert_eq!(product.dtype(), dtype);
        let host = product.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
        assert!(host.as_slice::<f32>()?.iter().all(|&v| v == 1.), "{dtype:?}");
        let half = Gemm {
            reduced_accumulator_precision: true,
            ..Gemm::default()
        };
        let error = clumsy_tensor::operation::linalg::gemm(&lhs, &rhs, half)
            .await
            .unwrap_err();
        assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_narrow_matmul_backward_reduces_before_rounding() -> Result<()> {
    use DType::{
        BF16 as Narrow,
        F32,
    };
    use clumsy_kernels::data::cast::CastKernel;

    let owner = device()?;
    log_shaders(&owner, &["nn", "data", "reduce"]);
    // Each input broadcasts one axis. The left cast must pack pitched
    // rows, while the right cast reads directly from a nonzero offset.
    let x = Tensor::from_slice(&[99f32, 1., 2., 99., -1., 4.], &[6])?;
    let w = Tensor::from_slice(&[99f32, 5., 6., 7., 8.], &[5])?;
    let expected = Tensor::from_slice(&[17f32, 23., 19., 25.], &[2, 2, 1, 1])?;
    for (primal, dx, dw, dy) in [
        (Narrow, F32, F32, F32),
        (Narrow, F32, Narrow, F32),
        (Narrow, Narrow, Narrow, Narrow),
        (F32, Narrow, Narrow, F32),
        (DType::F16, Narrow, Narrow, F32),
        (DType::F8E4M3FN, F32, Narrow, F32),
        (DType::F8E5M2, F32, F32, F32),
    ] {
        let x = x
            .to_dtype(primal)
            .await?
            .to_device(&owner)
            .await?
            .view(DynLayout::strided(&[2, 1, 1, 2], &[3, 2, 2, 1])?, 1)?
            .with_grad_dtype(dx)?;
        let w = w
            .to_dtype(primal)
            .await?
            .to_device(&owner)
            .await?
            .view(DynLayout::contiguous(&[1, 2, 2, 1])?, 1)?
            .with_grad_dtype(dw)?;
        let y = x.matmul(&w, None).await?;
        assert_eq!(
            to_le_bytes(&y).await?,
            to_le_bytes(&expected.to_dtype(primal).await?).await?
        );
        assert_eq!(y.gradient_spec().unwrap().dtype(), dy);
        // The first dW value is 1 + 2^-8 minus 1. Narrowing each batch
        // separately would erase the residual even with an F32 seed.
        let first = if dy == F32 { 1. + 1. / 256. } else { 1. };
        let seed = Tensor::from_slice_on(&[first, 1f32, 2., 4.], &[2, 2, 1, 1], &owner)
            .await?
            .to_dtype(dy)
            .await?
            .transpose(0, 1)?;
        let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        for (leaf, dtype, expected) in [
            (&x, dx, [first * 5. + 14., first * 6. + 16., 33., 38.]),
            (&w, dw, [first - 1., first * 2. + 4., -2., 20.]),
        ] {
            let grad = grads.get(leaf)?.unwrap();
            assert!(grad.device().same_device(&owner.as_ref()));
            assert_eq!(grad.shape(), leaf.shape());
            assert_eq!(grad.dtype(), dtype);
            let expected = expected.map(|v| if dtype == Narrow { BF16::from_f32(v).to_f32() } else { v });
            assert_eq!(f32_values(&grad.to_dtype(F32).await?).await?, expected);
        }
        assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
    }

    // No forward output and no dX elements, but backward would still
    // widen the saved scalar view to a dense 2^31-byte matrix.
    let empty = Tensor::from_slice_on::<BF16>(&[], &[0, 1, 65536], &owner)
        .await?
        .with_grad()?;
    let weight = Tensor::from_slice_on(&[BF16::from_f32(1.)], &[1, 1], &owner)
        .await?
        .broadcast_as(&[65536, 8192])?;
    let _permit = clumsy_tensor::transfer::auto_transfer_scope(true);
    let error = empty.matmul(&weight, None).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<UnsupportedOperation>().unwrap().operation,
        <BF16 as CastKernel<f32>>::KERNEL.name()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a hardware WGPU adapter and CLUMSY_DEVICE=wgpu"]
async fn wgpu_bf16_products_run_the_nn_family_entry() -> Result<()> {
    let owner = device()?;
    let value = |seed: usize| BF16::from_f32(((seed * 7 + 3) % 33) as f32 * 0.25 - 4.);
    async fn bits(tensor: &Tensor) -> Result<Vec<u16>> {
        let host = tensor.to_device(&Device::Cpu).await?;
        Ok(host.as_slice::<BF16>()?.iter().map(|value| value.to_bits()).collect())
    }
    // One exact tile, edges in every direction, a fragment of one tile,
    // several tiles and panels, and an empty contraction, which is zeros.
    for (m, n, k) in [
        (64usize, 128usize, 16usize),
        (48, 48, 64), // nine cooperative tiles: multiple K panels and a singleton tail
        (70, 131, 37),
        (3, 5, 7),
        (129, 257, 64),
        (1, 9, 1028),
        (4, 6, 0),
    ] {
        let a: Vec<BF16> = (0..m * k).map(|at| value(at * 3 + 1)).collect();
        let b: Vec<BF16> = (0..k * n).map(|at| value(at * 5 + 2)).collect();
        // Full F32 accumulation in the contraction's order, rounded once.
        let expected: Vec<u16> = (0..m * n)
            .map(|at| {
                let sum = (0..k).fold(0f32, |sum, p| {
                    a[at / n * k + p].to_f32().mul_add(b[p * n + at % n].to_f32(), sum)
                });
                BF16::from_f32(sum).to_bits()
            })
            .collect();
        let (host_a, host_b) = (Tensor::from_slice(&a, &[m, k])?, Tensor::from_slice(&b, &[k, n])?);
        assert_eq!(
            bits(&host_a.matmul(&host_b, None).await?).await?,
            expected,
            "cpu {m}x{n}x{k}"
        );
        let (lhs, rhs) = (host_a.to_device(&owner).await?, host_b.to_device(&owner).await?);
        // Dense row-major operands take the staged tile.
        let product = lhs.matmul(&rhs, None).await?;
        assert!(product.device().same_device(&owner.as_ref()));
        assert_eq!(product.layout().dims().collect::<Vec<_>>(), [m, n]);
        assert_eq!(bits(&product).await?, expected, "tile {m}x{n}x{k}");
        if k == 0 {
            continue;
        }
        // Fast can use cooperative matrices for whole tiles or GEMV for one
        // aligned row. These dyadic products sum exactly in any order.
        let transposed: Vec<BF16> = (0..n * k).map(|at| b[at % k * n + at / k]).collect();
        let stored = Tensor::from_slice_on(&transposed, &[n, k], &owner).await?;
        let product = lhs.matmul(&stored.permute(&[1, 0])?, None).await?;
        assert_eq!(bits(&product).await?, expected, "transposed {m}x{n}x{k}");
        let pitch = k + 3;
        let mut pitched = vec![value(0); 5 + m * pitch];
        for (row, values) in a.chunks(k).enumerate() {
            pitched[5 + row * pitch..][..k].copy_from_slice(values);
        }
        let buffer = Tensor::from_slice_on(&pitched, &[pitched.len()], &owner).await?;
        let view = buffer.view(DynLayout::strided(&[m, k], &[pitch, 1])?, 5)?;
        let product = view.matmul(&rhs, None).await?;
        assert_eq!(bits(&product).await?, expected, "pitched {m}x{n}x{k}");
        if m == 1 {
            // The five-element offset rules out packed loads, even on a
            // naturally aligned allocation. Keep the general dot available.
            let product = view.matmul(&stored.permute(&[1, 0])?, None).await?;
            assert_eq!(bits(&product).await?, expected, "unaligned transposed");
        }
        assert_eq!(
            bits(&lhs).await?,
            a.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
        );
    }
    // An empty output launches nothing.
    let none = Tensor::from_slice_on(&[] as &[BF16], &[0, 3], &owner).await?;
    let some = Tensor::from_slice_on(&[value(1); 12], &[3, 4], &owner).await?;
    let empty = none.matmul(&some, None).await?;
    assert_eq!(empty.layout().dims().collect::<Vec<_>>(), [0, 4]);
    // Batches: a stack of rows against one matrix, which is one product with
    // more rows and takes the tile; a batch in both operands; axes of which
    // each operand follows one; matrices that share the left operand; and a
    // permuted stack, whose rows do not continue from one matrix to the next.
    let filled = |dims: &[usize], seed: usize| {
        let values: Vec<BF16> = (0..dims.iter().product()).map(|at| value(at * seed + 1)).collect();
        Tensor::from_slice(&values, dims)
    };
    for (left, right, permuted) in [
        (&[2usize, 3, 70, 37][..], &[37usize, 131][..], false),
        (&[2, 3, 4, 5][..], &[2, 3, 5, 6][..], false),
        (&[2, 1, 4, 5][..], &[3, 5, 6][..], false),
        (&[4, 5][..], &[3, 5, 6][..], false),
        (&[3, 2, 4, 5][..], &[5, 6][..], true),
    ] {
        let (mut host_a, host_b) = (filled(left, 3)?, filled(right, 5)?);
        let (mut lhs, rhs) = (host_a.to_device(&owner).await?, host_b.to_device(&owner).await?);
        if permuted {
            host_a = host_a.permute(&[1, 0, 2, 3])?;
            lhs = lhs.permute(&[1, 0, 2, 3])?;
        }
        let expected = host_a.matmul(&host_b, None).await?;
        let product = lhs.matmul(&rhs, None).await?;
        assert!(product.device().same_device(&owner.as_ref()));
        assert_eq!(
            product.layout().dims().collect::<Vec<_>>(),
            expected.layout().dims().collect::<Vec<_>>()
        );
        assert_eq!(bits(&product).await?, bits(&expected).await?, "{left:?} @ {right:?}");
    }
    // A linear layer: activations [batch, sequence, in] against a weight
    // stored [out, in] are one product with a transposed right operand.
    let (host_a, host_w) = (filled(&[2, 40, 37], 3)?, filled(&[131, 37], 5)?);
    let expected = host_a.matmul(&host_w.permute(&[1, 0])?, None).await?;
    let weight = host_w.to_device(&owner).await?.permute(&[1, 0])?;
    let product = host_a.to_device(&owner).await?.matmul(&weight, None).await?;
    assert_eq!(product.layout().dims().collect::<Vec<_>>(), [2, 40, 131]);
    assert_eq!(bits(&product).await?, bits(&expected).await?, "linear layer");
    // Five non-coalescing strides become one packed stack of rows.
    let stepped = filled(&[136_420], 3)?.to_device(&owner).await?.view(
        DynLayout::strided(&[2, 2, 2, 2, 2, 4, 5], &[102_400, 25_600, 6_400, 1_600, 400, 5, 1])?,
        0,
    )?;
    let weights = Tensor::from_slice_on(&[value(5); 30], &[5, 6], &owner).await?;
    let product = stepped.matmul(&weights, None).await?;
    let expected = stepped
        .to_device(&Device::Cpu)
        .await?
        .matmul(&weights.to_device(&Device::Cpu).await?, None)
        .await?;
    assert!(product.device().same_device(&owner.as_ref()));
    assert_eq!(bits(&product).await?, bits(&expected).await?);
    // Packing does not expand alternating broadcasts.
    let left = filled(&[1, 2, 1, 2, 1, 4, 5], 3)?.to_device(&owner).await?;
    let right = filled(&[2, 1, 2, 1, 2, 5, 6], 5)?.to_device(&owner).await?;
    let tracked = Tensor::from_slice_on(&[value(3); 9], &[3, 3], &owner)
        .await?
        .with_grad_dtype(DType::F64)?;
    for error in [
        left.matmul(&right, None).await.unwrap_err(),
        tracked.matmul(&some, None).await.unwrap_err(),
    ] {
        assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    }
    // With implicit transfers permitted the CPU computes a product that has
    // no launch and the result lands on the device. A tracked input keeps
    // its refusal.
    let _scope = clumsy_tensor::transfer::auto_transfer_scope(true);
    let expected = left
        .to_device(&Device::Cpu)
        .await?
        .matmul(&right.to_device(&Device::Cpu).await?, None)
        .await?;
    let product = left.matmul(&right, None).await?;
    assert!(product.device().same_device(&owner.as_ref()));
    assert_eq!(
        bits(&product).await?,
        bits(&expected).await?,
        "five batch axes on the CPU"
    );
    let error = tracked.matmul(&some, None).await.unwrap_err();
    assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    Ok(())
}

/// Arbitrary blocks in which no pair of bytes reads as an infinite or NaN
/// half, which is all the GGML formats' validation asks.
#[cfg(feature = "ggml")]
fn arbitrary_blocks(bytes: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9u32;
    let mut payload: Vec<u8> = (0..bytes)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    for pair in payload.as_chunks_mut::<2>().0 {
        if pair[1] & 0x7c == 0x7c {
            pair[1] &= !0x40;
        }
    }
    payload
}

/// A GGML weight on the device decodes to dense BF16 there, through the
/// format's own entry, into the bits the CPU decodes: the whole weight and a
/// slab of its rows as runs of blocks, and a column slice and a transposed
/// view through the axes their packet carries.
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires a WGPU adapter"]
async fn wgpu_dequantize_decodes_ggml_weights_like_the_cpu() -> Result<()> {
    use clumsy_tensor::QuantizedFormat;
    let owner = device()?;
    // A row of a weight is whole blocks of 256 values, or of Q8_0's 32.
    let (out, hidden) = (6usize, 256usize);
    for format in [
        QuantizedFormat::Q8_0,
        QuantizedFormat::IQ1_S,
        QuantizedFormat::IQ1_M,
        QuantizedFormat::IQ2_XXS,
        QuantizedFormat::IQ2_XS,
        QuantizedFormat::IQ2_S,
        QuantizedFormat::IQ3_XXS,
        QuantizedFormat::IQ3_S,
        QuantizedFormat::IQ4_XS,
        QuantizedFormat::Q2_K,
        QuantizedFormat::Q4_K,
        QuantizedFormat::Q5_K,
        QuantizedFormat::Q6_K,
    ] {
        let bytes = arbitrary_blocks(format.bytes_for_shape(&[out, hidden])?);
        let encoded = clumsy_tensor::quantized::from_encoded_format(format, &bytes, &Device::Cpu)
            .await?
            .reshape(&[out, hidden])?
            .with_dequant_dtype(DType::BF16)?;
        let moved = encoded.to_device(&owner).await?;
        let views: [(&str, fn(&Tensor) -> Result<Tensor>); 5] = [
            ("whole", |weight| Ok(weight.clone())),
            ("rows", |weight| weight.narrow(0, 2, 3)),
            // Consecutive values that start and end inside a block.
            ("run", |weight| weight.reshape(&[weight.numel()])?.narrow(0, 5, 700)),
            ("columns", |weight| weight.narrow(1, 37, 101)),
            ("transposed", |weight| weight.permute(&[1, 0])),
        ];
        for (name, view) in views {
            let expected = clumsy_tensor::quantized::dequantize::<BF16>(&view(&encoded)?).await?;
            let decoded = clumsy_tensor::quantized::dequantize::<BF16>(&view(&moved)?).await?;
            assert!(decoded.device().same_device(&owner.as_ref()));
            assert!(decoded.quantization().is_none());
            assert_eq!(
                decoded.layout().dims().collect::<Vec<_>>(),
                expected.layout().dims().collect::<Vec<_>>()
            );
            let host = decoded.to_device(&Device::Cpu).await?;
            let bits = |tensor: &Tensor| -> Result<Vec<u16>> {
                Ok(tensor.as_slice::<BF16>()?.iter().map(|value| value.to_bits()).collect())
            };
            assert_eq!(bits(&host)?, bits(&expected)?, "{} {name}", format.name());
        }
    }
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires a WGPU adapter"]
async fn wgpu_ggml_reconstruction_and_mixed_products() -> Result<()> {
    use clumsy_tensor::QuantizedFormat;
    let owner = device()?;
    log_shaders(&owner, &["ggml", "data", "nn"]);
    let (out, hidden) = (6usize, 256usize);
    let bytes = arbitrary_blocks(QuantizedFormat::Q4_K.bytes_for_shape(&[out, hidden])?);
    let encoded = clumsy_tensor::quantized::from_encoded_format(QuantizedFormat::Q4_K, &bytes, &Device::Cpu)
        .await?
        .reshape(&[out, hidden])?;
    let moved = encoded.to_device(&owner).await?;
    let decoded = clumsy_tensor::quantized::dequantize::<f32>(&moved).await?;
    assert!(decoded.device().same_device(&owner.as_ref()));
    assert_eq!(
        to_le_bytes(&decoded).await?,
        to_le_bytes(&clumsy_tensor::quantized::dequantize::<f32>(&encoded).await?).await?
    );
    assert_eq!(
        to_le_bytes(&clumsy_tensor::quantized::dequantize::<F16>(&moved).await?).await?,
        to_le_bytes(&clumsy_tensor::quantized::dequantize::<F16>(&encoded).await?).await?
    );
    // A non-contiguous seven-axis view exceeds the decoder's inline packet.
    let view = |w: &Tensor| w.reshape(&[2, 2, 2, 2, 2, 2, 24])?.permute(&[1, 0, 2, 3, 4, 5, 6]);
    let error = clumsy_tensor::quantized::dequantize::<f32>(&view(&moved)?)
        .await
        .unwrap_err();
    assert!(error.downcast_ref::<UnsupportedOperation>().is_some(), "{error:#}");
    assert!(format!("{error:#}").contains("set_auto_transfer(true)"), "{error:#}");
    let decoded = {
        let _scope = clumsy_tensor::transfer::auto_transfer_scope(true);
        clumsy_tensor::quantized::dequantize::<f32>(&view(&moved)?).await?
    };
    assert!(decoded.device().same_device(&owner.as_ref()));
    assert_eq!(
        to_le_bytes(&decoded).await?,
        to_le_bytes(&clumsy_tensor::quantized::dequantize::<f32>(&view(&encoded)?).await?).await?
    );

    let (out, hidden) = (8usize, 256usize);
    let bytes = arbitrary_blocks(QuantizedFormat::Q8_0.bytes_for_shape(&[out, hidden])?);
    let host = clumsy_tensor::quantized::from_encoded_format(QuantizedFormat::Q8_0, &bytes, &Device::Cpu)
        .await?
        .reshape(&[out, hidden])?;
    let moved = host.to_device(&owner).await?.permute(&[1, 0])?;
    // Compare against the dense reconstruction. An encoded CPU product can
    // additionally quantize the activation to Q8_1, unlike this route.
    for (activation, reconstruction) in [(DType::F32, DType::BF16), (DType::BF16, DType::F32)] {
        let values = (0..5 * hidden)
            .map(|at| (at % 23) as f32 * 0.5 - 5.)
            .collect::<Vec<_>>();
        let x = Tensor::from_slice(&values, &[5, hidden])?.to_dtype(activation).await?;
        let weight = match reconstruction {
            DType::BF16 => {
                clumsy_tensor::quantized::dequantize::<BF16>(&host)
                    .await?
                    .to_dtype(DType::F32)
                    .await?
            }
            _ => clumsy_tensor::quantized::dequantize::<f32>(&host).await?,
        };
        let expected = x
            .to_dtype(DType::F32)
            .await?
            .matmul(&weight.permute(&[1, 0])?, None)
            .await?
            .to_dtype(activation)
            .await?;
        let product = x
            .to_device(&owner)
            .await?
            .matmul(&moved.with_dequant_dtype(reconstruction)?, None)
            .await?;
        assert!(product.device().same_device(&owner.as_ref()));
        assert_eq!(product.dtype(), activation);
        assert_eq!(to_le_bytes(&product).await?, to_le_bytes(&expected).await?);
    }
    Ok(())
}

/// BF16 activations against GGML weights reconstructed as BF16: each weight
/// decodes through its format's entry and the dense product takes the values,
/// with the weight as a linear layer keeps it, `[out, in]` read transposed,
/// and stored `[in, out]`.
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires a WGPU adapter"]
async fn wgpu_bf16_products_decode_ggml_weights() -> Result<()> {
    use clumsy_tensor::QuantizedFormat;
    let owner = device()?;
    let value = |seed: usize| BF16::from_f32(((seed * 7 + 3) % 33) as f32 * 0.25 - 4.);
    async fn bits(tensor: &Tensor) -> Result<Vec<u16>> {
        let host = tensor.to_device(&Device::Cpu).await?;
        Ok(host.as_slice::<BF16>()?.iter().map(|value| value.to_bits()).collect())
    }
    let filled = |dims: &[usize], seed: usize| {
        let values: Vec<BF16> = (0..dims.iter().product()).map(|at| value(at * seed + 1)).collect();
        Tensor::from_slice(&values, dims)
    };
    // Arbitrary blocks in which no pair of bytes reads as an infinite or NaN
    // half, which is all the formats' validation asks.
    let blocks = |bytes: usize| {
        let mut state = 0x9e37_79b9u32;
        let mut payload: Vec<u8> = (0..bytes)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        for pair in payload.as_chunks_mut::<2>().0 {
            if pair[1] & 0x7c == 0x7c {
                pair[1] &= !0x40;
            }
        }
        payload
    };
    // A row of a weight is whole blocks of 256 values, or of Q8_0's 32.
    let (out, hidden) = (8usize, 256usize);
    for format in [
        QuantizedFormat::Q8_0,
        QuantizedFormat::IQ1_S,
        QuantizedFormat::IQ1_M,
        QuantizedFormat::IQ2_XXS,
        QuantizedFormat::IQ2_XS,
        QuantizedFormat::IQ2_S,
        QuantizedFormat::IQ3_XXS,
        QuantizedFormat::IQ3_S,
        QuantizedFormat::IQ4_XS,
        QuantizedFormat::Q2_K,
        QuantizedFormat::Q4_K,
        QuantizedFormat::Q5_K,
        QuantizedFormat::Q6_K,
    ] {
        let bytes = blocks(format.bytes_for_shape(&[out, hidden])?);
        let encoded = clumsy_tensor::quantized::from_encoded_format(format, &bytes, &Device::Cpu)
            .await?
            .with_dequant_dtype(DType::BF16)?;
        let moved = encoded.to_device(&owner).await?;
        // One product and a stack of rows that becomes one, both against the
        // weight read transposed, and a product against it read row-major.
        for (dims, layer) in [
            (&[5usize, hidden][..], true),
            (&[2, 3, hidden][..], true),
            (&[5, out][..], false),
        ] {
            let host_a = filled(dims, 3)?;
            let turn = |weight: &Tensor| {
                if layer {
                    weight.reshape(&[out, hidden])?.permute(&[1, 0])
                } else {
                    weight.reshape(&[out, hidden])
                }
            };
            let expected = host_a.matmul(&turn(&encoded)?, None).await?;
            let product = host_a.to_device(&owner).await?.matmul(&turn(&moved)?, None).await?;
            assert!(product.device().same_device(&owner.as_ref()));
            assert_eq!(product.dtype(), DType::BF16);
            assert_eq!(
                product.layout().dims().collect::<Vec<_>>(),
                expected.layout().dims().collect::<Vec<_>>()
            );
            assert_eq!(
                bits(&product).await?,
                bits(&expected).await?,
                "{} {dims:?}",
                format.name()
            );
        }
    }
    Ok(())
}
