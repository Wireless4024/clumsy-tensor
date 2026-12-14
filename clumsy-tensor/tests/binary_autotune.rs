//! Qualify binary tuning through ordinary Tensor calls on exact native images.
//! Supply Add/Div F32 BINARY images in CLUMSY_TEST_KERNEL_IMAGES and run serially.
//! Fastrace is required so bypass and no-measurement assertions cannot pass vacuously.
#![cfg(all(feature = "fastrace", any(feature = "cuda", feature = "hip")))]

use clumsy_compute::ops::{
    Add,
    Div,
    Policy,
    Rounding,
};
use clumsy_kernels::{
    BINARY,
    autotune::{
        AutotunableImpl,
        TuningCache,
    },
    binary::BinaryKernel,
    binary_tuning::BinaryImpl,
};
use clumsy_tensor::{
    Device,
    DynLayout,
    NativeGraphCapture,
    Result,
    Tensor,
    TuningLevel,
    do_tuning,
    without_tuning,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_TEST_KERNEL_IMAGES to the current BINARY images under test"))?;
    let images = clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?;
    anyhow::ensure!(
        images.iter().any(|image| image.module() == BINARY.name()),
        "CLUMSY_TEST_KERNEL_IMAGES must contain a BINARY image"
    );
    Ok(images)
}

fn require_entries<Op: BinaryKernel<f32, Output = f32>>(device: &Device) -> Result<()> {
    device.with_module(&BINARY, |runtime| {
        for kernel in Op::KERNELS {
            runtime.resolve(&kernel)?;
        }
        runtime.resolve(&Op::INLINE_GRID_STRIDE1)?;
        runtime.resolve(&Op::INLINE_GRID_STRIDE2)?;
        runtime.resolve(&Op::PACKET128.ok_or_else(|| anyhow::anyhow!("F32 fixture requires a packet entry"))?)?;
        Ok(())
    })
}

fn prepare(device: &Device) -> Result<()> {
    anyhow::ensure!(
        std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
        "unset disk caching to prove a cold miss and effort upgrade"
    );
    // A stale artifact must fail here instead of silently pruning the new recipes.
    require_entries::<Add>(device)?;
    require_entries::<Div>(device)?;
    #[cfg(feature = "cuda")]
    if let Device::Cuda(owner) = device {
        owner.inspect_image(&BINARY, |source, _| {
            assert_eq!(source, clumsy_kernels::cuda::ModuleSource::SuppliedCubin);
        })?;
    }
    Ok(())
}

fn cache<I: AutotunableImpl + 'static>(device: &Device) -> Result<Rc<RefCell<TuningCache<I>>>>
where
    I::Key: 'static,
{
    Ok(match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(owner) => owner.module_tuning(&BINARY)?,
        #[cfg(feature = "hip")]
        Device::Hip(owner) => owner.module_tuning(&BINARY)?,
        _ => unreachable!(),
    }
    .cache::<I>())
}

fn counts() -> [u64; 10] {
    let c = clumsy_kernels::profiling::discovery_counters();
    [
        c.tuning_module_lookups,
        c.tuning_family_lookups,
        c.tuning_keys,
        c.tuning_candidates,
        c.tuning_fingerprints,
        c.tuning_disk_setups,
        c.tuning_disk_reads,
        c.tuning_disk_writes,
        c.tuning_timers,
        c.tuning_measurements,
    ]
}

fn no_measurements(before: [u64; 10]) {
    assert_eq!(&counts()[8..], &before[8..], "no timer creation or measured search");
}

fn reused(before: [u64; 10]) {
    let after = counts();
    assert_eq!(
        &after[..2],
        &before[..2],
        "reuse must retain the owner's typed tuning bucket"
    );
    assert_eq!(
        &after[3..],
        &before[3..],
        "a fresh invocation must reuse its winner without rebuilding candidates or timing"
    );
    assert!(
        after[2] > before[2],
        "enabled dispatch must still consult the actual invocation key"
    );
}

async fn check_output(step: &str, output: &Tensor, expected: &[f32]) -> Result<()> {
    assert!(output.layout().is_contiguous(), "{step}: output must be dense");
    let host = output.to_device(&Device::Cpu).await?;
    assert_eq!(host.as_slice::<f32>()?, expected, "{step}");
    Ok(())
}

async fn inputs(device: &Device, len: usize, bias: f32) -> Result<(Tensor, Tensor, Vec<f32>)> {
    let a: Vec<_> = (0..len).map(|i| (i % 31) as f32 - 15. + bias).collect();
    let b: Vec<_> = (0..len).map(|i| (i % 7) as f32 * 0.5).collect();
    let expected = a.iter().zip(&b).map(|(&a, &b)| a + b).collect();
    Ok((
        Tensor::from_slice_on(&a, &[len], device).await?,
        Tensor::from_slice_on(&b, &[len], device).await?,
        expected,
    ))
}

async fn captured_bypass(device: &Device, a: &Tensor, b: &Tensor, expected: &[f32]) -> Result<()> {
    let cold = counts();
    let first = without_tuning(|| a.add(b)).await?;
    let mut frame = NativeGraphCapture::record(device)?;
    drop(without_tuning(|| a.add(b)).await?);
    // SAFETY: this exclusive stream repeats the recorded operation; initialized
    // inputs remain live and provisional outputs are dropped before rebinding.
    unsafe { frame.begin_capture()? };
    let output = without_tuning(|| a.add(b)).await;
    // Cleanup from an earlier submission can first run during native capture.
    clumsy_runtime::yield_now().await;
    let graph = frame.finish();
    let output = output?;
    let mut graph = graph?;
    // SAFETY: both inputs remain valid and unchanged until the graph is dropped.
    unsafe { graph.launch()? };
    assert_eq!(counts(), cold, "cold bypass must not enroll or enter tuning");
    check_output("cold bypass", &first, expected).await?;
    check_output("captured bypass", &output, expected).await
}

#[expect(
    clippy::await_holding_refcell_ref,
    reason = "the held bucket proves nested bypass never enters enabled tuning state"
)]
async fn scoped(device: Device) -> Result<()> {
    prepare(&device)?;
    const LEN: usize = 4099;
    let (a, b, expected) = inputs(&device, LEN, 1.).await?;
    captured_bypass(&device, &a, &b, &expected).await?;

    let choices = cache::<BinaryImpl<f32, Add>>(&device)?;
    choices.borrow_mut().clear();
    let before = counts();
    let default = a.add(&b).await?;
    no_measurements(before);
    assert_eq!(
        choices.borrow().len(),
        1,
        "default policy enrolls one heuristic signature"
    );
    check_output("default heuristic", &default, &expected).await?;
    let enrolled = counts();
    for level in [TuningLevel::Plans, TuningLevel::Parameters] {
        let before = counts();
        let output = do_tuning(level, || a.add(&b)).await?;
        assert!(
            counts()[9] > before[9],
            "{level:?} upgrade must measure actual alternatives"
        );
        assert_eq!(
            &counts()[..2],
            &enrolled[..2],
            "upgrades retain the typed tuning bucket"
        );
        assert_eq!(choices.borrow().len(), 1);
        check_output("measured upgrade", &output, &expected).await?;
    }

    // Original allocations stay alive, so the changed values cannot accidentally
    // reuse their addresses. A cached recipe must bind the current operands.
    let (changed, rhs, changed_expected) = inputs(&device, LEN, 7.).await?;
    assert!(!a.shares_storage(&changed) && !b.shares_storage(&rhs));
    let before = counts();
    let fresh = changed.add(&rhs).await?;
    reused(before);
    check_output("fresh allocations at default effort", &fresh, &changed_expected).await?;
    let before = counts();
    let fresh = do_tuning(TuningLevel::Parameters, || changed.add(&rhs)).await?;
    reused(before);
    check_output("fresh allocations at measured effort", &fresh, &changed_expected).await?;
    assert_eq!(choices.borrow().len(), 1);

    let held = choices.borrow_mut();
    let before = counts();
    let output = do_tuning(TuningLevel::Parameters, || without_tuning(|| changed.add(&rhs))).await?;
    assert_eq!(counts(), before, "warm bypass must not inspect the held tuning bucket");
    assert_eq!(held.len(), 1);
    drop(held);
    check_output("nested warm bypass", &output, &changed_expected).await?;

    for (len, cold_shape) in [(LEN, false), (LEN + 2, true)] {
        let (a, b, expected) = inputs(&device, len, 13.).await?;
        // Warm ordinary resources before recording, without enrolling the cold key.
        drop(without_tuning(|| a.add(&b)).await?);
        let before = counts();
        let mut frame = NativeGraphCapture::record(&device)?;
        drop(do_tuning(TuningLevel::Parameters, || a.add(&b)).await?);
        no_measurements(before);
        if cold_shape {
            choices.borrow_mut().clear(); // Also force a miss during capture itself.
        }
        // SAFETY: replay repeats this record's exact allocation/operation sequence
        // on the exclusive stream; its provisional output was not published.
        unsafe { frame.begin_capture()? };
        let output = do_tuning(TuningLevel::Parameters, || a.add(&b)).await;
        let graph = frame.finish();
        let output = output?;
        let mut graph = graph?;
        // SAFETY: unchanged initialized inputs outlive both ordered graph launches.
        unsafe {
            graph.launch()?;
            graph.launch()?;
        }
        no_measurements(before);
        assert_eq!(choices.borrow().len(), 1);
        check_output(
            if cold_shape { "capture miss" } else { "capture hit" },
            &output,
            &expected,
        )
        .await?;
    }
    device.synchronize().await
}

async fn configurations(device: Device) -> Result<()> {
    prepare(&device)?;
    let choices = cache::<BinaryImpl<f32, Div>>(&device)?;
    choices.borrow_mut().clear();
    let values: Vec<_> = (0..259).map(|i| (i % 31) as f32 - 15.).collect();
    let divisors: Vec<_> = (0..259).map(|i| if i % 2 == 0 { 2. } else { -4. }).collect();
    let a = Tensor::from_slice_on(&values, &[values.len()], &device).await?;
    let b = Tensor::from_slice_on(&divisors, &[divisors.len()], &device).await?;
    let expected: Vec<_> = values.iter().zip(&divisors).map(|(&a, &b)| a / b).collect();
    // Floating quotient rounding is intentionally ignored by arithmetic, but all
    // declared configuration fields must still distinguish exact tuning records.
    let operations = [
        Div(Policy::Full, Rounding::Default),
        Div(Policy::Approx, Rounding::Default),
        Div(Policy::Full, Rounding::Floor),
        Div(Policy::Full, Rounding::Ceil),
    ];
    for (index, op) in operations.iter().enumerate() {
        let before = counts();
        let output = do_tuning(TuningLevel::Parameters, || a.map_binary(&b, op)).await?;
        assert!(
            counts()[9] > before[9],
            "a distinct Div configuration must search its own key"
        );
        assert_eq!(choices.borrow().len(), index + 1);
        check_output("Div configuration", &output, &expected).await?;
    }
    let changed: Vec<_> = values.iter().map(|value| value * 2.).collect();
    let changed = Tensor::from_slice_on(&changed, &[values.len()], &device).await?;
    let rhs = Tensor::from_slice_on(&divisors, &[divisors.len()], &device).await?;
    let expected: Vec<_> = expected.iter().map(|value| value * 2.).collect();
    for op in operations.iter().rev() {
        let before = counts();
        let output = do_tuning(TuningLevel::Parameters, || changed.map_binary(&rhs, op)).await?;
        reused(before);
        assert_eq!(choices.borrow().len(), operations.len());
        check_output("rebound Div configuration", &output, &expected).await?;
    }
    device.synchronize().await
}

struct LayoutCase {
    name: &'static str,
    lhs: Tensor,
    rhs: Tensor,
    expected: Vec<f32>,
}

fn layout_cases() -> Result<Vec<LayoutCase>> {
    let values: Vec<_> = (0..2048).map(|i| (i % 31) as f32 - 15.).collect();
    let rhs: Vec<_> = (0..1027).map(|i| (i % 7) as f32).collect();
    let mut cases = vec![LayoutCase {
        name: "contiguous packet tail",
        lhs: Tensor::from_slice(&values[..1027], &[1027])?,
        rhs: Tensor::from_slice(&rhs, &[1027])?,
        expected: values[..1027].iter().zip(&rhs).map(|(&a, &b)| a + b).collect(),
    }];
    let (rows, cols) = (17, 33);
    let len = rows * cols;
    cases.push(LayoutCase {
        name: "transpose",
        lhs: Tensor::from_slice(&values[..len], &[cols, rows])?.permute(&[1, 0])?,
        rhs: Tensor::from_slice(&rhs[..len], &[rows, cols])?,
        expected: (0..len).map(|i| values[i % cols * rows + i / cols] + rhs[i]).collect(),
    });
    cases.push(LayoutCase {
        name: "row broadcast",
        lhs: Tensor::from_slice(&values[..len], &[rows, cols])?,
        rhs: Tensor::from_slice(&rhs[..cols], &[cols])?,
        expected: (0..len).map(|i| values[i] + rhs[i % cols]).collect(),
    });
    cases.push(LayoutCase {
        name: "scalar broadcast",
        lhs: Tensor::from_slice(&values[..len], &[rows, cols])?,
        rhs: Tensor::from_slice(&[3.5f32], &[])?,
        expected: values[..len].iter().map(|value| value + 3.5).collect(),
    });
    cases.push(LayoutCase {
        name: "strided source and offset operands",
        lhs: Tensor::from_slice(&values, &[values.len()])?.view(DynLayout::strided(&[rows, cols], &[71, 2])?, 1)?,
        rhs: Tensor::from_slice(&rhs, &[rhs.len()])?.view(DynLayout::contiguous(&[rows, cols])?, 3)?,
        expected: (0..len)
            .map(|i| values[1 + i / cols * 71 + i % cols * 2] + rhs[3 + i])
            .collect(),
    });
    let dims = [2; 7];
    let strides = [729, 243, 81, 27, 9, 3, 1];
    let lhs = Tensor::from_slice(&values, &[values.len()])?.view(DynLayout::strided(&dims, &strides)?, 1)?;
    let right = Tensor::from_slice(&rhs[..128], &dims)?;
    assert!(
        !clumsy_kernels::binary::prepare(lhs.layout(), right.layout())?
            .metadata()
            .is_empty(),
        "the high-rank fixture must exercise external metadata"
    );
    cases.push(LayoutCase {
        name: "external high-rank metadata",
        lhs,
        rhs: right,
        expected: (0..128)
            .map(|i| {
                let source = 1 + strides
                    .iter()
                    .enumerate()
                    .map(|(axis, stride)| ((i >> (6 - axis)) & 1) * stride)
                    .sum::<usize>();
                values[source] + rhs[i]
            })
            .collect(),
    });
    cases.push(LayoutCase {
        name: "empty broadcast",
        lhs: Tensor::from_slice::<f32>(&[], &[0, 3])?,
        rhs: Tensor::from_slice(&[1f32, 2., 3.], &[3])?,
        expected: Vec::new(),
    });
    Ok(cases)
}

async fn layouts(device: Device) -> Result<()> {
    prepare(&device)?;
    cache::<BinaryImpl<f32, Add>>(&device)?.borrow_mut().clear();
    for case in layout_cases()? {
        // Transfers preserve each source's layout and offset; expected values use
        // independent logical-coordinate indexing of the original host arrays.
        let lhs = case.lhs.to_device(&device).await?;
        let rhs = case.rhs.to_device(&device).await?;
        let ordinary = without_tuning(|| lhs.add(&rhs)).await?;
        let tuned = do_tuning(TuningLevel::Parameters, || lhs.add(&rhs)).await?;
        assert!(ordinary.layout().dims().eq(case.lhs.layout().dims()), "{}", case.name);
        assert_eq!(ordinary.layout(), tuned.layout(), "{}", case.name);
        check_output(case.name, &ordinary, &case.expected).await?;
        check_output(case.name, &tuned, &case.expected).await?;
    }
    let (lhs, _, _) = inputs(&device, 131, 2.).await?;
    let expected: Vec<_> = (0..131).map(|i| ((i % 31) as f32 - 13.) * 2.).collect();
    let output = do_tuning(TuningLevel::Parameters, || lhs.add(&lhs)).await?;
    check_output("readonly input alias", &output, &expected).await?;
    device.synchronize().await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA memory pools and an exact Add/Div F32 BINARY image"]
async fn cuda_binary_submission_behind_queued_work() -> Result<()> {
    let device = Device::cuda_with_images(0, images()?)?;
    prepare(&device)?;
    let Device::Cuda(owner) = &device else { unreachable!() };
    assert_eq!(
        owner.context().capabilities().allocation,
        clumsy_gpu_driver::AllocationKind::StreamOrdered
    );
    const LEN: usize = 8 * 1024 * 1024;
    let load = Tensor::from_slice_on(&vec![1f32; LEN], &[LEN], &device).await?;
    let cases = layout_cases()?;
    for name in ["contiguous packet tail", "transpose", "external high-rank metadata"] {
        let case = cases.iter().find(|case| case.name == name).unwrap();
        let lhs = case.lhs.to_device(&device).await?;
        let rhs = case.rhs.to_device(&device).await?;
        let external = !clumsy_kernels::binary::prepare(lhs.layout(), rhs.layout())?
            .metadata()
            .is_empty();
        assert_eq!(external, name == "external high-rank metadata");
        let warm = lhs.add(&rhs).await?;
        check_output(case.name, &warm, &case.expected).await?;
        // The marker, not a wall-clock threshold, tells us whether a peer
        // got a turn before the stream drained.
        for _ in 0..64 {
            drop(load.add(&load).await?);
        }
        let marker = owner.stream().record_event()?;
        assert!(!marker.query()?, "fixture needs pending stream work");
        let (output, drained) = futures_util::future::join(lhs.add(&rhs), async { marker.query() }).await;
        let output = output?;
        let blocking = external && owner.completion_mode() == clumsy_tensor::CompletionMode::Blocking;
        assert_eq!(drained?, blocking, "{name}: stream state at peer poll");
        assert_eq!(marker.query()?, blocking, "{name}: stream state when add returned");
        if external {
            // Start a flat capture before any readback gives the upload task a turn.
            let doubled: Vec<_> = case.rhs.as_slice::<f32>()?.iter().map(|x| x + x).collect();
            captured_bypass(&device, &rhs, &rhs, &doubled).await?;
            captured_bypass(&device, &lhs, &rhs, &case.expected).await?;
        }
        check_output(name, &output, &case.expected).await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an exact Add/Div F32 BINARY image"]
fn cuda_external_axes_across_runtime_shutdown() -> Result<()> {
    use clumsy_runtime::block_on_bare;
    let device = Device::cuda_with_images(0, images()?)?;
    prepare(&device)?;
    let case = layout_cases()?
        .into_iter()
        .find(|case| case.name == "external high-rank metadata")
        .unwrap();
    let lhs = block_on_bare(case.lhs.to_device(&device))?;
    let rhs = block_on_bare(case.rhs.to_device(&device))?;
    // Exit immediately after submission, before the cleanup task gets a turn.
    let output = clumsy_runtime::block_on(lhs.add(&rhs))?;
    block_on_bare(check_output("after shutdown", &output, &case.expected))?;
    // Same owner, but no scheduler to inherit the staging lease this time.
    let output = block_on_bare(lhs.add(&rhs))?;
    block_on_bare(check_output("bare executor", &output, &case.expected))
}

macro_rules! native_tests {
    ($feature:literal, $constructor:ident, $scoped:ident, $configurations:ident, $layouts:ident) => {
        #[cfg(feature = $feature)]
        #[clumsy_compute_macros::test]
        #[ignore = "requires exact Add/Div F32 BINARY images and an unset autotune disk cache"]
        async fn $scoped() -> Result<()> {
            scoped(Device::$constructor(0, images()?)?).await
        }
        #[cfg(feature = $feature)]
        #[clumsy_compute_macros::test]
        #[ignore = "requires exact Add/Div F32 BINARY images and an unset autotune disk cache"]
        async fn $configurations() -> Result<()> {
            configurations(Device::$constructor(0, images()?)?).await
        }
        #[cfg(feature = $feature)]
        #[clumsy_compute_macros::test]
        #[ignore = "requires exact Add/Div F32 BINARY images and an unset autotune disk cache"]
        async fn $layouts() -> Result<()> {
            layouts(Device::$constructor(0, images()?)?).await
        }
    };
}
native_tests!(
    "cuda",
    cuda_with_images,
    cuda_scoped_tuning_rebinds_and_survives_capture,
    cuda_div_configurations_have_separate_winners,
    cuda_tuned_layouts_match_logical_order
);
native_tests!(
    "hip",
    hip_with_images,
    hip_scoped_tuning_rebinds_and_survives_capture,
    hip_div_configurations_have_separate_winners,
    hip_tuned_layouts_match_logical_order
);

/// Wall-clock cost of ordinary Tensor calls, including output allocation,
/// argument/key binding, submission, output release and final GPU completion.
/// Both paths release each returned output before submitting the next call.
async fn wall_batch(
    device: &Device,
    lhs: &Tensor,
    rhs: &Tensor,
    warm_default: bool,
    calls: usize,
) -> Result<std::time::Duration> {
    device.synchronize().await?;
    let before = counts();
    let start = std::time::Instant::now();
    for _ in 0..calls {
        let output = if warm_default {
            lhs.add(rhs).await?
        } else {
            without_tuning(|| lhs.add(rhs)).await?
        };
        drop(output);
    }
    device.synchronize().await?;
    let elapsed = start.elapsed();
    if warm_default {
        reused(before);
    } else {
        assert_eq!(counts(), before, "timed bypass must leave tuning state untouched");
    }
    Ok(elapsed)
}

async fn wall_timing(device: Device) -> Result<()> {
    prepare(&device)?;
    let choices = cache::<BinaryImpl<f32, Add>>(&device)?;
    const CALLS: usize = 32;
    const ROUNDS: usize = 3;
    for len in [1027, 1024 * 1024] {
        let (lhs, rhs, expected) = inputs(&device, len, 3.).await?;
        // Upload and the ordinary correctness check finish before either clock.
        let ordinary = without_tuning(|| lhs.add(&rhs)).await?;
        check_output("wall timing ordinary", &ordinary, &expected).await?;
        drop(ordinary);
        choices.borrow_mut().clear();
        device.synchronize().await?;
        let before = counts();
        let start = std::time::Instant::now();
        let tuned = do_tuning(TuningLevel::Parameters, || lhs.add(&rhs)).await?;
        device.synchronize().await?;
        let first_parameters_ms = start.elapsed().as_secs_f64() * 1000.;
        assert!(
            counts()[9] > before[9],
            "the first Parameters call must measure this cache miss"
        );
        check_output("wall timing first Parameters", &tuned, &expected).await?;
        drop(tuned);

        let before = counts();
        let warm = lhs.add(&rhs).await?;
        reused(before);
        check_output("wall timing warm default", &warm, &expected).await?;
        drop(warm);

        let mut bypass_us = [0.; ROUNDS];
        let mut warm_default_us = [0.; ROUNDS];
        for round in 0..ROUNDS {
            let order = if round % 2 == 0 { [false, true] } else { [true, false] };
            for warm_default in order {
                let elapsed = wall_batch(&device, &lhs, &rhs, warm_default, CALLS).await?;
                let us_per_call = elapsed.as_secs_f64() * 1_000_000. / CALLS as f64;
                if warm_default {
                    warm_default_us[round] = us_per_call;
                } else {
                    bypass_us[round] = us_per_call;
                }
            }
        }
        let mut bypass_sorted = bypass_us;
        let mut warm_default_sorted = warm_default_us;
        bypass_sorted.sort_by(f64::total_cmp);
        warm_default_sorted.sort_by(f64::total_cmp);
        println!(
            "BINARY_TENSOR_WALL len={len} calls_per_batch={CALLS} rounds={ROUNDS} \
             first_parameters_ms={first_parameters_ms:.6} \
             bypass_us_per_call={bypass_us:?} warm_default_us_per_call={warm_default_us:?} \
             bypass_median_us={:.6} warm_default_median_us={:.6} output_release=each_call",
            bypass_sorted[ROUNDS / 2],
            warm_default_sorted[ROUNDS / 2],
        );
    }
    device.synchronize().await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "bounded Tensor wall timing; requires exact Add/Div F32 images and an unset autotune disk cache"]
async fn cuda_tensor_wall_timing() -> Result<()> {
    wall_timing(Device::cuda_with_images(0, images()?)?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "bounded Tensor wall timing; requires exact Add/Div F32 images and an unset autotune disk cache"]
async fn hip_tensor_wall_timing() -> Result<()> {
    wall_timing(Device::hip_with_images(0, images()?)?).await
}
