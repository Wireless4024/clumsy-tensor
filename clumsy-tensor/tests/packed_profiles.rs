//! Sparse packed profiles on native devices, using the supplied GGML/NN/DATA images.
//! Run explicitly with fastrace and no disk cache. Held-out timings include every
//! pack/compute/reduction stage, with resident inputs and prepared scratch.
#![cfg(all(feature = "ggml", feature = "fastrace", any(feature = "cuda", feature = "hip")))]

use clumsy_compute::{
    DType,
    DynLayout,
    F16,
    encoding::QuantizedFormat,
};
use clumsy_gpu_driver::{
    GpuBackend,
    Stream,
};
use clumsy_kernels::{
    GGML,
    ModuleRuntime,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        Measurement,
        NativeMeasurement,
        TuningCache,
        TuningOptions,
        profile::{
            AxisProfile,
            ProfileProvenance,
        },
    },
    ggml::{
        PackedProduct,
        PackedRecipe,
    },
    nn::{
        PreparedMatmul,
        quantized::QuantizedMatmulArgs,
    },
    packed_ggml::{
        PackedAxis,
        PackedFixed,
        PackedInvocation,
        PackedKey,
    },
};
use clumsy_tensor::{
    Device,
    NativeGraphCapture,
    Result,
    Tensor,
    do_tuning,
    tuning::{
        PackedRowProfile,
        with_packed_profile,
    },
    without_tuning,
};
use std::{
    cell::RefCell,
    rc::Rc,
};

#[path = "../../clumsy-compute/tests/common/ggml_reference.rs"]
mod reference;

type Cache = Rc<RefCell<TuningCache<PackedRecipe>>>;
type Profile = AxisProfile<PackedFixed, PackedAxis, PackedRecipe>;
#[path = "packed_profiles/inherited.rs"]
mod inherited;
#[path = "packed_profiles/refinement.rs"]
mod refinement;
const PAD: usize = 4;
const GUARD: f32 = -313.;
const ANCHORS: [usize; 4] = [1, 16, 64, 2048];
const HELD_OUT: [usize; 7] = [7, 8, 9, 31, 33, 128, 512];

fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_TEST_KERNEL_IMAGES to qualified GGML, NN and DATA images"))?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
}

fn prepare(device: &Device) -> Result<()> {
    anyhow::ensure!(
        std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
        "unset disk caching for fresh sparse observations"
    );
    #[cfg(feature = "cuda")]
    if let Device::Cuda(owner) = device {
        owner.inspect_image(&GGML, |source, bytes| {
            assert_eq!(source, clumsy_kernels::cuda::ModuleSource::SuppliedCubin);
            assert!(!bytes.is_empty());
        })?;
    }
    #[cfg(feature = "hip")]
    if let Device::Hip(owner) = device {
        owner.inspect_image(&GGML, |bytes| assert!(!bytes.is_empty()))?;
    }
    Ok(())
}

fn cache(device: &Device) -> Result<Cache> {
    Ok(match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(owner) => owner.module_tuning(&GGML)?,
        #[cfg(feature = "hip")]
        Device::Hip(owner) => owner.module_tuning(&GGML)?,
        _ => unreachable!(),
    }
    .cache::<PackedRecipe>())
}

fn counters() -> [u64; 10] {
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
    assert_eq!(
        &counters()[8..],
        &before[8..],
        "prediction must not create a timer or measure"
    );
}

fn constant_weights(n: usize, k: usize) -> Vec<u16> {
    assert!(k.is_multiple_of(32));
    let mut block = [1u8; 34];
    block[..2].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
    let words: Vec<_> = block
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    words.repeat(n * k / 32)
}

struct Fixture {
    shape: [usize; 3],
    input: Vec<f32>,
    weights: Vec<u16>,
    constant_expected: Option<f32>,
}

impl Fixture {
    fn constant(shape: [usize; 3], scale: f32) -> Self {
        let [m, n, k] = shape;
        Self {
            shape,
            input: vec![127. * scale; m * k],
            weights: constant_weights(n, k),
            constant_expected: Some(127. * scale * 0.5 * k as f32),
        }
    }

    fn varied(shape: [usize; 3]) -> Self {
        let [m, n, k] = shape;
        assert!(k.is_multiple_of(32));
        let reference = reference::cases(include_bytes!("../../clumsy-compute/tests/fixtures/ggml-reference.bin"));
        let reference: Vec<_> = reference
            .iter()
            .filter(|case| case.format == QuantizedFormat::Q8_0)
            .take(2)
            .collect();
        assert_eq!(reference.len(), 2);
        assert!(reference.iter().all(|case| case.values.len() == 32));
        let blocks = k / 32;
        let mut weights = Vec::new();
        for block in 0..n * blocks {
            let case = reference[(block + block / blocks) % 2];
            weights.extend(case.bytes.as_chunks::<2>().0.iter().copied().map(u16::from_le_bytes));
        }
        let input = (0..m * k)
            .map(|i| {
                if i % 32 == 0 {
                    127.
                } else {
                    ((i * 19 + i / k * 7) % 25) as f32 - 12.
                }
            })
            .collect();
        Self {
            shape,
            input,
            weights,
            constant_expected: None,
        }
    }

    fn preparation(&self) -> Result<PreparedMatmul> {
        let [m, n, k] = self.shape;
        Ok(PreparedMatmul::new(
            &DynLayout::contiguous(&[m, k])?,
            &DynLayout::strided(&[k, n], &[1, k])?,
        )?)
    }

    fn output(&self) -> Vec<f32> {
        vec![GUARD; self.shape[0] * self.shape[1] + 2 * PAD]
    }

    fn guards(&self, output: &[f32]) {
        assert!(
            output[..PAD]
                .iter()
                .chain(&output[output.len() - PAD..])
                .all(|&x| x == GUARD)
        );
    }

    fn oracle(&self, recipe: PackedRecipe) -> Result<Vec<f32>> {
        let prepared = self.preparation()?;
        let mut output = self.output();
        let args = QuantizedMatmulArgs::new(
            prepared.bind(self.input.as_ptr(), core::ptr::null(), output[PAD..].as_mut_ptr()),
            self.weights.as_ptr().cast(),
            0,
        );
        let product = PackedProduct::prepare_recipe(
            QuantizedFormat::Q8_0,
            DType::F32,
            &args,
            prepared.metadata(),
            None,
            recipe,
        )?
        .expect("selected native recipe has a shared CPU body");
        let mut scratch = vec![u128::MAX; product.scratch_bytes.div_ceil(16) + 2];
        for (entry, packet) in product.stages(&args, scratch[1..].as_mut_ptr().cast()) {
            // SAFETY: the checked product receives current, aligned owned buffers
            // and guarded scratch large enough for its complete stage sequence.
            unsafe { entry.dispatch(packet) };
        }
        assert_eq!(scratch[0], u128::MAX);
        assert_eq!(*scratch.last().unwrap(), u128::MAX);
        self.guards(&output);
        Ok(output[PAD..output.len() - PAD].to_vec())
    }

    fn check(&self, output: &[f32], recipe: PackedRecipe) -> Result<()> {
        self.guards(output);
        let actual = &output[PAD..output.len() - PAD];
        if let Some(expected) = self.constant_expected {
            assert!(
                actual.iter().all(|&value| value == expected),
                "constant result {:?} {recipe:?}",
                self.shape
            );
        } else {
            assert_eq!(
                actual,
                self.oracle(recipe)?,
                "varied result {:?} {recipe:?}",
                self.shape
            );
        }
        Ok(())
    }
}

/// Keep the same owned operands and guards through every enqueue, then verify
/// guarded output plus unchanged inputs after completion. The callback names the
/// last executed recipe so varied fixtures use that recipe's shared CPU oracle.
fn with_fixture<B: GpuBackend, R>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    fixture: &Fixture,
    execute: impl FnOnce(&mut ModuleRuntime<'_>, &PackedInvocation, &PackedKey) -> Result<(R, PackedRecipe)>,
) -> Result<R> {
    let prepared = fixture.preparation()?;
    let input = stream.clone_htod(&fixture.input)?;
    let weights = stream.clone_htod(&fixture.weights)?;
    let mut output = stream.clone_htod(&fixture.output())?;
    let (result, recipe) = {
        let (ap, _a) = input.device_ptr(stream)?;
        let (bp, _b) = weights.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = QuantizedMatmulArgs::new(
            prepared.bind(ap as *const f32, core::ptr::null(), (cp as *mut f32).wrapping_add(PAD)),
            bp as *const u8,
            0,
        );
        let invocation = PackedInvocation::new(runtime, QuantizedFormat::Q8_0, DType::F32, &args, prepared.metadata())?
            .expect("profile fixture is a supported packed invocation");
        let key = PackedRecipe::key(&invocation);
        execute(runtime, &invocation, &key)?
    };
    fixture.check(&stream.clone_dtoh(&output)?, recipe)?;
    assert_eq!(stream.clone_dtoh(&input)?, fixture.input, "input changed");
    assert_eq!(stream.clone_dtoh(&weights)?, fixture.weights, "packed weights changed");
    Ok(result)
}

fn resident_pair<B: GpuBackend>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    invocation: &PackedInvocation,
    recipes: [PackedRecipe; 2],
) -> Result<[[f32; 3]; 2]> {
    let mut predicted = recipes[0]
        .prepare(runtime, invocation)?
        .expect("prediction remains eligible");
    let mut exact = recipes[1]
        .prepare(runtime, invocation)?
        .expect("exact choice remains eligible");
    let mut measurement = NativeMeasurement::new(Rc::clone(stream));
    let mut samples = [[0.; 3]; 2];
    // SAFETY: with_fixture holds current operand/output guards and owners. Both
    // preparations belong to this runtime and restore all scratch on every run.
    unsafe {
        recipes[0].run(runtime, &mut predicted)?;
        recipes[1].run(runtime, &mut exact)?;
        for round in 0..3 {
            for arm in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                samples[arm][round] = if arm == 0 {
                    measurement.measure(runtime, &recipes[0], &mut predicted, 16)?
                } else {
                    measurement.measure(runtime, &recipes[1], &mut exact, 16)?
                };
            }
        }
        recipes[1].run(runtime, &mut exact)?;
    }
    assert!(samples.iter().flatten().all(|ms| ms.is_finite() && *ms > 0.));
    Ok(samples)
}

fn sparse<B: GpuBackend>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>, cache: &Cache) -> Result<()> {
    let backend = runtime.gpu().backend;
    println!("PACKED_PROFILE_DEVICE {:?}", runtime.module_gpu()?);
    cache.borrow_mut().clear();
    let mut profile: Option<Profile> = None;
    for (index, m) in ANCHORS.into_iter().enumerate() {
        with_fixture(
            runtime,
            stream,
            &Fixture::constant([m, 1024, 4096], 1.),
            |runtime, invocation, key| {
                let point = key
                    .profile_point(PackedAxis::ActivationRows)
                    .expect("dense rows profile");
                if profile.is_none() {
                    profile = Some(
                        cache
                            .borrow()
                            .axis_profile(point.fixed.clone(), point.axis, 1..=2048, 4)?,
                    );
                }
                let profile = profile.as_mut().unwrap();
                // SAFETY: with_fixture holds the current guards and derives point
                // from this invocation; profile and cache share the loaded namespace.
                let outcome = unsafe {
                    runtime.execute_profiled(
                        cache,
                        invocation,
                        profile,
                        &point,
                        TuningOptions::new(TuningLevel::Plans),
                    )?
                };
                assert!(matches!(
                    outcome.provenance,
                    ProfileProvenance::Measured {
                        searched_level: TuningLevel::Plans
                    }
                ));
                assert_eq!(profile.len(), index + 1);
                let observation = profile.observation(m as u64).expect("real search creates a sample");
                assert_eq!(observation.version, 1);
                assert_eq!(observation.selected, outcome.parameters);
                assert!(observation.ranked.len() > 1);
                assert!(
                    observation
                        .ranked
                        .iter()
                        .all(|sample| sample.median_ms.is_finite() && sample.median_ms >= 0.)
                );
                println!(
                    "PACKED_PROFILE_ANCHOR {backend:?} m={m} recipe={:?} observation={observation:?}",
                    outcome.parameters
                );
                Ok(((), outcome.parameters))
            },
        )?;
    }
    let mut profile = profile.unwrap();
    let mut misses = 0;
    for m in HELD_OUT {
        let fixture = Fixture::constant([m, 1024, 4096], 1.);
        if m == HELD_OUT[0] {
            with_fixture(runtime, stream, &fixture, |runtime, invocation, key| {
                // A previous ordinary call may already have remembered its
                // heuristic. The explicit profile must still get a prediction.
                // SAFETY: the current fixture holds all native guards.
                let ordinary =
                    unsafe { runtime.execute_tuned(cache, invocation, TuningOptions::new(TuningLevel::Heuristic))? };
                assert_eq!(cache.borrow().get(key).unwrap().searched_level, TuningLevel::Heuristic);
                Ok(((), ordinary))
            })?;
        }
        let predicted = with_fixture(runtime, stream, &fixture, |runtime, invocation, key| {
            let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
            assert!(profile.observation(m as u64).is_none());
            let prior = cache.borrow().get(key).copied();
            assert!(prior.is_none_or(|record| record.searched_level == TuningLevel::Heuristic));
            let before = counters();
            // SAFETY: current guarded resources and this profile projection
            // satisfy the native family's execution contract.
            let outcome = unsafe {
                runtime.execute_profiled(
                    cache,
                    invocation,
                    &mut profile,
                    &point,
                    TuningOptions::new(TuningLevel::Heuristic),
                )?
            };
            let ProfileProvenance::Prediction { measured_at } = outcome.provenance else {
                panic!(
                    "held-out shape must retain prediction provenance: {:?}",
                    outcome.provenance
                )
            };
            assert!(ANCHORS.contains(&(measured_at as usize)));
            no_measurements(before);
            assert_eq!(profile.len(), ANCHORS.len());
            assert_eq!(
                cache.borrow().get(key),
                prior.as_ref(),
                "prediction must not manufacture or upgrade an exact record"
            );
            println!(
                "PACKED_PROFILE_PREDICTION {backend:?} m={m} measured_at={measured_at} recipe={:?}",
                outcome.parameters
            );
            Ok((outcome.parameters, outcome.parameters))
        })?;
        with_fixture(runtime, stream, &fixture, |runtime, invocation, key| {
            // The exact search deliberately stays outside the anchor profile:
            // every held-out prediction sees the same original four samples.
            // SAFETY: current guards cover every candidate's complete run.
            let exact = unsafe { runtime.execute_tuned(cache, invocation, TuningOptions::new(TuningLevel::Plans))? };
            assert_eq!(cache.borrow().get(key).unwrap().searched_level, TuningLevel::Plans);
            assert_eq!(profile.len(), ANCHORS.len());
            let samples = resident_pair(runtime, stream, invocation, [predicted, exact])?;
            let mut sorted = samples;
            for arm in &mut sorted {
                arm.sort_by(f32::total_cmp);
            }
            let ratio = sorted[0][1] / sorted[1][1];
            misses += usize::from(predicted != exact);
            println!(
                "PACKED_PROFILE_HELD_OUT {backend:?} shape=[{m},1024,4096] predicted={predicted:?} exact={exact:?} same_recipe={} resident_ms={samples:?} predicted_over_exact={ratio:.4} includes=pack+compute+reduce",
                predicted == exact
            );
            let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
            let before = counters();
            // SAFETY: the same current guarded invocation remains live.
            let cached = unsafe {
                runtime.execute_profiled(
                    cache,
                    invocation,
                    &mut profile,
                    &point,
                    TuningOptions::new(TuningLevel::Heuristic),
                )?
            };
            assert_eq!(cached.parameters, exact);
            assert!(matches!(
                cached.provenance,
                ProfileProvenance::ExactCache {
                    searched_level: TuningLevel::Plans
                }
            ));
            no_measurements(before);
            assert!(profile.observation(m as u64).is_none());
            Ok(((), exact))
        })?;
    }
    // A real search at one previously unseen shape promotes only that extent.
    cache.borrow_mut().clear();
    with_fixture(
        runtime,
        stream,
        &Fixture::constant([9, 1024, 4096], 8.),
        |runtime, invocation, key| {
            let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
            let before = counters();
            // SAFETY: this is a fresh guarded binding of the same fixed signature.
            let outcome = unsafe {
                runtime.execute_profiled(
                    cache,
                    invocation,
                    &mut profile,
                    &point,
                    TuningOptions::new(TuningLevel::Plans),
                )?
            };
            assert!(matches!(outcome.provenance, ProfileProvenance::Measured { .. }));
            assert!(counters()[9] > before[9]);
            assert_eq!(profile.len(), ANCHORS.len() + 1);
            assert!(profile.observation(9).is_some());
            Ok(((), outcome.parameters))
        },
    )?;
    for (shape, reason) in [
        ([1, 1025, 4096], "profile fixed signature differs"),
        ([2049, 1024, 4096], "profile extent is outside its domain"),
    ] {
        let before = counters();
        let mismatch = with_fixture(
            runtime,
            stream,
            &Fixture::constant(shape, 1.),
            |runtime, invocation, key| {
                let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
                // SAFETY: valid buffers/point; an incompatible profile is rejected
                // before native execution by the checked profile boundary.
                let outcome = unsafe {
                    runtime.execute_profiled(
                        cache,
                        invocation,
                        &mut profile,
                        &point,
                        TuningOptions::new(TuningLevel::Heuristic),
                    )?
                };
                Ok(((), outcome.parameters))
            },
        );
        assert_eq!(
            mismatch.expect_err("incompatible profile must reject").to_string(),
            reason,
            "{shape:?}"
        );
        no_measurements(before);
    }
    let foreign = Rc::new(RefCell::new(TuningCache::default()));
    let before = counters();
    let mismatch = with_fixture(
        runtime,
        stream,
        &Fixture::constant([1, 1024, 4096], 1.),
        |runtime, invocation, key| {
            let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
            // SAFETY: current native inputs are valid; the profile's incompatible
            // cache binding must reject before attempting a recipe.
            let outcome = unsafe {
                runtime.execute_profiled(
                    &foreign,
                    invocation,
                    &mut profile,
                    &point,
                    TuningOptions::new(TuningLevel::Heuristic),
                )?
            };
            Ok(((), outcome.parameters))
        },
    );
    assert_eq!(
        mismatch.expect_err("profile must reject another bucket").to_string(),
        "profile belongs to a different tuning bucket"
    );
    no_measurements(before);
    println!(
        "PACKED_PROFILE_PASS {backend:?} anchors={} held_out={} recipe_misses={misses}",
        ANCHORS.len(),
        HELD_OUT.len()
    );
    Ok(())
}

fn small_cases<B: GpuBackend>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>, cache: &Cache) -> Result<()> {
    cache.borrow_mut().clear();
    let mut profile: Option<Profile> = None;
    for m in [1, 16, 9] {
        with_fixture(
            runtime,
            stream,
            &Fixture::varied([m, 65, 768]),
            |runtime, invocation, key| {
                let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
                if profile.is_none() {
                    profile = Some(
                        cache
                            .borrow()
                            .axis_profile(point.fixed.clone(), point.axis, 1..=2048, 4)?,
                    );
                }
                let level = if m == 9 {
                    TuningLevel::Heuristic
                } else {
                    TuningLevel::Plans
                };
                // SAFETY: varied owned fixtures use the same checked packed args;
                // with_fixture compares the chosen recipe's shared CPU arithmetic.
                let outcome = unsafe {
                    runtime.execute_profiled(
                        cache,
                        invocation,
                        profile.as_mut().unwrap(),
                        &point,
                        TuningOptions::new(level),
                    )?
                };
                if m == 9 {
                    assert!(matches!(outcome.provenance, ProfileProvenance::Prediction { .. }));
                    assert_eq!(profile.as_ref().unwrap().len(), 2);
                }
                Ok(((), outcome.parameters))
            },
        )?;
    }
    let recipe = PackedRecipe::StreamK {
        rows: 64,
        tokens: 32,
        k_chunk: 128,
        workers: 32,
    };
    for m in [2048, 1] {
        with_fixture(
            runtime,
            stream,
            &Fixture::constant([m, 65, 768], 1.),
            |runtime, invocation, _| {
                let current = recipe.prepare(runtime, invocation)?;
                assert_eq!(
                    current.is_some(),
                    m == 2048,
                    "Stream-K workers require the actual shape's tile count"
                );
                let selected = if let Some(mut prepared) = current {
                    // SAFETY: accepted full schedule and current guards cover all
                    // stages; the small shape is rejected without this execution.
                    unsafe { recipe.run(runtime, &mut prepared)? };
                    recipe
                } else {
                    let (ordinary, mut prepared) = PackedRecipe::heuristic(runtime, invocation)?;
                    // SAFETY: ordinary preparation uses these current resources.
                    unsafe { ordinary.run(runtime, &mut prepared)? };
                    ordinary
                };
                Ok(((), selected))
            },
        )?;
    }
    Ok(())
}

fn native_sparse(device: Device) -> Result<()> {
    prepare(&device)?;
    let cache = cache(&device)?;
    match &device {
        #[cfg(feature = "cuda")]
        Device::Cuda(owner) => {
            owner.with_module(&GGML, |runtime| {
                sparse(runtime, owner.stream(), &cache)?;
                small_cases(runtime, owner.stream(), &cache)
            })?;
            owner.context().check_err()?;
        }
        #[cfg(feature = "hip")]
        Device::Hip(owner) => {
            owner.with_module(&GGML, |runtime| {
                sparse(runtime, owner.stream(), &cache)?;
                small_cases(runtime, owner.stream(), &cache)
            })?;
            owner.context().check_err()?;
        }
        _ => unreachable!(),
    }
    Ok(())
}

async fn tensor_inputs(device: &Device, m: usize, n: usize, k: usize, scale: f32) -> Result<(Tensor, Tensor)> {
    let input = Tensor::from_slice_on(&vec![127. * scale; m * k], &[m, k], device).await?;
    let words = constant_weights(n, k);
    let raw: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let weights = clumsy_tensor::quantized::from_encoded_format(QuantizedFormat::Q8_0, &raw, device)
        .await?
        .reshape(&[n, k])?
        .with_dequant_dtype(DType::F32)?;
    Ok((input, weights.permute(&[1, 0])?))
}

async fn tensor_output(output: Tensor, k: usize, scale: f32) -> Result<()> {
    let output = output.to_device(&Device::Cpu).await?;
    let expected = 127. * scale * 0.5 * k as f32;
    assert!(output.as_slice::<f32>()?.iter().all(|&actual| actual == expected));
    Ok(())
}

#[expect(
    clippy::await_holding_refcell_ref,
    reason = "holding the cache proves scoped bypass never enters tuning"
)]
async fn scopes(device: Device) -> Result<()> {
    prepare(&device)?;
    let profile = PackedRowProfile::new(1..=64)?;
    let (a, b) = tensor_inputs(&device, 1, 65, 768, 1.).await?;
    let before = counters();
    let output = with_packed_profile(&profile, || without_tuning(|| a.matmul(&b, None))).await?;
    assert_eq!(
        counters(),
        before,
        "cold bypass must not initialize the profile or cache"
    );
    assert!(profile.observations().is_empty());
    assert!(profile.last_outcome().is_none());
    tensor_output(output, 768, 1.).await?;
    let cache = cache(&device)?;
    cache.borrow_mut().clear();
    for m in [1, 16] {
        let (a, b) = tensor_inputs(&device, m, 65, 768, 1.).await?;
        tensor_output(
            do_tuning(TuningLevel::Plans, || {
                with_packed_profile(&profile, || a.matmul(&b, None))
            })
            .await?,
            768,
            1.,
        )
        .await?;
        assert!(matches!(
            profile.last_outcome().unwrap().provenance,
            ProfileProvenance::Measured { .. }
        ));
    }
    assert_eq!(profile.observations().len(), 2);
    let (old_input, old_weights) = tensor_inputs(&device, 7, 65, 768, 3.).await?;
    let before = counters();
    tensor_output(
        with_packed_profile(&profile, || old_input.matmul(&old_weights, None)).await?,
        768,
        3.,
    )
    .await?;
    no_measurements(before);
    assert!(matches!(
        profile.last_outcome().unwrap().provenance,
        ProfileProvenance::Prediction { .. }
    ));
    assert_eq!(profile.observations().len(), 2);
    // Keep the old inputs alive while the same profile binds different values
    // and allocations of the same fixed signature.
    let (fresh_input, fresh_weights) = tensor_inputs(&device, 7, 65, 768, 8.).await?;
    let before = counters();
    tensor_output(
        with_packed_profile(&profile, || fresh_input.matmul(&fresh_weights, None)).await?,
        768,
        8.,
    )
    .await?;
    no_measurements(before);
    let old_host = old_input.to_device(&Device::Cpu).await?;
    assert!(old_host.as_slice::<f32>()?.iter().all(|&value| value == 381.));
    tensor_output(
        do_tuning(TuningLevel::Plans, || {
            with_packed_profile(&profile, || fresh_input.matmul(&fresh_weights, None))
        })
        .await?,
        768,
        8.,
    )
    .await?;
    assert!(matches!(
        profile.last_outcome().unwrap().provenance,
        ProfileProvenance::Measured { .. }
    ));
    assert_eq!(profile.observations().len(), 3);
    let before = counters();
    tensor_output(
        with_packed_profile(&profile, || old_input.matmul(&old_weights, None)).await?,
        768,
        3.,
    )
    .await?;
    no_measurements(before);
    assert!(matches!(
        profile.last_outcome().unwrap().provenance,
        ProfileProvenance::ExactCache { .. }
    ));

    let held = cache.borrow_mut();
    let previous = profile.last_outcome().unwrap();
    let before = counters();
    let output = without_tuning(|| with_packed_profile(&profile, || fresh_input.matmul(&fresh_weights, None))).await?;
    assert_eq!(counters(), before, "warm bypass must not touch a held cache");
    assert_eq!(profile.last_outcome().unwrap().provenance, previous.provenance);
    assert_eq!(profile.observations().len(), 3);
    drop(held);
    tensor_output(output, 768, 8.).await?;

    let (capture_input, capture_weights) = tensor_inputs(&device, 9, 65, 768, 8.).await?;
    let mut frame = NativeGraphCapture::record(&device)?;
    let before = counters();
    drop(
        do_tuning(TuningLevel::Parameters, || {
            with_packed_profile(&profile, || capture_input.matmul(&capture_weights, None))
        })
        .await?,
    );
    // SAFETY: the exclusive native stream repeats the recorded operation, and
    // all initialized inputs remain owned through capture, replay and readback.
    unsafe { frame.begin_capture()? };
    let output = do_tuning(TuningLevel::Parameters, || {
        with_packed_profile(&profile, || capture_input.matmul(&capture_weights, None))
    })
    .await;
    let graph = frame.finish();
    let output = output?;
    let mut graph = graph?;
    // SAFETY: the graph's retained resources and the same live inputs cover replay.
    unsafe { graph.launch()? };
    no_measurements(before);
    assert_eq!(profile.observations().len(), 3);
    assert!(matches!(
        profile.last_outcome().unwrap().provenance,
        ProfileProvenance::Prediction { .. }
    ));
    tensor_output(output, 768, 8.).await?;
    drop(graph);

    let (wrong_input, wrong_weights) = tensor_inputs(&device, 7, 66, 768, 1.).await?;
    let wrong = with_packed_profile(&profile, || wrong_input.matmul(&wrong_weights, None))
        .await
        .expect_err("fixed shape must reject");
    assert!(format!("{wrong:#}").contains("profile fixed signature differs"));
    let (outside_input, outside_weights) = tensor_inputs(&device, 65, 65, 768, 1.).await?;
    let outside = with_packed_profile(&profile, || outside_input.matmul(&outside_weights, None))
        .await
        .expect_err("outside domain must reject");
    assert!(format!("{outside:#}").contains("profile extent is outside its domain"));
    let batched = old_input.reshape(&[7, 1, 768])?;
    let batched = with_packed_profile(&profile, || batched.matmul(&old_weights, None))
        .await
        .expect_err("a batch axis must not be flattened into activation rows");
    assert!(format!("{batched:#}").contains("packed row profile requires a nonempty, nonbatched matrix invocation"));
    assert_eq!(profile.observations().len(), 3);
    println!("PACKED_PROFILE_SCOPES_PASS observations={:?}", profile.observations());
    let bytes = profile.stats().unwrap().estimated_bytes;
    profile.set_sample_limit(1);
    assert_eq!(profile.stats().unwrap().samples, 1);
    assert_eq!(profile.stats().unwrap().evictions, 2);
    assert!(profile.stats().unwrap().estimated_bytes < bytes);
    profile.clear();
    assert!(profile.observations().is_empty());
    assert!(profile.last_outcome().is_none());
    profile.set_sample_limit(0);
    let before = counters();
    tensor_output(
        do_tuning(TuningLevel::Plans, || {
            with_packed_profile(&profile, || fresh_input.matmul(&fresh_weights, None))
        })
        .await?,
        768,
        8.,
    )
    .await?;
    no_measurements(before);
    assert!(matches!(
        profile.last_outcome().unwrap().provenance,
        ProfileProvenance::ExactCache { .. }
    ));
    assert_eq!(profile.stats().unwrap().samples, 0);
    Ok(())
}

macro_rules! tests {
    ($feature:literal, $constructor:ident, $sparse:ident, $scopes:ident) => {
        #[cfg(feature = $feature)]
        #[test]
        #[ignore = "requires qualified native images and exclusive held-out timing"]
        fn $sparse() -> Result<()> {
            native_sparse(Device::$constructor(0, images()?)?)
        }
        #[cfg(feature = $feature)]
        #[clumsy_compute_macros::test]
        #[ignore = "requires qualified native images for profile capture and bypass"]
        async fn $scopes() -> Result<()> {
            scopes(Device::$constructor(0, images()?)?).await
        }
    };
}
tests!("cuda", cuda_with_images, cuda_sparse_profiles, cuda_profile_scopes);
tests!("hip", hip_with_images, hip_sparse_profiles, hip_profile_scopes);
