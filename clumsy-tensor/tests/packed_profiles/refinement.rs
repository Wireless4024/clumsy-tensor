//! Compare retained coarse and explicitly refined BF16 profiles. Timings are
//! diagnostic: an extra sample can select a slower recipe at a held-out point.
use super::*;
use clumsy_kernels::autotune::profile::suggest_refinements;
use std::collections::BTreeSet;

const START: [usize; 3] = [1, 32, 64];
const QUERIES: [usize; 6] = [7, 9, 13, 17, 33, 47];

pub(super) fn triplet<B: GpuBackend>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    invocation: &PackedInvocation,
    recipes: [PackedRecipe; 3],
) -> Result<[[f32; 5]; 3]> {
    let mut states = recipes
        .iter()
        .map(|recipe| recipe.prepare(runtime, invocation).map(Option::unwrap))
        .collect::<Result<Vec<_>>>()?;
    let mut measurement = NativeMeasurement::new(Rc::clone(stream));
    let mut samples = [[0.; 5]; 3];
    // SAFETY: the caller retains all invocation buffers and guards. Every
    // recipe is prepared for this invocation and restores its scratch per run.
    unsafe {
        for (recipe, state) in recipes.iter().zip(&mut states) {
            recipe.run(runtime, state)?;
        }
        for round in 0..5 {
            for arm in if round % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] } {
                samples[arm][round] = measurement.measure(runtime, &recipes[arm], &mut states[arm], 32)?;
            }
        }
        recipes[2].run(runtime, &mut states[2])?;
    }
    assert!(samples.iter().flatten().all(|ms| ms.is_finite() && *ms > 0.));
    Ok(samples)
}

pub(super) fn with_bf16<B: GpuBackend, R>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    shape: [usize; 3],
    execute: impl FnOnce(&mut ModuleRuntime<'_>, &PackedInvocation, &PackedKey) -> Result<(R, PackedRecipe)>,
) -> Result<R> {
    use clumsy_compute::BF16;
    let fixture = Fixture::constant(shape, 1.);
    let prepared = fixture.preparation()?;
    let input_host = fixture.input.iter().copied().map(BF16::from_f32).collect::<Vec<_>>();
    let guard = BF16::from_f32(GUARD);
    let pad = 8;
    let input = stream.clone_htod(&input_host)?;
    let weights = stream.clone_htod(&fixture.weights)?;
    let mut output = stream.clone_htod(&vec![guard; shape[0] * shape[1] + 2 * pad])?;
    let (result, recipe) = {
        let (ap, _a) = input.device_ptr(stream)?;
        let (bp, _b) = weights.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = QuantizedMatmulArgs::new(
            prepared.bind(
                ap as *const BF16,
                core::ptr::null(),
                (cp as *mut BF16).wrapping_add(pad),
            ),
            bp as *const u8,
            0,
        );
        let invocation =
            PackedInvocation::new(runtime, QuantizedFormat::Q8_0, DType::F32, &args, prepared.metadata())?.unwrap();
        let key = PackedRecipe::key(&invocation);
        execute(runtime, &invocation, &key)?
    };
    let output = stream.clone_dtoh(&output)?;
    assert!(
        output[..pad]
            .iter()
            .chain(&output[output.len() - pad..])
            .all(|&v| v == guard)
    );
    let expected = BF16::from_f32(fixture.constant_expected.unwrap());
    assert!(
        output[pad..output.len() - pad].iter().all(|&v| v == expected),
        "{shape:?} {recipe:?}"
    );
    assert_eq!(stream.clone_dtoh(&input)?, input_host);
    assert_eq!(stream.clone_dtoh(&weights)?, fixture.weights);
    Ok(result)
}

fn train<B: GpuBackend>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    cache: &Cache,
    profile: &mut Profile,
    shape: [usize; 3],
    level: TuningLevel,
) -> Result<()> {
    with_bf16(runtime, stream, shape, |runtime, invocation, key| {
        let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
        // SAFETY: with_bf16 retains current buffers and invocation guards.
        let outcome =
            unsafe { runtime.execute_profiled(cache, invocation, profile, &point, TuningOptions::new(level))? };
        assert!(matches!(outcome.provenance, ProfileProvenance::Measured { .. }));
        println!(
            "PACKED_REFINEMENT_SAMPLE shape={shape:?} selected={:?}",
            outcome.parameters
        );
        Ok(((), outcome.parameters))
    })
}

fn predict<B: GpuBackend>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    cache: &Cache,
    profile: &mut Profile,
    shape: [usize; 3],
) -> Result<PackedRecipe> {
    // Actual-shape oracle searches must never mask a sparse prediction.
    cache.borrow_mut().clear();
    with_bf16(runtime, stream, shape, |runtime, invocation, key| {
        let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
        let before = counters();
        let count = profile.len();
        // SAFETY: with_bf16 retains current buffers and invocation guards.
        let outcome = unsafe {
            runtime.execute_profiled(
                cache,
                invocation,
                profile,
                &point,
                TuningOptions::new(TuningLevel::Heuristic),
            )?
        };
        no_measurements(before);
        assert!(matches!(outcome.provenance, ProfileProvenance::Prediction { .. }));
        assert_eq!(profile.len(), count);
        println!("PACKED_REFINEMENT_PREDICTION shape={shape:?} outcome={outcome:?}");
        Ok((outcome.parameters, outcome.parameters))
    })
}

fn exercise<B: GpuBackend>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>, cache: &Cache) -> Result<()> {
    println!("PACKED_REFINEMENT_DEVICE {:?}", runtime.module_gpu()?);
    for (n, k) in [(64, 128), (128, 128), (256, 128), (128, 256), (384, 128), (1024, 4096)] {
        cache.borrow_mut().clear();
        let mut profile = with_bf16(runtime, stream, [1, n, k], |runtime, invocation, key| {
            let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
            let profile = cache.borrow().axis_profile(point.fixed, point.axis, 1..=64, 4)?;
            let (recipe, mut state) = PackedRecipe::heuristic(runtime, invocation)?;
            // SAFETY: current invocation guards are held by with_bf16.
            unsafe {
                recipe.run(runtime, &mut state)?;
            }
            Ok((profile, recipe))
        })?;
        for m in START {
            train(runtime, stream, cache, &mut profile, [m, n, k], TuningLevel::Plans)?;
        }
        let coarse = QUERIES
            .into_iter()
            .map(|m| predict(runtime, stream, cache, &mut profile, [m, n, k]))
            .collect::<Result<Vec<_>>>()?;
        let mut attempted = START.into_iter().map(|m| m as u64).collect::<BTreeSet<_>>();
        // Only sample placement changes. Retain the same coarse measurements,
        // selector and effort, with at most four additional experiments.
        for _ in 0..2 {
            for point in suggest_refinements(profile.observations(), 2)? {
                if attempted.insert(point.extent) {
                    assert!(
                        !QUERIES.contains(&(point.extent as usize)),
                        "timing queries must remain unseen"
                    );
                    train(
                        runtime,
                        stream,
                        cache,
                        &mut profile,
                        [point.extent as usize, n, k],
                        point.level,
                    )?;
                }
            }
        }
        assert!(profile.len() <= START.len() + 4);
        for (m, coarse) in QUERIES.into_iter().zip(coarse) {
            let refined = predict(runtime, stream, cache, &mut profile, [m, n, k])?;
            let searched = with_bf16(runtime, stream, [m, n, k], |runtime, invocation, _| {
                // SAFETY: current invocation guards are held by with_bf16.
                let recipe =
                    unsafe { runtime.execute_tuned(cache, invocation, TuningOptions::new(TuningLevel::Plans))? };
                Ok((recipe, recipe))
            })?;
            with_bf16(runtime, stream, [m, n, k], |runtime, invocation, _| {
                let recipes = [coarse, refined, searched];
                let samples = triplet(runtime, stream, invocation, recipes)?;
                let mut sorted = samples;
                for arm in &mut sorted {
                    arm.sort_by(f32::total_cmp);
                }
                let ms = sorted.map(|arm| arm[2]);
                println!(
                    "PACKED_REFINEMENT_BF16 n={n} k={k} m={m} recipes={recipes:?} median_ms={ms:?} coarse_over_refined={:.4} samples={samples:?}",
                    ms[0] / ms[1]
                );
                Ok(((), searched))
            })?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires supplied CUDA images and isolated complete-operation timings"]
fn cuda_transition_refinement() -> Result<()> {
    let device = Device::cuda_with_images(0, images()?)?;
    prepare(&device)?;
    let cache = cache(&device)?;
    if let Device::Cuda(owner) = device {
        owner.with_module(&GGML, |runtime| exercise(runtime, owner.stream(), &cache))?;
    }
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires supplied HIP images and isolated complete-operation timings"]
fn hip_transition_refinement() -> Result<()> {
    let device = Device::hip_with_images(0, images()?)?;
    prepare(&device)?;
    let cache = cache(&device)?;
    if let Device::Hip(owner) = device {
        owner.with_module(&GGML, |runtime| exercise(runtime, owner.stream(), &cache))?;
    }
    Ok(())
}
