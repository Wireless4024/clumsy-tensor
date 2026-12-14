//! Compare an inherited serving recipe with ordinary and profiled Plans on the
//! same BF16 inputs. A target observation never becomes the next case's anchor.
//! The last case scripts its one-row search, so an inherited recipe that the
//! wider menu omits is exercised whichever recipe the card times fastest.
use super::{
    refinement::{
        triplet,
        with_bf16,
    },
    *,
};

/// The vector recipe of a single activation row. A wider activation's menu
/// offers more columns instead, while this one stays legal there.
fn one_column(recipe: &PackedRecipe) -> bool {
    matches!(recipe, PackedRecipe::Mmvq { columns: 1, .. })
}

/// Native timing that reports no time for the recipes `favoured` accepts. Each
/// candidate still runs on the device; only the ranking of the search is scripted.
struct Favouring<B: GpuBackend> {
    native: NativeMeasurement<B>,
    favoured: fn(&PackedRecipe) -> bool,
}
impl<B: GpuBackend> Measurement<PackedRecipe> for Favouring<B> {
    fn is_available(&mut self) -> Result<bool> {
        Measurement::<PackedRecipe>::is_available(&mut self.native)
    }
    unsafe fn measure(
        &mut self,
        runtime: &mut ModuleRuntime<'_>,
        choice: &PackedRecipe,
        prepared: &mut <PackedRecipe as AutotunableImpl>::Prepared,
        repeats: usize,
    ) -> Result<f32> {
        // SAFETY: the caller's contract is forwarded unchanged.
        let ms = unsafe { self.native.measure(runtime, choice, prepared, repeats)? };
        Ok(if (self.favoured)(choice) { 0. } else { ms })
    }
}

fn exercise<B: GpuBackend>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>, cache: &Cache) -> Result<()> {
    println!("PACKED_INHERITED_DEVICE {:?}", runtime.module_gpu()?);
    let mut omitted_cases = 0;
    for (n, k, scripted) in [
        (64, 128, false),
        (128, 128, false),
        (256, 128, false),
        (128, 256, false),
        (384, 128, false),
        (1024, 4096, false),
        (1024, 4096, true),
    ] {
        cache.borrow_mut().clear();
        let mut profile = with_bf16(runtime, stream, [1, n, k], |runtime, invocation, key| {
            let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
            let mut profile = cache
                .borrow()
                .axis_profile(point.fixed.clone(), point.axis, 1..=64, 4)?;
            let options = TuningOptions::new(TuningLevel::Plans);
            // SAFETY: with_bf16 retains the actual buffers and invocation guards.
            let outcome = unsafe {
                if scripted {
                    let mut measurement = Favouring {
                        native: NativeMeasurement::new(Rc::clone(stream)),
                        favoured: one_column,
                    };
                    cache.borrow_mut().execute_profiled(
                        runtime,
                        invocation,
                        &mut profile,
                        &point,
                        options,
                        &mut measurement,
                    )?
                } else {
                    runtime.execute_profiled(cache, invocation, &mut profile, &point, options)?
                }
            };
            assert!(matches!(outcome.provenance, ProfileProvenance::Measured { .. }));
            assert!(
                !scripted || one_column(&outcome.parameters),
                "the one-row menu must offer the scripted winner, selected {:?}",
                outcome.parameters
            );
            Ok((profile, outcome.parameters))
        })?;
        let anchor = profile.observation(1).unwrap().clone();
        let shape = [13, n, k];
        let inherited = with_bf16(runtime, stream, shape, |runtime, invocation, key| {
            let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
            let before = counters();
            // SAFETY: with_bf16 retains current buffers and guards for every call.
            let outcome = unsafe {
                runtime.execute_profiled(
                    cache,
                    invocation,
                    &mut profile,
                    &point,
                    TuningOptions::new(TuningLevel::Heuristic),
                )?
            };
            no_measurements(before);
            assert_eq!(outcome.provenance, ProfileProvenance::Prediction { measured_at: 1 });
            assert_eq!(profile.len(), 1);
            Ok((outcome.parameters, outcome.parameters))
        })?;
        cache.borrow_mut().clear();
        let plain = with_bf16(runtime, stream, shape, |runtime, invocation, _| {
            // SAFETY: with_bf16 retains current buffers and guards.
            let recipe = unsafe { runtime.execute_tuned(cache, invocation, TuningOptions::new(TuningLevel::Plans))? };
            Ok((recipe, recipe))
        })?;
        cache.borrow_mut().clear();
        let searched = with_bf16(runtime, stream, shape, |runtime, invocation, key| {
            let menu = PackedRecipe::candidates(runtime, invocation, TuningLevel::Plans)?;
            let omitted = !menu.contains(&inherited);
            omitted_cases += usize::from(omitted);
            let point = key.profile_point(PackedAxis::ActivationRows).unwrap();
            let before = counters();
            // SAFETY: with_bf16 retains current buffers and guards.
            let outcome = unsafe {
                runtime.execute_profiled(
                    cache,
                    invocation,
                    &mut profile,
                    &point,
                    TuningOptions::new(TuningLevel::Plans),
                )?
            };
            assert_eq!(
                outcome.provenance,
                ProfileProvenance::Measured {
                    searched_level: TuningLevel::Plans,
                }
            );
            let observation = profile.observation(13).unwrap();
            assert!(observation.ranked.iter().any(|rank| rank.parameters == inherited));
            assert!(observation.ranked.len() <= menu.len() + usize::from(omitted));
            println!(
                "PACKED_INHERITED_SEARCH shape={shape:?} scripted_anchor={scripted} omitted={omitted} measurements={} observation={observation:?}",
                counters()[9] - before[9],
            );
            let before = counters();
            // SAFETY: the same invocation guards remain held by with_bf16.
            let cached = unsafe {
                runtime.execute_profiled(
                    cache,
                    invocation,
                    &mut profile,
                    &point,
                    TuningOptions::new(TuningLevel::Heuristic),
                )?
            };
            no_measurements(before);
            assert_eq!(cached.parameters, outcome.parameters);
            assert_eq!(
                cached.provenance,
                ProfileProvenance::ExactCache {
                    searched_level: TuningLevel::Plans,
                }
            );
            Ok((outcome.parameters, outcome.parameters))
        })?;
        profile.retain_observations(|observation| observation.extent == 1);
        assert_eq!(profile.len(), 1);
        assert_eq!(profile.observation(1), Some(&anchor));
        // Each arm already passed the guarded numerical check above before
        // these paired resident timings. Packing and reduction remain included.
        with_bf16(runtime, stream, shape, |runtime, invocation, _| {
            let recipes = [inherited, plain, searched];
            let samples = triplet(runtime, stream, invocation, recipes)?;
            let mut sorted = samples;
            for arm in &mut sorted {
                arm.sort_by(f32::total_cmp);
            }
            let ms = sorted.map(|arm| arm[2]);
            println!(
                "PACKED_INHERITED_BF16 shape={shape:?} scripted_anchor={scripted} recipes={recipes:?} median_ms={ms:?} samples={samples:?}"
            );
            Ok(((), searched))
        })?;
    }
    assert!(
        omitted_cases > 0,
        "qualification must exercise an omitted legal inherited recipe"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires supplied CUDA images and isolated complete-operation timings"]
fn cuda_inherited_candidate() -> Result<()> {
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
fn hip_inherited_candidate() -> Result<()> {
    let device = Device::hip_with_images(0, images()?)?;
    prepare(&device)?;
    let cache = cache(&device)?;
    if let Device::Hip(owner) = device {
        owner.with_module(&GGML, |runtime| exercise(runtime, owner.stream(), &cache))?;
    }
    Ok(())
}
