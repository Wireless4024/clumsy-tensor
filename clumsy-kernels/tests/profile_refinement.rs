#![cfg(feature = "autotune")]

use clumsy_kernels::{
    TuningLevel,
    autotune::profile::{
        CandidateObservation,
        PROFILE_OBSERVATION_VERSION,
        ProfileObservation,
        suggest_refinements,
    },
};

fn sample(extent: u64, selected: u8, level: TuningLevel) -> ProfileObservation<u8> {
    ProfileObservation {
        version: PROFILE_OBSERVATION_VERSION,
        extent,
        searched_level: level,
        selected,
        // Selection can differ from the fastest timed candidate after final
        // resource preparation. Suggestions must inspect actual selections.
        ranked: vec![CandidateObservation {
            parameters: 0,
            median_ms: 1.,
        }]
        .into_boxed_slice(),
    }
}

#[test]
fn bounded_suggestions_preserve_coordinates_and_observations() -> anyhow::Result<()> {
    use TuningLevel::Plans;
    let mut samples = vec![sample(64, 3, Plans), sample(1, 1, Plans), sample(32, 2, Plans)];
    let before = samples.clone();
    let points = suggest_refinements(&samples, 2)?;
    assert_eq!(points.iter().map(|point| point.extent).collect::<Vec<_>>(), [48, 16]);
    assert_eq!(points[0].between, [32, 64]);
    assert_eq!(points[1].between, [1, 32]);
    assert!(points.iter().all(|point| point.level == Plans));
    assert_eq!(suggest_refinements(&samples, 1)?, points[..1]);
    assert!(suggest_refinements(&samples, 0)?.is_empty());
    assert_eq!(samples, before);

    samples.extend([sample(16, 2, Plans), sample(48, 3, Plans)]);
    assert_eq!(
        suggest_refinements(&samples, 2)?
            .iter()
            .map(|point| point.extent)
            .collect::<Vec<_>>(),
        [40, 8]
    );
    Ok(())
}

#[test]
fn adjacent_evidence_does_not_assume_monotonic_winners() -> anyhow::Result<()> {
    use TuningLevel::{
        Parameters,
        Plans,
    };
    let samples = [sample(1, 1, Plans), sample(9, 2, Plans), sample(17, 1, Plans)];
    let points = suggest_refinements(&samples, 8)?;
    assert_eq!(points.iter().map(|point| point.extent).collect::<Vec<_>>(), [5, 13]);
    // Do not discard a deeper observation and bridge across it.
    assert!(suggest_refinements(&[sample(1, 1, Plans), sample(5, 2, Parameters), sample(9, 3, Plans)], 2)?.is_empty());
    assert!(suggest_refinements(&[sample(1, 1, Plans), sample(9, 1, Plans)], 2)?.is_empty());
    assert!(suggest_refinements(&[sample(1, 1, Plans), sample(2, 2, Plans)], 2)?.is_empty());
    assert!(suggest_refinements::<u8>([], 2)?.is_empty());
    assert!(suggest_refinements(&samples[..1], 2)?.is_empty());
    Ok(())
}

#[test]
fn midpoint_avoids_overflow_and_uses_actual_effort() -> anyhow::Result<()> {
    let samples = [
        sample(u64::MAX - 2, 1, TuningLevel::AbsoluteCinema),
        sample(u64::MAX, 2, TuningLevel::Parameters),
    ];
    let points = suggest_refinements(&samples, 1)?;
    assert_eq!(points[0].extent, u64::MAX - 1);
    assert_eq!(points[0].level, TuningLevel::Parameters);
    Ok(())
}

#[test]
fn mixed_or_unmeasured_reports_are_rejected() {
    let sample = sample(1, 1, TuningLevel::Plans);
    assert!(suggest_refinements(&[sample.clone(), sample.clone()], 2).is_err());
    for variant in 0..3 {
        let mut invalid = sample.clone();
        match variant {
            0 => invalid.version += 1,
            1 => invalid.searched_level = TuningLevel::Heuristic,
            _ => invalid.ranked = Box::new([]),
        }
        assert!(suggest_refinements(&[invalid], 2).is_err());
    }
}
