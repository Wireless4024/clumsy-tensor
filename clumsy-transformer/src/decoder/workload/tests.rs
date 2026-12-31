use super::*;

fn identity() -> WorkloadIdentity {
    WorkloadIdentity::new(
        "fixture/bf16/runtime-a",
        DecoderConfig {
            lane_count: 80,
            max_seq_len: 1024,
            ..Default::default()
        },
    )
}
fn lane(role: WorkloadRole, context_tokens: u32, new_tokens: u32) -> WorkloadLane {
    WorkloadLane {
        role,
        context_tokens,
        new_tokens,
    }
}
fn record(observer: &WorkloadObserver, lanes: &[WorkloadLane]) {
    let route = if lanes.len() == 1 && lanes[0].role == WorkloadRole::Generated {
        WorkloadRoute::Generated
    } else {
        WorkloadRoute::Append
    };
    observer.record(
        route,
        false,
        false,
        lanes.iter().copied(),
        (ReplayStats::default(), ReplayStats::default()),
    );
}

#[test]
fn bounded_joint_representatives_age_and_retain_real_pairs() -> Result<()> {
    use WorkloadRole::*;
    let observer = WorkloadObserver::new(
        identity(),
        WorkloadConfig {
            max_entries: 2,
            decay_interval: 8,
            ..Default::default()
        },
    )?;
    let a = [lane(Generated, 9, 1), lane(Supplied, 0, 3)];
    let b = [lane(Generated, 13, 1), lane(Supplied, 0, 2)];
    for _ in 0..5 {
        record(&observer, &a);
    }
    record(&observer, &b);
    let snapshot = observer.snapshot();
    assert_eq!(snapshot.entries.len(), 1);
    assert_eq!(snapshot.entries[0].shape.lanes.as_ref(), b);
    assert_eq!(snapshot.entries[0].counts.samples(), 6);
    // Same marginals, different lane pairing: a separate joint bucket.
    record(&observer, &[lane(Supplied, 0, 2), lane(Generated, 13, 1)]);
    for _ in 0..17 {
        record(&observer, &[lane(Supplied, 0, 100)]);
    }
    let snapshot = observer.snapshot();
    assert!(snapshot.entries.len() <= 2);
    assert_eq!(snapshot.totals.steps, 24);
    assert!(
        snapshot
            .entries
            .iter()
            .all(|entry| entry.shape.lanes[0].new_tokens == 100)
    );
    snapshot.validate()?;
    Ok(())
}

#[test]
fn sampling_oversized_batches_and_outcomes_are_separate() -> Result<()> {
    let observer = WorkloadObserver::new(
        identity(),
        WorkloadConfig {
            max_entries: 2,
            max_lanes: 1,
            sample_every: 2,
            ..Default::default()
        },
    )?;
    let lanes = [lane(WorkloadRole::Generated, 12, 1)];
    observer.record(
        WorkloadRoute::Generated,
        false,
        false,
        lanes.into_iter(),
        (
            ReplayStats::default(),
            ReplayStats {
                captures: 1,
                replays: 0,
            },
        ),
    );
    record(&observer, &lanes);
    observer.record(
        WorkloadRoute::Generated,
        false,
        false,
        lanes.into_iter(),
        (
            ReplayStats::default(),
            ReplayStats {
                captures: 0,
                replays: 1,
            },
        ),
    );
    record(&observer, &vec![lanes[0]; 70]);
    let snapshot = observer.snapshot();
    assert_eq!(snapshot.totals.steps, 4);
    assert_eq!(snapshot.totals.appended_tokens, 73);
    assert_eq!(snapshot.totals.oversized_steps, 1);
    assert_eq!(snapshot.totals.sampled_steps, 2);
    assert_eq!(snapshot.entries.len(), 1);
    assert_eq!(
        snapshot.entries[0].counts,
        WorkloadCounts {
            eager: 0,
            captures: 1,
            replays: 1
        }
    );
    Ok(())
}

#[test]
fn plan_preserves_ragged_targets_and_exact_budget() -> Result<()> {
    use WorkloadRole::*;
    let observer = WorkloadObserver::new(identity(), WorkloadConfig::default())?;
    record(&observer, &[lane(Supplied, 0, 3), lane(Supplied, 0, 7)]);
    record(&observer, &[lane(Generated, 5, 1), lane(Generated, 13, 1)]);
    record(&observer, &[lane(Generated, 5, 1), lane(Supplied, 0, 2)]);
    record(&observer, &[lane(Supplied, 10, 3)]);
    observer.forward(7, false, false);
    observer.record(
        WorkloadRoute::Append,
        true,
        false,
        [lane(Supplied, 0, 7)].into_iter(),
        Default::default(),
    );
    observer.record(
        WorkloadRoute::Generated,
        false,
        true,
        [lane(Generated, 5, 1)].into_iter(),
        Default::default(),
    );
    let snapshot = observer.snapshot();
    let budget = PreparationBudget {
        max_cases: 8,
        max_tokens: 30,
        max_lanes: 2,
        prefill_chunk_size: NonZeroUsize::new(7).unwrap(),
    };
    let plan = snapshot.plan(budget)?;
    assert_eq!(plan.tokens, 30);
    assert_eq!(plan.unsupported_entries, 5);
    assert_eq!(plan.budget_skipped_entries, 0);
    let cases = plan.materialize(|n| Ok(vec![U24::new(1); n]))?;
    assert_eq!(cases[0].prompts.iter().map(Vec::len).collect::<Vec<_>>(), [3, 7]);
    assert_eq!((cases[0].prefill_chunk_size.get(), cases[0].decode_steps), (7, 0));
    assert_eq!(cases[1].prompts.iter().map(Vec::len).collect::<Vec<_>>(), [5, 13]);
    assert_eq!((cases[1].prefill_chunk_size.get(), cases[1].decode_steps), (7, 1));
    assert!(plan.materialize(|_| Ok(Vec::new())).is_err());
    let reduced = snapshot.plan(PreparationBudget {
        max_tokens: 29,
        ..budget
    })?;
    assert_eq!(reduced.tokens, 10);
    assert_eq!(reduced.budget_skipped_entries, 1);
    assert_eq!(
        snapshot.plan(PreparationBudget { max_lanes: 1, ..budget })?.cases.len(),
        0
    );
    Ok(())
}

#[test]
fn bounded_reload_validates_identity_policy_and_geometry() -> Result<()> {
    let identity = identity();
    let config = WorkloadConfig::default();
    let observer = WorkloadObserver::new(identity.clone(), config)?;
    record(&observer, &[lane(WorkloadRole::Generated, 10, 1)]);
    let snapshot = observer.snapshot();
    let json = snapshot.to_json()?;
    let restored = WorkloadObserver::from_json(&identity, config, &json)?;
    assert_eq!(restored.snapshot(), snapshot);
    record(&observer, &[lane(WorkloadRole::Generated, 11, 1)]);
    record(&restored, &[lane(WorkloadRole::Generated, 11, 1)]);
    assert_eq!(restored.snapshot(), observer.snapshot());
    let mut other = identity.clone();
    other.model = format!("{}x", other.model).into();
    assert!(WorkloadObserver::from_json(&other, config, &json).is_err());
    assert!(
        WorkloadObserver::from_json(
            &identity,
            WorkloadConfig {
                max_entries: 1,
                ..config
            },
            &json
        )
        .is_err()
    );
    for mutation in 0..7 {
        let mut bad = snapshot.clone();
        match mutation {
            0 => bad.version += 1,
            1 => bad.config.max_entries = MAX_ENTRIES + 1,
            2 => bad.entries[0].shape.lanes[0].new_tokens = 0,
            3 => bad.entries[0].shape.lanes[0].context_tokens = u32::MAX,
            4 => bad.entries[0].shape.lanes[0].new_tokens = 2,
            5 => bad.entries.push(bad.entries[0].clone()),
            6 => bad.entries[0].shape.lanes = vec![lane(WorkloadRole::Generated, 1, 1); 65].into(),
            _ => unreachable!(),
        }
        assert!(bad.to_json().is_err(), "saved invalid snapshot {mutation}");
        assert!(
            WorkloadObserver::from_json(&identity, config, &serde_json::to_string(&bad)?).is_err(),
            "mutation {mutation}"
        );
    }
    assert!(WorkloadObserver::from_json(&identity, config, &" ".repeat(MAX_JSON_BYTES + 1)).is_err());
    assert!(observer.check_layout(DecoderConfig::default()).is_err());
    Ok(())
}

#[test]
#[ignore = "explicit release observation-path overhead measurement"]
fn observation_overhead() -> Result<()> {
    let observer = WorkloadObserver::new(identity(), WorkloadConfig::default())?;
    let mut worst = 0.;
    for lanes in [1, 16] {
        let count = 200_000;
        let started = std::time::Instant::now();
        for index in 0..count {
            observer.record(
                WorkloadRoute::Append,
                false,
                false,
                (0..lanes).map(|lane| WorkloadLane {
                    role: WorkloadRole::Generated,
                    context_tokens: 1 + ((index + lane * 19) % 1000),
                    new_tokens: 1,
                }),
                Default::default(),
            );
        }
        let ns = started.elapsed().as_nanos() as f64 / f64::from(count);
        if ns > worst {
            worst = ns;
        }
        println!(
            "WORKLOAD_OVERHEAD lanes={lanes} records={count} ns_per_record={ns:.1} entries={}",
            observer.snapshot().entries.len()
        );
    }
    // A diagnostic, not a wall-clock test gate on shared hardware.
    println!("WORKLOAD_OVERHEAD worst_ns={worst:.1}");
    Ok(())
}

fn seed(lanes: Vec<WorkloadLane>) -> WorkloadShape {
    WorkloadShape {
        route: if lanes.len() == 1 && lanes[0].role == WorkloadRole::Generated {
            WorkloadRoute::Generated
        } else {
            WorkloadRoute::Append
        },
        all_logits: false,
        conditioned: false,
        lanes: lanes.into(),
    }
}

#[test]
fn seeds_keep_exact_boundaries_and_real_frequency_under_shared_budgets() -> Result<()> {
    let observer = WorkloadObserver::new(identity(), WorkloadConfig::default())?;
    for _ in 0..3 {
        record(&observer, &[lane(WorkloadRole::Supplied, 0, 9)]);
    }
    for _ in 0..8 {
        record(&observer, &[lane(WorkloadRole::Supplied, 0, 2)]);
    }
    let snapshot = observer.snapshot();
    let shapes = [8, 9, 8, 13].map(|q| seed(vec![lane(WorkloadRole::Supplied, 0, q)]));
    let plan = snapshot.plan_with_seeds(
        PreparationBudget {
            max_cases: 4,
            max_tokens: 32,
            max_lanes: 1,
            prefill_chunk_size: NonZeroUsize::new(16).unwrap(),
        },
        &shapes,
        Some(SeedReservation {
            max_cases: NonZeroUsize::new(2).unwrap(),
            max_tokens: NonZeroU64::new(17).unwrap(),
        }),
    )?;
    assert_eq!(plan.tokens, 19);
    assert_eq!(
        plan.cases.iter().map(|case| case.prompt_lengths[0]).collect::<Vec<_>>(),
        [8, 9, 2]
    );
    assert_eq!(
        plan.cases.iter().map(|case| case.origin).collect::<Vec<_>>(),
        [
            PlannedWorkloadOrigin::Seed,
            PlannedWorkloadOrigin::ObservedAndSeed,
            PlannedWorkloadOrigin::Observed
        ]
    );
    assert_eq!(
        plan.cases.iter().map(|case| case.counts.samples()).collect::<Vec<_>>(),
        [0, 3, 8]
    );
    assert_eq!(
        plan.seeds,
        SeedPlanReport {
            covered: 2,
            duplicates: 1,
            unsupported: 0,
            budget_skipped: 1
        }
    );
    assert_eq!(observer.snapshot(), snapshot);
    // Observations may independently cover a seed even with no reservation.
    let plan = snapshot.plan_with_seeds(
        PreparationBudget {
            max_cases: 2,
            max_tokens: 11,
            max_lanes: 1,
            prefill_chunk_size: NonZeroUsize::new(16).unwrap(),
        },
        &shapes[1..2],
        None,
    )?;
    assert_eq!(plan.tokens, 11);
    assert_eq!(plan.seeds.covered, 1);
    assert_eq!(plan.seeds.budget_skipped, 0);
    assert_eq!(plan.cases[1].origin, PlannedWorkloadOrigin::ObservedAndSeed);
    assert_eq!(plan.cases[1].counts.samples(), 3);
    Ok(())
}

#[test]
fn seed_limits_charge_feedback_and_preserve_unsupported_geometry() -> Result<()> {
    use WorkloadRole::*;
    // Collection's lane limit does not constrain explicit experiments.
    let observer = WorkloadObserver::new(
        identity(),
        WorkloadConfig {
            max_lanes: 1,
            ..Default::default()
        },
    )?;
    let snapshot = observer.snapshot();
    let decode = seed(vec![lane(Generated, 5, 1), lane(Generated, 13, 1)]);
    let mut single_append = seed(vec![lane(Generated, 5, 1)]);
    single_append.route = WorkloadRoute::Append;
    let shapes = vec![
        decode.clone(),
        seed(vec![lane(Supplied, 0, 9)]),
        seed(vec![lane(Supplied, 0, 2), lane(Generated, 5, 1)]),
        WorkloadShape {
            all_logits: true,
            ..seed(vec![lane(Supplied, 0, 7)])
        },
        WorkloadShape {
            conditioned: true,
            ..seed(vec![lane(Supplied, 0, 7)])
        },
        WorkloadShape {
            route: WorkloadRoute::Forward,
            ..seed(vec![lane(Supplied, 0, 7)])
        },
        single_append,
    ];
    let budget = PreparationBudget {
        max_cases: 8,
        max_tokens: 20,
        max_lanes: 2,
        prefill_chunk_size: NonZeroUsize::new(8).unwrap(),
    };
    let reservation = SeedReservation {
        max_cases: NonZeroUsize::new(8).unwrap(),
        max_tokens: NonZeroU64::new(20).unwrap(),
    };
    let plan = snapshot.plan_with_seeds(budget, &shapes, Some(reservation))?;
    assert_eq!(plan.tokens, 20);
    assert_eq!(plan.cases.len(), 1);
    assert_eq!(plan.cases[0].shape, decode);
    assert_eq!(
        plan.seeds,
        SeedPlanReport {
            covered: 1,
            unsupported: 5,
            budget_skipped: 1,
            duplicates: 0
        }
    );
    let cases = plan.materialize(|n| Ok(vec![U24::new(1); n]))?;
    assert_eq!(cases[0].prompts.iter().map(Vec::len).collect::<Vec<_>>(), [5, 13]);
    assert_eq!((cases[0].prefill_chunk_size.get(), cases[0].decode_steps), (8, 1));
    let reduced = snapshot.plan_with_seeds(
        PreparationBudget {
            max_tokens: 19,
            ..budget
        },
        &shapes,
        Some(SeedReservation {
            max_tokens: NonZeroU64::new(19).unwrap(),
            ..reservation
        }),
    )?;
    assert!(reduced.cases.is_empty());
    let single_lane =
        snapshot.plan_with_seeds(PreparationBudget { max_lanes: 1, ..budget }, &shapes, Some(reservation))?;
    assert!(single_lane.cases.is_empty());
    assert_eq!(snapshot, observer.snapshot());
    Ok(())
}

#[test]
fn invalid_seed_inputs_fail_before_materialization() -> Result<()> {
    let snapshot = WorkloadObserver::new(identity(), WorkloadConfig::default())?.snapshot();
    let budget = PreparationBudget {
        max_cases: 2,
        max_tokens: 32,
        max_lanes: 2,
        prefill_chunk_size: NonZeroUsize::new(16).unwrap(),
    };
    let valid = seed(vec![lane(WorkloadRole::Supplied, 0, 8)]);
    for mutation in 0..7 {
        let mut bad = valid.clone();
        match mutation {
            0 => bad.lanes = Box::default(),
            1 => bad.lanes[0].new_tokens = 0,
            2 => bad.lanes[0].context_tokens = u32::MAX,
            3 => bad.lanes[0].new_tokens = 1025,
            4 => bad.lanes[0].role = WorkloadRole::Generated,
            5 => bad.route = WorkloadRoute::Generated,
            _ => bad.lanes = vec![bad.lanes[0]; 65].into(),
        }
        assert!(
            snapshot.plan_with_seeds(budget, &[bad], None).is_err(),
            "mutation {mutation}"
        );
    }
    assert!(snapshot.plan_with_seeds(budget, &vec![valid; 257], None).is_err());
    for (cases, tokens) in [(3, 1), (1, 33)] {
        let reservation = SeedReservation {
            max_cases: NonZeroUsize::new(cases).unwrap(),
            max_tokens: NonZeroU64::new(tokens).unwrap(),
        };
        assert!(snapshot.plan_with_seeds(budget, &[], Some(reservation)).is_err());
    }
    Ok(())
}
