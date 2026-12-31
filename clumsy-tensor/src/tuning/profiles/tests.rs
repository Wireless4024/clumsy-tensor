use super::*;
use crate::TuningLevel;
use std::future::poll_fn;
use std::task::Poll;

fn partition(phase: &str, batch: u64) -> WorkloadPartition {
    WorkloadPartition {
        phase: phase.into(),
        context: vec![("batch".into(), batch.to_string())],
    }
}
fn family<'a>(report: &'a ModelProfileReport, group: &str, family: ProfileFamily) -> &'a FamilyProfileReport {
    report
        .groups
        .iter()
        .find(|entry| entry.name == group)
        .unwrap()
        .families
        .iter()
        .find(|entry| entry.family == family)
        .unwrap()
}
async fn yield_once() {
    let mut first = true;
    poll_fn(|context| {
        if first {
            first = false;
            context.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(())
        }
    })
    .await
}

#[test]
fn model_tuning_keeps_policy_when_pending_future_changes_parent() -> Result<()> {
    use std::task::{
        Context,
        Waker,
    };

    fn enabled() -> bool {
        AUTOMATIC_ROWS.try_with(|enabled| *enabled).unwrap_or(true)
    }
    struct CheckDrop<'a>(&'a Cell<Option<bool>>);
    impl Drop for CheckDrop<'_> {
        fn drop(&mut self) {
            self.0.set(Some(enabled()));
        }
    }

    let mut context = Context::from_waker(Waker::noop());
    for expected in [false, true] {
        for cancel in [false, true] {
            let dropped_policy = Cell::new(None);
            let policy = if expected {
                ModelTuning::Automatic
            } else {
                ModelTuning::Exact
            };
            let mut future = Box::pin(policy.scope(|| async {
                let _check_drop = CheckDrop(&dropped_policy);
                assert_eq!(enabled(), expected);
                yield_once().await;
                assert_eq!(enabled(), expected, "resuming must preserve the selected policy");
                Ok(())
            }));
            AUTOMATIC_ROWS.sync_scope(expected, || {
                assert!(future.as_mut().poll(&mut context).is_pending());
            });
            assert!(enabled());
            AUTOMATIC_ROWS.sync_scope(!expected, || {
                if cancel {
                    drop(future);
                } else {
                    let Poll::Ready(result) = future.as_mut().poll(&mut context) else {
                        panic!("the resumed future must complete");
                    };
                    result.unwrap();
                }
                assert_eq!(enabled(), !expected, "the new parent must be restored");
            });
            assert_eq!(
                dropped_policy.get(),
                Some(expected),
                "future destruction must use its own policy"
            );
            assert!(enabled());
        }
    }
    Ok(())
}

#[test]
fn model_tuning_restores_parent_policy_on_completion_error_and_cancellation() -> Result<()> {
    use std::future::{
        pending,
        ready,
    };
    use std::task::{
        Context,
        Waker,
    };
    let enabled = || AUTOMATIC_ROWS.try_with(|enabled| *enabled).unwrap_or(true);
    let mut context = Context::from_waker(Waker::noop());
    assert!(enabled());
    let mut cancelled = Box::pin(ModelTuning::Exact.scope(|| async {
        assert!(!enabled());
        pending::<Result<()>>().await
    }));
    assert!(cancelled.as_mut().poll(&mut context).is_pending());
    assert!(enabled(), "task-local policy must leave each poll");
    drop(cancelled);
    assert!(enabled());

    let mut completed = std::pin::pin!(ModelTuning::Exact.scope(|| async {
        assert!(!enabled());
        ModelTuning::Automatic
            .scope(|| async {
                assert!(enabled());
                ModelTuning::Exact
                    .scope(|| {
                        assert!(!enabled());
                        ready(Ok(()))
                    })
                    .await
            })
            .await?;
        assert!(!enabled());
        anyhow::bail!("model error")
    }));
    let Poll::Ready(result): Poll<Result<()>> = completed.as_mut().poll(&mut context) else {
        panic!("ready scopes must complete");
    };
    assert_eq!(result.unwrap_err().to_string(), "model error");
    assert!(enabled());
    Ok(())
}

#[test]
fn scope_defers_callback_until_poll_and_restores_ambient_context() {
    let model = ModelProfile::new();
    let context = model.context().child("callback");
    let ambient_model = ModelProfile::new();
    let ambient = ambient_model.context();
    let calls = Cell::new(0);
    let forward = || {
        calls.set(calls.get() + 1);
        assert_eq!(current_profile_site(), Some(context.site()));
        record_selection(&context, ProfileFamily::Binary, ProfileProvenance::Heuristic);
        std::future::ready(())
    };

    assert!(current_profile_site().is_none());
    CONTEXT.sync_scope(ambient.clone(), || {
        let cancelled = context.scope(forward);
        assert_eq!(calls.get(), 0);
        assert_eq!(current_profile_site(), Some(ambient.site()));
        drop(cancelled);
        assert_eq!(calls.get(), 0);
        assert_eq!(current_profile_site(), Some(ambient.site()));
        let report = model.report();
        assert!(report.groups.is_empty());
        assert!(report.workloads.is_empty());
        assert_eq!((report.packed_profiles, report.packed_observations), (0, 0));

        let mut polled = std::pin::pin!(context.scope(forward));
        assert_eq!(calls.get(), 0);
        assert_eq!(current_profile_site(), Some(ambient.site()));
        let mut poll_context = std::task::Context::from_waker(std::task::Waker::noop());
        assert_eq!(polled.as_mut().poll(&mut poll_context), Poll::Ready(()));
        assert_eq!(calls.get(), 1);
        assert_eq!(current_profile_site(), Some(ambient.site()));
    });
    assert!(current_profile_site().is_none());
    assert!(ambient_model.report().groups.is_empty());
    assert_eq!(
        family(&model.report(), "callback", ProfileFamily::Binary)
            .counts
            .heuristic,
        1
    );
}

#[test]
fn construction_groups_retain_numeric_identity_and_reject_foreign_sites() -> Result<()> {
    let model = ModelProfile::new();
    let root = model.context();
    let gate = root.child("mlp").child("gate");
    assert_eq!(gate.site(), root.child("mlp.gate").site());
    assert_eq!(gate.root().site(), root.site());
    assert_ne!(gate.site(), root.child("mlp.down").site());
    let other = ModelProfile::new();
    assert!(
        other
            .workload(
                "tokens",
                1..=512,
                partition("prefill", 1),
                &[PackedRowBinding {
                    site: gate.site(),
                    scale: 2
                }]
            )
            .is_err()
    );
    assert!(
        model
            .workload(
                "tokens",
                1..=512,
                partition("prefill", 1),
                &[
                    PackedRowBinding {
                        site: gate.site(),
                        scale: 1
                    },
                    PackedRowBinding {
                        site: gate.site(),
                        scale: 2
                    },
                ]
            )
            .is_err()
    );
    assert!(
        model
            .workload(
                "tokens",
                1..=512,
                partition("prefill", 1),
                &[PackedRowBinding {
                    site: gate.site(),
                    scale: 0
                }]
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn captured_site_cannot_bind_to_an_unrelated_owner_on_another_thread() -> Result<()> {
    let site = std::thread::spawn(|| ModelProfile::new().context().site())
        .join()
        .unwrap();
    let model = ModelProfile::new();
    assert_ne!(site, model.context().site());
    let error = model
        .workload(
            "tokens",
            1..=512,
            partition("prefill", 1),
            &[PackedRowBinding { site, scale: 1 }],
        )
        .unwrap_err();
    assert!(error.to_string().contains("another model profile"));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn root_coordinate_phase_and_fixed_context_remain_separate() -> Result<()> {
    let model = ModelProfile::new();
    let gate = model.context().child("mlp.gate");
    let prefill = model.workload("tokens", 1..=512, partition("prefill", 2), &[])?;
    let repeated = model.workload("tokens", 1..=512, partition("prefill", 2), &[])?;
    assert!(Rc::ptr_eq(&prefill.workload, &repeated.workload));
    let decode = model.workload("tokens", 1..=512, partition("decode", 2), &[])?;
    let other_batch = model.workload("tokens", 1..=512, partition("prefill", 1), &[])?;
    for (scope, extent, provenance) in [
        (
            &prefill,
            32,
            ProfileProvenance::Measured {
                searched_level: TuningLevel::Plans,
            },
        ),
        (
            &prefill,
            512,
            ProfileProvenance::Measured {
                searched_level: TuningLevel::Parameters,
            },
        ),
        (&repeated, 100, ProfileProvenance::Prediction { measured_at: 32 }),
        (&decode, 1, ProfileProvenance::Heuristic),
        (
            &other_batch,
            32,
            ProfileProvenance::ExactCache {
                searched_level: TuningLevel::Parameters,
            },
        ),
    ] {
        scope
            .scope_at(extent, || {
                gate.scope(|| async {
                    yield_once().await;
                    let active = active_context().unwrap();
                    assert_eq!(active.site(), gate.site());
                    let point = current_workload(&active).unwrap();
                    assert_eq!(point.extent, extent);
                    assert_eq!(point.workload.axis, "tokens");
                    record_selection(&active, ProfileFamily::PackedMatmul, provenance);
                    Ok(())
                })
            })
            .await?;
    }
    let report = model.report();
    assert_eq!(report.workloads.len(), 3);
    assert_eq!(
        report.workloads[0]
            .points
            .iter()
            .map(|point| point.extent)
            .collect::<Vec<_>>(),
        [32, 100, 512]
    );
    let predicted = &report.workloads[0].points[1].groups[0].families[0];
    assert_eq!(predicted.counts.predicted, 1);
    assert_eq!(predicted.counts.measured, 0);
    assert_eq!(predicted.last, Some(ProfileProvenance::Prediction { measured_at: 32 }));
    assert_eq!(
        predicted.prediction_coordinate,
        Some(PredictionCoordinate::WorkloadRoot)
    );
    assert_eq!(
        family(&report, "mlp.gate", ProfileFamily::PackedMatmul).counts.measured,
        2
    );
    assert_eq!(report.workloads[1].partition.phase, "decode");
    assert_eq!(report.workloads[2].partition.context, [("batch".into(), "1".into())]);
    assert!(current_profile_site().is_none());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn absent_and_bypassed_scopes_never_construct_workload_metadata_or_points() -> Result<()> {
    let metadata_calls = Cell::new(0);
    let step = || {
        metadata_calls.set(metadata_calls.get() + 1);
        WorkloadStep {
            partition: partition("prefill", 1),
            axis: Some(("tokens".into(), 32)),
        }
    };
    with_workload_step(step, || async { Ok(()) }).await?;
    assert_eq!(metadata_calls.get(), 0);
    let model = ModelProfile::new();
    let workload = model.workload("tokens", 1..=64, partition("prefill", 1), &[])?;
    model
        .context()
        .scope(|| {
            crate::without_tuning(|| async {
                with_workload_step(step, || async {
                    unenrolled(ProfileFamily::Unary);
                    Ok(())
                })
                .await?;
                // Bypass does not even bind a cold point or inspect its declared domain.
                workload
                    .scope_at(100, || observe(ProfileFamily::Matmul, || async { Ok(()) }))
                    .await
            })
        })
        .await?;
    assert_eq!(metadata_calls.get(), 0);
    let report = model.report();
    assert!(report.groups.is_empty());
    assert_eq!(report.workloads.len(), 1);
    assert!(report.workloads[0].points.is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn ragged_preparation_suspends_an_inherited_scalar_coordinate() -> Result<()> {
    let model = ModelProfile::new();
    let workload = model.workload("tokens", 1..=512, partition("prefill", 2), &[])?;
    workload
        .scope_at(32, || {
            with_workload_step(
                || WorkloadStep {
                    partition: WorkloadPartition {
                        phase: "prefill".into(),
                        context: vec![("lane_tokens".into(), "[32, 7]".into())],
                    },
                    axis: None,
                },
                || async {
                    let context = active_context().unwrap();
                    assert!(current_workload(&context).is_none());
                    unenrolled(ProfileFamily::Binary);
                    Ok(())
                },
            )
        })
        .await?;
    let report = model.report();
    assert_eq!(family(&report, "", ProfileFamily::Binary).counts.unenrolled, 1);
    assert!(report.workloads[0].points[0].groups.is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preparation_step_registers_actual_phase_context_and_coordinate_lazily() -> Result<()> {
    let model = ModelProfile::new();
    model
        .context()
        .scope(|| {
            with_workload_step(
                || WorkloadStep {
                    partition: WorkloadPartition {
                        phase: "decode".into(),
                        context: vec![("kv_lengths".into(), "[32, 64]".into()), ("batch".into(), "2".into())],
                    },
                    axis: Some(("tokens".into(), 1)),
                },
                || async {
                    let active = active_context().unwrap();
                    record_selection(
                        &active,
                        ProfileFamily::Binary,
                        ProfileProvenance::ExactCache {
                            searched_level: TuningLevel::Plans,
                        },
                    );
                    Ok(())
                },
            )
        })
        .await?;
    let report = model.report();
    assert_eq!(report.workloads.len(), 1);
    let workload = &report.workloads[0];
    assert_eq!(workload.axis, "tokens");
    assert_eq!(workload.partition.phase, "decode");
    assert_eq!(
        workload.partition.context,
        [("batch".into(), "2".into()), ("kv_lengths".into(), "[32, 64]".into())]
    );
    assert_eq!(workload.points[0].extent, 1);
    assert_eq!(workload.points[0].groups[0].families[0].counts.exact_cache, 1);
    assert_eq!(report.packed_profiles, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn interleaved_invocations_cannot_claim_each_others_selection() -> Result<()> {
    let model = ModelProfile::new();
    let context = model.context();
    context
        .scope(|| async {
            let selected = observe(ProfileFamily::Binary, || async {
                yield_once().await;
                record_selection(
                    &context,
                    ProfileFamily::Binary,
                    ProfileProvenance::Measured {
                        searched_level: TuningLevel::Plans,
                    },
                );
                Ok(())
            });
            let ordinary = observe(ProfileFamily::Binary, || async {
                yield_once().await;
                Ok(())
            });
            let (selected, ordinary) = futures_util::future::join(selected, ordinary).await;
            selected?;
            ordinary
        })
        .await?;
    let report = model.report();
    let counts = family(&report, "", ProfileFamily::Binary).counts;
    assert_eq!(counts.measured, 1);
    assert_eq!(counts.unenrolled, 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn nested_reentry_reports_one_numerical_path_and_other_models_do_not_inherit_points() -> Result<()> {
    let model = ModelProfile::new();
    let other = ModelProfile::new();
    let other_context = other.context();
    let workload = model.workload("tokens", 1..=512, partition("prefill", 1), &[])?;
    workload
        .scope_at(32, || {
            other_context.scope(|| {
                observe(ProfileFamily::Matmul, || async {
                    observe(ProfileFamily::Matmul, || async { Ok(()) }).await
                })
            })
        })
        .await?;
    assert!(model.report().groups.is_empty());
    assert!(model.report().workloads[0].points[0].groups.is_empty());
    assert_eq!(family(&other.report(), "", ProfileFamily::Matmul).counts.unenrolled, 1);
    assert!(other.report().workloads.is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn explicit_operation_prediction_keeps_its_row_coordinate_in_model_reports() -> Result<()> {
    let model = ModelProfile::new();
    let workload = model.workload("tokens", 1..=512, partition("prefill", 2), &[])?;
    workload
        .scope_at(100, || {
            observe(ProfileFamily::Matmul, || async {
                record_selection_at(
                    &active_context().unwrap(),
                    ProfileFamily::PackedMatmul,
                    ProfileProvenance::Prediction { measured_at: 64 },
                    PredictionCoordinate::PackedRows,
                );
                Ok(())
            })
        })
        .await?;
    let report = model.report();
    let point = &report.workloads[0].points[0];
    assert_eq!(point.extent, 100);
    assert_eq!(point.groups[0].families.len(), 1);
    let selection = &point.groups[0].families[0];
    assert_eq!(selection.family, ProfileFamily::PackedMatmul);
    assert_eq!(selection.last, Some(ProfileProvenance::Prediction { measured_at: 64 }));
    assert_eq!(selection.prediction_coordinate, Some(PredictionCoordinate::PackedRows));
    assert_eq!(selection.counts.predicted, 1);
    assert_eq!(selection.counts.measured, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bypassed_workload_suspends_outer_coordinate_when_inner_tuning_reenables() -> Result<()> {
    let model = ModelProfile::new();
    let workload = model.workload("tokens", 1..=512, partition("prefill", 1), &[])?;
    workload
        .scope_at(32, || {
            crate::without_tuning(|| {
                workload.scope_at(100, || {
                    crate::do_tuning(TuningLevel::Plans, || async {
                        assert!(current_workload(&active_context().unwrap()).is_none());
                        unenrolled(ProfileFamily::Binary);
                        Ok(())
                    })
                })
            })
        })
        .await?;
    let report = model.report();
    assert_eq!(family(&report, "", ProfileFamily::Binary).counts.unenrolled, 1);
    assert_eq!(report.workloads[0].points.len(), 1);
    assert_eq!(report.workloads[0].points[0].extent, 32);
    assert!(report.workloads[0].points[0].groups.is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bypassed_preparation_step_suspends_outer_coordinate_without_building_metadata() -> Result<()> {
    let model = ModelProfile::new();
    let workload = model.workload("tokens", 1..=512, partition("prefill", 1), &[])?;
    let metadata_calls = Cell::new(0);
    workload
        .scope_at(32, || {
            crate::without_tuning(|| {
                with_workload_step(
                    || {
                        metadata_calls.set(metadata_calls.get() + 1);
                        WorkloadStep {
                            partition: partition("decode", 1),
                            axis: Some(("tokens".into(), 1)),
                        }
                    },
                    || {
                        crate::do_tuning(TuningLevel::Plans, || async {
                            assert!(current_workload(&active_context().unwrap()).is_none());
                            unenrolled(ProfileFamily::Binary);
                            Ok(())
                        })
                    },
                )
            })
        })
        .await?;
    assert_eq!(metadata_calls.get(), 0);
    let report = model.report();
    assert_eq!(family(&report, "", ProfileFamily::Binary).counts.unenrolled, 1);
    assert_eq!(report.workloads.len(), 1);
    assert!(report.workloads[0].points[0].groups.is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn model_tuning_keeps_absent_root_when_resumed_under_an_automatic_root() -> Result<()> {
    use std::task::{
        Context,
        Waker,
    };
    let model = ModelProfile::new();
    let workload = model.workload("tokens", 1..=512, partition("initial", 1), &[])?;
    let mut context = Context::from_waker(Waker::noop());
    for policy in [ModelTuning::Automatic, ModelTuning::Exact] {
        let mut future = std::pin::pin!(policy.scope(|| async {
            assert!(current_workload(&model.context()).is_none());
            yield_once().await;
            assert!(
                current_workload(&model.context()).is_none(),
                "a resumed boundary must not acquire a root"
            );
            Ok(())
        }));
        assert!(future.as_mut().poll(&mut context).is_pending());
        with_default_workload(Some((&workload, 32)), || async {
            assert_eq!(current_workload(&model.context()).unwrap().extent, 32);
            let Poll::Ready(result) = future.as_mut().poll(&mut context) else {
                panic!("the resumed future must complete");
            };
            result?;
            assert_eq!(current_workload(&model.context()).unwrap().extent, 32);
            Ok(())
        })
        .await?;
        assert!(current_workload(&model.context()).is_none());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn model_tuning_keeps_explicit_root_when_resumed_outside_its_caller() -> Result<()> {
    use std::task::{
        Context,
        Waker,
    };
    let model = ModelProfile::new();
    let automatic = model.workload("tokens", 1..=512, partition("initial", 1), &[])?;
    let explicit = model.workload("rows", 1..=512, partition("caller", 1), &[])?;
    let child = model.context().child("caller");
    let mut context = Context::from_waker(Waker::noop());
    for policy in [
        ModelTuning::Automatic,
        ModelTuning::Exact,
        ModelTuning::Workload(&automatic, 32),
    ] {
        let mut future = std::pin::pin!(policy.scope(|| async {
            assert_eq!(current_workload(&model.context()).unwrap().extent, 7);
            assert_eq!(current_profile_site(), Some(child.site()));
            yield_once().await;
            assert_eq!(current_workload(&model.context()).unwrap().extent, 7);
            assert_eq!(current_profile_site(), Some(child.site()));
            Ok(())
        }));
        explicit
            .scope_at(7, || {
                child.scope(|| async {
                    assert!(future.as_mut().poll(&mut context).is_pending());
                    Ok(())
                })
            })
            .await?;
        assert!(current_workload(&model.context()).is_none());
        assert!(current_profile_site().is_none());
        let Poll::Ready(result) = future.as_mut().poll(&mut context) else {
            panic!("the resumed future must complete");
        };
        result?;
        assert!(current_workload(&model.context()).is_none());
        assert!(current_profile_site().is_none());
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn automatic_workload_replaces_step_labels_but_respects_explicit_scopes() -> Result<()> {
    let model = ModelProfile::new();
    let automatic = model
        .context()
        .workload("tokens", 2..=512, partition("initial", 1), &[])?;
    model
        .context()
        .scope(|| {
            with_workload_step(
                || WorkloadStep {
                    partition: partition("prefill", 1),
                    axis: Some(("tokens".into(), 32)),
                },
                || {
                    with_default_workload(Some((&automatic, 32)), || async {
                        yield_once().await;
                        let active = current_workload(&active_context().unwrap()).unwrap();
                        assert!(Rc::ptr_eq(&active.workload, &automatic.workload));
                        unenrolled(ProfileFamily::Matmul);
                        Ok(())
                    })
                },
            )
        })
        .await?;
    let explicit = model.workload("rows", 1..=512, partition("caller", 1), &[])?;
    explicit
        .scope_at(7, || {
            with_default_workload(Some((&automatic, 100)), || async {
                yield_once().await;
                assert_eq!(current_workload(&active_context().unwrap()).unwrap().extent, 7);
                with_default_workload(None, || async {
                    assert_eq!(current_workload(&active_context().unwrap()).unwrap().extent, 7);
                    unenrolled(ProfileFamily::Binary);
                    Ok(())
                })
                .await
            })
        })
        .await?;
    assert_eq!(automatic.workload.points.borrow().len(), 1);
    assert_eq!(explicit.workload.points.borrow().len(), 1);
    assert!(
        model
            .report()
            .workloads
            .iter()
            .find(|w| w.partition.phase == "prefill")
            .unwrap()
            .points[0]
            .groups
            .is_empty()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unsupported_and_bypassed_boundaries_suspend_automatic_coordinates() -> Result<()> {
    let model = ModelProfile::new();
    let workload = model.workload("tokens", 2..=512, partition("initial", 1), &[])?;
    with_default_workload(Some((&workload, 32)), || async {
        with_default_workload(None, || async {
            yield_once().await;
            assert!(current_workload(&active_context().unwrap()).is_none());
            unenrolled(ProfileFamily::Binary);
            Ok(())
        })
        .await?;
        assert_eq!(current_workload(&active_context().unwrap()).unwrap().extent, 32);
        crate::without_tuning(|| {
            with_default_workload(Some((&workload, 999)), || {
                crate::do_tuning(TuningLevel::Plans, || async {
                    assert!(current_workload(&active_context().unwrap()).is_none());
                    unenrolled(ProfileFamily::Binary);
                    Ok(())
                })
            })
        })
        .await
    })
    .await?;
    let report = model.report();
    assert_eq!(family(&report, "", ProfileFamily::Binary).counts.unenrolled, 2);
    assert_eq!(report.workloads[0].points.len(), 1);
    assert!(report.workloads[0].points[0].groups.is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cancelling_a_cleared_pending_scope_releases_its_point_lease() -> Result<()> {
    let model = ModelProfile::with_workload_limits(WorkloadLimits {
        partitions: 1,
        points: 1,
    });
    let workload = model.workload("tokens", 1..=10, partition("pending", 1), &[])?;
    let mut pending = Box::pin(workload.scope_at(1, std::future::pending::<Result<()>>));
    poll_fn(|cx| {
        assert!(pending.as_mut().poll(cx).is_pending());
        Poll::Ready(())
    })
    .await;
    model.clear();
    assert_eq!((model.stats().indexed_points, model.stats().live_points), (0, 1));
    drop(pending);
    assert_eq!(model.stats().live_points, 0);
    workload.scope_at(2, || async { Ok(()) }).await?;
    assert_eq!(model.stats().live_points, 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn workloads_share_a_live_point_budget_and_clear_preserves_sites() -> Result<()> {
    let model = ModelProfile::with_workload_limits(WorkloadLimits {
        partitions: 1,
        points: 2,
    });
    let child = model.context().child("projection");
    let site = child.site();
    let first = model.workload("tokens", 1..=100, partition("first", 1), &[])?;
    for (extent, origin) in [(1, ScopeOrigin::Explicit), (2, ScopeOrigin::Automatic)] {
        first
            .scope(extent, origin, || async {
                unenrolled(ProfileFamily::Matmul);
                Ok(())
            })
            .await?;
    }
    let second = model.workload("tokens", 1..=100, partition("second", 1), &[])?;
    second
        .scope(3, ScopeOrigin::Step, || async {
            let active = current_workload(&active_context().unwrap()).unwrap();
            assert_eq!(active.extent, 3);
            assert!(active.point.is_none());
            unenrolled(ProfileFamily::Matmul);
            Ok(())
        })
        .await?;
    let stats = model.stats();
    assert_eq!((stats.partitions, stats.indexed_points, stats.live_points), (1, 0, 2));
    assert_eq!((stats.workload_evictions, stats.omitted_points), (1, 1));
    first
        .scope_at(1, || async {
            unenrolled(ProfileFamily::Matmul);
            Ok(())
        })
        .await?;
    assert_eq!(family(&model.report(), "", ProfileFamily::Matmul).counts.unenrolled, 4);
    drop(first);
    assert_eq!(model.stats().live_points, 0);
    second
        .scope_at(3, || async {
            let bytes = model.stats().estimated_bytes;
            model.clear();
            assert_eq!((model.stats().indexed_points, model.stats().live_points), (0, 1));
            assert!(model.stats().estimated_bytes < bytes);
            yield_once().await;
            assert_eq!(model.context().child("projection").site(), site);
            child
                .scope(|| async {
                    unenrolled(ProfileFamily::Binary);
                    Ok(())
                })
                .await
        })
        .await?;
    assert_eq!(model.stats().live_points, 0);
    assert_eq!(
        family(&model.report(), "projection", ProfileFamily::Binary)
            .counts
            .unenrolled,
        1
    );
    second.scope_at(4, || async { Ok(()) }).await?;
    assert_eq!(model.stats().live_points, 1);
    drop(second);
    assert_eq!(model.stats().live_points, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn automatic_point_retention_is_bounded_without_losing_current_selection_or_totals() -> Result<()> {
    let model = ModelProfile::new();
    let workload = model.workload("tokens", 1..=512, partition("initial", 1), &[])?;
    for extent in 1..=100 {
        with_default_workload(Some((&workload, extent)), || async {
            let active = current_workload(&active_context().unwrap()).unwrap();
            assert_eq!(active.extent, extent);
            assert!(Rc::ptr_eq(&active.workload, &workload.workload));
            unenrolled(ProfileFamily::Matmul);
            Ok(())
        })
        .await?;
    }
    with_default_workload(Some((&workload, 1)), || async {
        unenrolled(ProfileFamily::Matmul);
        Ok(())
    })
    .await?;
    let report = model.report();
    assert_eq!(family(&report, "", ProfileFamily::Matmul).counts.unenrolled, 101);
    assert_eq!(report.workloads[0].points.len(), WorkloadLimits::default().points);
    assert_eq!(report.workloads[0].points[0].groups[0].families[0].counts.unenrolled, 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn explicit_coordinate_restores_the_requested_owner_inside_a_foreign_context() -> Result<()> {
    let model = ModelProfile::new();
    let other = ModelProfile::new();
    let other_context = other.context();
    let explicit = model.workload("rows", 1..=512, partition("caller", 1), &[])?;
    let automatic = model.workload("tokens", 1..=512, partition("initial", 1), &[])?;
    explicit
        .scope_at(7, || {
            other_context.scope(|| async {
                with_default_workload(Some((&automatic, 32)), || async {
                    yield_once().await;
                    let context = active_context().unwrap();
                    assert_eq!(context.model.0.id, model.0.id);
                    assert_eq!(current_workload(&context).unwrap().extent, 7);
                    unenrolled(ProfileFamily::Matmul);
                    Ok(())
                })
                .await?;
                assert_eq!(active_context().unwrap().model.0.id, other.0.id);
                Ok(())
            })
        })
        .await?;
    assert!(other.report().groups.is_empty());
    assert_eq!(family(&model.report(), "", ProfileFamily::Matmul).counts.unenrolled, 1);
    assert!(automatic.workload.points.borrow().is_empty());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bypassed_automatic_workload_restores_owner_without_creating_a_point() -> Result<()> {
    let model = ModelProfile::new();
    let other = ModelProfile::new();
    let automatic = model.workload("tokens", 2..=512, partition("initial", 1), &[])?;
    other
        .context()
        .scope(|| async {
            crate::without_tuning(|| {
                with_default_workload(Some((&automatic, 999)), || {
                    crate::do_tuning(TuningLevel::Plans, || async {
                        yield_once().await;
                        let context = active_context().unwrap();
                        assert_eq!(context.model.0.id, model.0.id);
                        assert!(current_workload(&context).is_none());
                        unenrolled(ProfileFamily::Matmul);
                        Ok(())
                    })
                })
            })
            .await?;
            assert_eq!(active_context().unwrap().model.0.id, other.0.id);
            Ok::<_, anyhow::Error>(())
        })
        .await?;
    assert!(other.report().groups.is_empty());
    assert_eq!(family(&model.report(), "", ProfileFamily::Matmul).counts.unenrolled, 1);
    assert!(automatic.workload.points.borrow().is_empty());
    Ok(())
}
