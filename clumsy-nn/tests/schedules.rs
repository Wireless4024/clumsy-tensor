use clumsy_compute::{
    BigDecimal,
    BigInteger,
};
use clumsy_nn::*;

fn schedules() -> StepSchedules<f64> {
    StepSchedules {
        learning_rate: Some(Schedule::Linear {
            start: 1.,
            end: 0.25,
            start_step: 0,
            transition_steps: 3,
        }),
        weight_decay: Some(Schedule::Piecewise {
            initial: 0.,
            points: vec![SchedulePoint { step: 2, value: 0.5 }],
        }),
    }
}
fn builder(state: &VarStore) -> VarBuilder {
    VarBuilder::from_store(state.clone(), DType::F64, Device::Cpu).pp("optimizer")
}

#[clumsy_compute_macros::test]
async fn curve_boundaries_and_integer_clock_are_explicit() -> Result<()> {
    let linear = Schedule::Linear {
        start: 0f64,
        end: 1.,
        start_step: 2,
        transition_steps: 2,
    };
    for (step, value) in [0., 0., 0., 0.5, 1., 1.].into_iter().enumerate() {
        assert_eq!(linear.value_at(step as u64).await?, value);
    }
    assert_eq!(
        Schedule::Linear {
            start: 2f64,
            end: 3.,
            start_step: 0,
            transition_steps: 0
        }
        .value_at(0)
        .await?,
        3.
    );
    let one = Schedule::Linear {
        start: 2f64,
        end: 3.,
        start_step: 0,
        transition_steps: 1,
    };
    assert_eq!(one.value_at(0).await?, 2.);
    assert_eq!(one.value_at(1).await?, 3.);
    let boundary = (1u64 << 53) + 1;
    let piecewise = Schedule::Piecewise {
        initial: 1f32,
        points: vec![
            SchedulePoint {
                step: boundary,
                value: 2.,
            },
            SchedulePoint {
                step: u64::MAX,
                value: 3.,
            },
        ],
    };
    assert_eq!(piecewise.value_at(boundary - 1).await?, 1.);
    assert_eq!(piecewise.value_at(boundary).await?, 2.);
    assert_eq!(piecewise.value_at(u64::MAX).await?, 3.);
    assert!(
        Schedule::Piecewise {
            initial: 1f32,
            points: vec![
                SchedulePoint { step: 2, value: 1. },
                SchedulePoint { step: 2, value: 2. }
            ]
        }
        .validate()
        .is_err()
    );
    assert!(Schedule::Constant(f64::NAN).validate().is_err());
    let cosine = Schedule::Cosine {
        start: 0f64,
        end: 1.,
        start_step: 0,
        transition_steps: 2,
    };
    assert_eq!(cosine.value_at(0).await?, 0.);
    assert!((cosine.value_at(1).await? - 0.5).abs() < 1e-15);
    assert_eq!(cosine.value_at(2).await?, 1.);
    Ok(())
}
#[clumsy_compute_macros::test]
async fn decimal_schedules_keep_raw_endpoints_and_use_decimal_cosine() -> Result<()> {
    type D = BigDecimal<3>;
    let mut coefficient = BigInteger::<3>::ONE;
    for _ in 0..28 {
        coefficient = coefficient * BigInteger::TEN;
    }
    let raw = D::from_parts(coefficient + BigInteger::from(5i32), 29);
    for schedule in [
        Schedule::Constant(raw),
        Schedule::Linear {
            start: raw,
            end: D::ONE,
            start_step: 0,
            transition_steps: 2,
        },
        Schedule::Cosine {
            start: raw,
            end: D::ONE,
            start_step: 0,
            transition_steps: 2,
        },
    ] {
        let value = schedule.value_at(0).await?;
        assert_eq!(value.coefficient(), raw.coefficient());
        assert_eq!(value.scale(), raw.scale());
    }
    let cosine = Schedule::Cosine {
        start: D::ZERO,
        end: D::ONE,
        start_step: 0,
        transition_steps: 2,
    };
    let half = "0.5".parse::<D>()?;
    assert!((cosine.value_at(1).await? - half).abs() < D::from_parts(BigInteger::ONE, 26));
    let linear = Schedule::Linear {
        start: D::ZERO,
        end: D::ONE,
        start_step: 0,
        transition_steps: u64::MAX,
    };
    let near = linear.value_at(u64::MAX - 1).await?;
    assert!(near < D::ONE && near > D::ZERO);
    assert_eq!(linear.value_at(u64::MAX).await?, D::ONE);
    Ok(())
}
macro_rules! resume {
    ($test:ident,$optimizer:ident,$config:expr) => {
        #[clumsy_compute_macros::test]
        async fn $test() -> Result<()> {
            let config = $config;
            let schedule = schedules();
            let model = VarStore::new();
            for name in ["p", "q"] {
                model.insert_parameter(name, TensorMut::from_slice(&[2f64], &[1])?)?;
            }
            let state = VarStore::new();
            let mut optimizer =
                $optimizer::new_scheduled(model.parameters(), config, schedule.clone(), builder(&state)).await?;
            let initial = state.to_safetensors().await?;
            assert!(optimizer.set_learning_rate(0.1).is_err());
            assert_eq!(state.to_safetensors().await?, initial);
            assert_eq!(optimizer.step_with(async |_| Ok(None)).await?, 0);
            assert_eq!(state.to_safetensors().await?, initial);
            let good = Tensor::from_slice(&[2f64], &[1])?;
            let bad = Tensor::from_slice(&[2f64, 2.], &[2])?;
            let before = model.to_safetensors().await?;
            assert!(
                optimizer
                    .step_with(async |p| Ok(Some(if p.name() == "p" {
                        good.clone()
                    } else {
                        bad.clone()
                    })))
                    .await
                    .is_err()
            );
            assert_eq!(model.to_safetensors().await?, before);
            assert_eq!(state.to_safetensors().await?, initial);
            let mut split = None;
            for step in 0..4 {
                assert_eq!(
                    optimizer.next_controls().await?.learning_rate,
                    [1., 0.75, 0.5, 0.25][step]
                );
                let gradient = Tensor::from_slice(&[if step == 2 { 0f64 } else { 2. }], &[1])?;
                optimizer
                    .step_with(async |p| Ok((p.name() == "p" || step % 2 == 1).then(|| gradient.clone())))
                    .await?;
                assert_eq!(
                    optimizer.last_controls()?.unwrap().learning_rate,
                    [1., 0.75, 0.5, 0.25][step]
                );
                assert_eq!(optimizer.config()?, config);
                if step == 1 {
                    let m =
                        VarStore::from_safetensors(&model.to_safetensors().await?, Device::Cpu, LoadMode::Inference)
                            .await?;
                    let s =
                        VarStore::from_safetensors(&state.to_safetensors().await?, Device::Cpu, LoadMode::Inference)
                            .await?;
                    let resumed =
                        $optimizer::new_scheduled(m.parameters(), config, schedule.clone(), builder(&s)).await?;
                    assert!(
                        $optimizer::new_typed(m.parameters(), config, builder(&s))
                            .await
                            .is_err()
                    );
                    split = Some((m, s, resumed));
                } else if step > 1 {
                    split
                        .as_mut()
                        .unwrap()
                        .2
                        .step_with(async |p| Ok((p.name() == "p" || step % 2 == 1).then(|| gradient.clone())))
                        .await?;
                }
            }
            let (resumed_model, resumed_state, _) = split.unwrap();
            assert_eq!(
                model.to_safetensors().await?,
                resumed_model.to_safetensors().await?
            );
            assert_eq!(
                state.to_safetensors().await?,
                resumed_state.to_safetensors().await?
            );
            assert_eq!(optimizer.step_count()?, 4);
            assert_eq!(optimizer.parameter_update_count("p")?, 4);
            assert_eq!(optimizer.parameter_update_count("q")?, 2);
            state.restore_safetensors(&initial).await?;
            assert_eq!(optimizer.step_count()?, 0);
            assert_eq!(optimizer.next_controls().await?.learning_rate, 1.);
            let bad = StepSchedules {
                learning_rate: Some(Schedule::Constant(f64::MAX)),
                weight_decay: Some(Schedule::Constant(f64::MAX)),
            };
            optimizer.set_schedules(bad)?;
            let before_state = state.to_safetensors().await?;
            let before_model = model.to_safetensors().await?;
            assert!(
                optimizer
                    .step_with(async |_| Ok(Some(good.clone())))
                    .await
                    .is_err()
            );
            assert_eq!(state.to_safetensors().await?, before_state);
            assert_eq!(model.to_safetensors().await?, before_model);
            assert_eq!(optimizer.step_with(async |_| Ok(None)).await?, 0);
            assert_eq!(state.to_safetensors().await?, before_state);
            Ok(())
        }
    };
}
resume!(
    adamw_schedule_resume_and_preflight,
    AdamW,
    AdamWConfig::<f64> {
        nesterov: true,
        learning_rate: 0.123,
        weight_decay: 0.,
        ..Default::default()
    }
);
resume!(
    sgd_schedule_resume_and_preflight,
    Sgd,
    SgdConfig::<f64> {
        learning_rate: 0.123,
        momentum: 0.5,
        weight_decay: 0.
    }
);
