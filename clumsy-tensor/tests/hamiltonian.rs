//! Integrator contracts plus the same public scientific verification on each owner.
use clumsy_tensor::autograd::{
    self,
    ConstantOutputs,
};
use clumsy_tensor::dynamics::{
    energy_gradient_graph,
    verlet_step,
};
use clumsy_tensor::{
    DType,
    Device,
    Result,
    Tensor,
    no_grad,
};
use std::cell::Cell;
#[path = "../examples/common/hamiltonian.rs"]
mod hamiltonian;
#[path = "../examples/common/hamiltonian_fit.rs"]
mod hamiltonian_fit;

fn scalar(value: f64) -> Result<Tensor> {
    Tensor::from_slice(&[value], &[])
}
fn value(tensor: &Tensor) -> Result<f64> {
    Ok(tensor.as_slice::<f64>()?[0])
}
async fn verify(device: &Device, dtype: DType) -> Result<()> {
    let report = hamiltonian::run(device, dtype).await?;
    println!("HAMILTONIAN {report}");
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_f32() -> Result<()> {
    verify(&Device::Cpu, DType::F32).await
}
#[clumsy_compute_macros::test]
async fn cpu_f64() -> Result<()> {
    verify(&Device::Cpu, DType::F64).await
}
#[clumsy_compute_macros::test]
async fn cpu_decimal128() -> Result<()> {
    verify(&Device::Cpu, DType::DECIMAL128).await
}
#[clumsy_compute_macros::test]
async fn cpu_decimal512() -> Result<()> {
    verify(&Device::Cpu, DType::DECIMAL512).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires an explicitly selected native device and matching images"]
async fn native_floats() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu), "select CLUMSY_DEVICE=cuda(N) or hip(N)");
    verify(&device, DType::F32).await?;
    verify(&device, DType::F64).await?;
    let q = Tensor::from_slice_on(&[1f64], &[], &device).await?;
    let h = Tensor::from_slice_on(&[0.1f64], &[], &device).await?;
    let called = Cell::new(false);
    assert!(
        verlet_step(
            &q,
            &q,
            &scalar(0.1)?,
            async |x: &Tensor| {
                called.set(true);
                Ok(x.clone())
            },
            async |x: &Tensor| {
                called.set(true);
                Ok(x.clone())
            }
        )
        .await
        .is_err()
    );
    assert!(!called.get(), "mixed-owner controls reached a callback");
    assert!(
        verlet_step(
            &q,
            &q,
            &h,
            async |x: &Tensor| {
                called.set(true);
                Ok(x.clone())
            },
            async |_: &Tensor| scalar(1.)
        )
        .await
        .is_err()
    );
    assert!(!called.get(), "mixed-owner force reached the next stage");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn callbacks_validate_metadata_and_preserve_stage_order() -> Result<()> {
    let q = scalar(1.)?;
    let p = scalar(0.5)?;
    let h = scalar(0.5)?;
    let stage = Cell::new(0);
    let (next_q, next_p) = verlet_step(
        &q,
        &p,
        &h,
        async |p: &Tensor| {
            assert_eq!(stage.replace(2), 1);
            assert_eq!(value(p)?, 0.);
            Ok(p.clone())
        },
        async |q: &Tensor| {
            let previous = stage.get();
            assert!(previous == 0 || previous == 2);
            stage.set(previous + 1);
            q.add(q).await
        },
    )
    .await?;
    assert_eq!(stage.get(), 3);
    assert_eq!(value(&next_q)?, 1.);
    assert_eq!(value(&next_p)?, -0.5);
    assert_eq!(value(&q)?, 1.);
    assert_eq!(value(&p)?, 0.5);
    assert_eq!(value(&h)?, 0.5);
    for bad_h in [
        Tensor::from_slice(&[0.5f64], &[1])?,
        Tensor::from_slice(&[0.5f32], &[])?,
    ] {
        let called = Cell::new(false);
        assert!(
            verlet_step(
                &q,
                &p,
                &bad_h,
                async |x: &Tensor| {
                    called.set(true);
                    Ok(x.clone())
                },
                async |x: &Tensor| {
                    called.set(true);
                    Ok(x.clone())
                }
            )
            .await
            .is_err()
        );
        assert!(!called.get());
    }
    for malformed in [Tensor::from_slice(&[1f64], &[1])?, Tensor::from_slice(&[1f32], &[])?] {
        let kinetic = Cell::new(false);
        assert!(
            verlet_step(
                &q,
                &p,
                &h,
                async |x: &Tensor| {
                    kinetic.set(true);
                    Ok(x.clone())
                },
                async |_: &Tensor| Ok(malformed.clone())
            )
            .await
            .is_err()
        );
        assert!(!kinetic.get());
    }
    let narrow = Tensor::from_slice(&[1f32], &[])?.with_grad_dtype(DType::F64)?;
    let called = Cell::new(false);
    assert!(
        verlet_step(
            &narrow,
            &narrow,
            &Tensor::from_slice(&[0.5f32], &[])?,
            async |x: &Tensor| {
                called.set(true);
                Ok(x.clone())
            },
            async |x: &Tensor| {
                called.set(true);
                Ok(x.clone())
            }
        )
        .await
        .is_err()
    );
    assert!(!called.get());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn zero_timestep_retains_its_derivative() -> Result<()> {
    let q = scalar(1.)?.with_grad()?;
    let p = scalar(0.5)?.with_grad()?;
    let h = scalar(0.)?.with_grad()?;
    let (q1, p1) = verlet_step(
        &q,
        &p,
        &h,
        async |x: &Tensor| Ok(x.clone()),
        async |x: &Tensor| x.add(x).await,
    )
    .await?;
    assert_eq!(value(&q1)?, 1.);
    assert_eq!(value(&p1)?, 0.5);
    let loss = q1.add(&p1.add(&p1).await?).await?;
    let derivative = autograd::grad(&loss, &[&h]).await?;
    assert_eq!(value(&derivative[0])?, -3.5);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn energy_adapter_constants_recording_and_parameter_history() -> Result<()> {
    let untracked = scalar(3.)?;
    let theta = scalar(2.)?.with_grad()?;
    let force = no_grad(energy_gradient_graph(
        &untracked,
        ConstantOutputs::Reject,
        async |x: &Tensor| x.sqr().await?.mul(&theta).await?.mul_scalar(0.5f64).await,
    ))
    .await?;
    assert!(force.requires_grad());
    assert!(!untracked.requires_grad());
    assert_eq!(value(&force)?, 6.);
    assert_eq!(value(&autograd::grad(&force, &[&theta]).await?[0])?, 3.);
    let zero = energy_gradient_graph(&untracked, ConstantOutputs::Allow, async |_: &Tensor| scalar(7.)).await?;
    assert_eq!(value(&zero)?, 0.);
    assert!(
        energy_gradient_graph(&untracked, ConstantOutputs::Reject, async |_: &Tensor| { scalar(7.) })
            .await
            .is_err()
    );
    let disconnected = energy_gradient_graph(&untracked, ConstantOutputs::Reject, async |_: &Tensor| {
        theta.sqr().await
    })
    .await?;
    assert_eq!(value(&disconnected)?, 0.);
    assert!(
        energy_gradient_graph(&untracked, ConstantOutputs::Allow, async |_: &Tensor| {
            Tensor::from_slice(&[1f64], &[1])
        })
        .await
        .is_err()
    );
    assert!(
        energy_gradient_graph(&untracked, ConstantOutputs::Allow, async |_: &Tensor| {
            Tensor::from_slice(&[1f32], &[])
        })
        .await
        .is_err()
    );
    let q = untracked.with_grad()?;
    let p = scalar(0.5)?.with_grad()?;
    let h = scalar(0.1)?.with_grad()?;
    let (q1, p1) = no_grad(verlet_step(
        &q,
        &p,
        &h,
        async |p: &Tensor| {
            energy_gradient_graph(p, ConstantOutputs::Reject, async |x: &Tensor| {
                x.sqr().await?.mul_scalar(0.5f64).await
            })
            .await
        },
        async |q: &Tensor| {
            energy_gradient_graph(q, ConstantOutputs::Reject, async |x: &Tensor| {
                x.sqr().await?.mul(&theta).await?.mul_scalar(0.5f64).await
            })
            .await
        },
    ))
    .await?;
    assert!(!q1.requires_grad() && !p1.requires_grad());
    assert!(
        q.sqr().await?.requires_grad(),
        "energy adapter failed to restore the outer recording mode"
    );
    Ok(())
}

async fn verify_fit(device: &Device, dtype: DType) -> Result<()> {
    let report = hamiltonian_fit::run(
        device,
        dtype,
        hamiltonian_fit::DEFAULT_ITERATIONS,
        hamiltonian_fit::FitOptions::new(
            hamiltonian_fit::Model::Duffing,
            hamiltonian_fit::Optimizer::Sgd,
            hamiltonian_fit::Observation::FullState,
        ),
    )
    .await?;
    assert_eq!(report["updates"], hamiltonian_fit::DEFAULT_ITERATIONS);
    assert_eq!(report["acceptance"]["passed"], true, "{report}");
    println!("HAMILTONIAN_FIT {report}");
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_fit_f32() -> Result<()> {
    verify_fit(&Device::Cpu, DType::F32).await
}
#[clumsy_compute_macros::test]
async fn cpu_fit_f64() -> Result<()> {
    verify_fit(&Device::Cpu, DType::F64).await
}
#[clumsy_compute_macros::test]
async fn cpu_fit_decimal_updates() -> Result<()> {
    for dtype in [DType::DECIMAL128, DType::DECIMAL512] {
        let report = hamiltonian_fit::run(
            &Device::Cpu,
            dtype,
            2,
            hamiltonian_fit::FitOptions::new(
                hamiltonian_fit::Model::Duffing,
                hamiltonian_fit::Optimizer::Sgd,
                hamiltonian_fit::Observation::FullState,
            ),
        )
        .await?;
        assert_eq!(report["updates"], 2);
        assert!(report["training"]["loss_ratio"].as_f64().unwrap() < 1.);
        assert_ne!(report["initial_parameters"], report["parameters"]);
    }
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires an explicitly selected native device and matching images"]
async fn native_fit_floats() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu), "select CLUMSY_DEVICE=cuda(N) or hip(N)");
    verify_fit(&device, DType::F32).await?;
    verify_fit(&device, DType::F64).await
}

async fn verify_neural_fit(device: &Device, dtype: DType) -> Result<()> {
    let model = hamiltonian_fit::Model::Neural;
    let report = hamiltonian_fit::run(
        device,
        dtype,
        model.default_iterations(),
        hamiltonian_fit::FitOptions::new(
            model,
            hamiltonian_fit::Optimizer::Sgd,
            hamiltonian_fit::Observation::FullState,
        ),
    )
    .await?;
    assert_eq!(report["updates"], model.default_iterations());
    assert_eq!(report["acceptance"]["passed"], true, "{report}");
    assert_eq!(report["gradient_check"]["checks"].as_array().unwrap().len(), 6);
    assert_eq!(report["parameters"].as_array().unwrap().len(), 12);
    println!("HAMILTONIAN_NEURAL_FIT {report}");
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_neural_fit_f32() -> Result<()> {
    verify_neural_fit(&Device::Cpu, DType::F32).await
}
#[clumsy_compute_macros::test]
async fn cpu_neural_fit_f64() -> Result<()> {
    verify_neural_fit(&Device::Cpu, DType::F64).await
}
async fn verify_neural_fit_decimal_updates(dtype: DType) -> Result<()> {
    let report = hamiltonian_fit::run(
        &Device::Cpu,
        dtype,
        2,
        hamiltonian_fit::FitOptions::new(
            hamiltonian_fit::Model::Neural,
            hamiltonian_fit::Optimizer::Sgd,
            hamiltonian_fit::Observation::FullState,
        ),
    )
    .await?;
    assert_eq!(report["updates"], 2);
    assert!(report["training"]["loss_ratio"].as_f64().unwrap() < 1.);
    assert_eq!(report["learned_model_refinement"]["passed"], true);
    assert!(
        report["acceptance"]["parameter_block_maximum_changes"]
            .as_array()
            .unwrap()
            .iter()
            .all(|change| change.as_f64().unwrap() > 0.)
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_neural_fit_decimal128_updates() -> Result<()> {
    verify_neural_fit_decimal_updates(DType::DECIMAL128).await
}
// Manual-only expensive CPU reference; --include-ignored must not select it.
// #[clumsy_compute_macros::test]
#[allow(dead_code)]
async fn cpu_neural_fit_decimal512_updates() -> Result<()> {
    verify_neural_fit_decimal_updates(DType::DECIMAL512).await
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires an explicitly selected native device and matching images"]
async fn native_neural_fit_floats() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu), "select CLUMSY_DEVICE=cuda(N) or hip(N)");
    verify_neural_fit(&device, DType::F32).await?;
    verify_neural_fit(&device, DType::F64).await
}

async fn verify_gauss_newton(dtype: DType, model: hamiltonian_fit::Model) -> Result<()> {
    let optimizer = hamiltonian_fit::Optimizer::GaussNewton;
    let budget = optimizer.default_iterations(model);
    let report = hamiltonian_fit::run(
        &Device::Cpu,
        dtype,
        budget,
        hamiltonian_fit::FitOptions::new(model, optimizer, hamiltonian_fit::Observation::FullState),
    )
    .await?;
    assert_eq!(report["requested_updates"], budget);
    let updates = report["updates"].as_u64().unwrap();
    assert!(updates > 0 && updates <= budget as u64);
    assert_eq!(report["acceptance"]["passed"], true, "{report}");
    assert_eq!(report["optimization"]["accepted_updates"], updates);
    assert_eq!(report["optimization"]["extra_preparation_evaluations"], 0);
    let trace = report["trace"].as_array().unwrap();
    let evaluations = trace
        .iter()
        .filter_map(|row| row["residual_evaluations"].as_u64())
        .sum::<u64>();
    let products = trace
        .iter()
        .filter_map(|row| row["cg"]["products"].as_u64())
        .sum::<u64>();
    assert_eq!(report["optimization"]["residual_evaluations"], evaluations);
    assert_eq!(report["optimization"]["cg_products"], products);
    assert!(products > 0 && evaluations > updates);
    println!("HAMILTONIAN_GAUSS_NEWTON {report}");
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_gauss_newton_f64() -> Result<()> {
    verify_gauss_newton(DType::F64, hamiltonian_fit::Model::Duffing).await?;
    verify_gauss_newton(DType::F64, hamiltonian_fit::Model::Neural).await
}
#[clumsy_compute_macros::test]
async fn cpu_gauss_newton_f32() -> Result<()> {
    verify_gauss_newton(DType::F32, hamiltonian_fit::Model::Duffing).await?;
    verify_gauss_newton(DType::F32, hamiltonian_fit::Model::Neural).await
}
#[clumsy_compute_macros::test]
async fn cpu_gauss_newton_decimal_update() -> Result<()> {
    for dtype in [DType::DECIMAL128, DType::DECIMAL512] {
        let report = hamiltonian_fit::run(
            &Device::Cpu,
            dtype,
            1,
            hamiltonian_fit::FitOptions::new(
                hamiltonian_fit::Model::Duffing,
                hamiltonian_fit::Optimizer::GaussNewton,
                hamiltonian_fit::Observation::FullState,
            ),
        )
        .await?;
        assert_eq!(report["updates"], 1);
        assert_eq!(report["requested_updates"], 1);
        assert!(report["training"]["loss_ratio"].as_f64().unwrap() < 1.);
        assert!(report["optimization"]["cg_products"].as_u64().unwrap() > 0);
        assert_eq!(report["optimization"]["extra_preparation_evaluations"], 0);
        assert_ne!(report["initial_parameters"], report["parameters"]);
    }
    Ok(())
}

async fn verify_position_fit(dtype: DType) -> Result<()> {
    for model in [hamiltonian_fit::Model::Duffing, hamiltonian_fit::Model::Neural] {
        let optimizer = hamiltonian_fit::Optimizer::GaussNewton;
        let report = hamiltonian_fit::run(
            &Device::Cpu,
            dtype,
            optimizer.default_iterations(model),
            hamiltonian_fit::FitOptions::new(model, optimizer, hamiltonian_fit::Observation::Position),
        )
        .await?;
        assert_eq!(report["configuration"]["observations"], "position");
        assert_eq!(report["acceptance"]["observed_fit_passed"], true, "{report}");
        assert_eq!(report["acceptance"]["full_state_recovery_passed"], true, "{report}");
        assert_eq!(report["acceptance"]["passed"], true, "{report}");
        for split in ["training", "held_out"] {
            let initial = &report[split]["initial"];
            let final_metrics = &report[split]["final"];
            let observed = final_metrics["loss"].as_f64().unwrap();
            let q = final_metrics["position_rmse"].as_f64().unwrap();
            let p = final_metrics["momentum_rmse"].as_f64().unwrap();
            assert!((observed - q * q).abs() < if dtype == DType::F32 { 2e-7 } else { 1e-12 });
            assert!((final_metrics["full_state_mse"].as_f64().unwrap() - 0.5 * (q * q + p * p)).abs() < 1e-12);
            assert!(p < initial["momentum_rmse"].as_f64().unwrap());
            assert!(report[split]["loss_ratio"].as_f64().unwrap() <= 0.1);
            assert!(report[split]["full_state_loss_ratio"].as_f64().unwrap() <= 0.1);
        }
        println!("HAMILTONIAN_POSITION_FIT {report}");
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_position_fit_f32() -> Result<()> {
    verify_position_fit(DType::F32).await
}
#[clumsy_compute_macros::test]
async fn cpu_position_fit_f64() -> Result<()> {
    verify_position_fit(DType::F64).await
}
#[clumsy_compute_macros::test]
async fn cpu_position_fit_decimal_update() -> Result<()> {
    for dtype in [DType::DECIMAL128, DType::DECIMAL512] {
        let report = hamiltonian_fit::run(
            &Device::Cpu,
            dtype,
            1,
            hamiltonian_fit::FitOptions::new(
                hamiltonian_fit::Model::Duffing,
                hamiltonian_fit::Optimizer::GaussNewton,
                hamiltonian_fit::Observation::Position,
            ),
        )
        .await?;
        assert_eq!(report["updates"], 1);
        assert_eq!(report["configuration"]["observations"], "position");
        assert!(report["training"]["loss_ratio"].as_f64().unwrap() < 1.);
        assert!(report["training"]["full_state_loss_ratio"].as_f64().unwrap() < 1.);
    }
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires an explicitly selected native device and matching images"]
async fn native_position_updates_floats() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu), "select CLUMSY_DEVICE=cuda(N) or hip(N)");
    for dtype in [DType::F32, DType::F64] {
        for model in [hamiltonian_fit::Model::Duffing, hamiltonian_fit::Model::Neural] {
            let report = hamiltonian_fit::run(
                &device,
                dtype,
                2,
                hamiltonian_fit::FitOptions::new(
                    model,
                    hamiltonian_fit::Optimizer::Sgd,
                    hamiltonian_fit::Observation::Position,
                ),
            )
            .await?;
            assert_eq!(report["updates"], 2);
            assert_eq!(report["configuration"]["observations"], "position");
            assert_eq!(report["device"], device.to_string());
            assert!(report["training"]["loss_ratio"].as_f64().unwrap() < 1.);
            assert!(report["training"]["full_state_loss_ratio"].as_f64().unwrap() < 1.);
            println!("HAMILTONIAN_POSITION_UPDATES {report}");
        }
    }
    Ok(())
}

async fn verify_learned_momentum(dtype: DType) -> Result<()> {
    for model in [hamiltonian_fit::Model::Duffing, hamiltonian_fit::Model::Neural] {
        let options = hamiltonian_fit::FitOptions {
            learn_initial_momentum: true,
            ..hamiltonian_fit::FitOptions::new(
                model,
                hamiltonian_fit::Optimizer::GaussNewton,
                hamiltonian_fit::Observation::Position,
            )
        };
        let budget = if matches!(model, hamiltonian_fit::Model::Neural) {
            500
        } else {
            200
        };
        let report = hamiltonian_fit::run(&Device::Cpu, dtype, budget, options).await?;
        let potential_blocks = if matches!(model, hamiltonian_fit::Model::Duffing) {
            2
        } else {
            3
        };
        let potential_values = if matches!(model, hamiltonian_fit::Model::Duffing) {
            2
        } else {
            12
        };
        assert_eq!(report["configuration"]["learn_initial_momentum"], true);
        assert_eq!(
            report["configuration"]["optimization_parameter_count"],
            potential_values + 4
        );
        assert_eq!(
            report["configuration"]["parameter_roles"][potential_blocks],
            "training_initial_momentum"
        );
        assert_eq!(
            report["gradient_check"]["checks"].as_array().unwrap().len(),
            2 * (potential_blocks + 1)
        );
        assert_eq!(
            report["initial_momentum"]["initial"],
            serde_json::json!([0., 0., 0., 0.])
        );
        assert_eq!(report["initial_momentum"]["learned"].as_array().unwrap().len(), 4);
        assert!(report["initial_momentum"]["maximum_error"].as_f64().unwrap() <= 0.02);
        assert!(report["initial_momentum"]["rmse"].as_f64().unwrap() < 0.2122);
        assert_eq!(report["acceptance"]["observed_fit_passed"], true, "{report}");
        for split in ["training", "held_out"] {
            assert!(report[split]["loss_ratio"].as_f64().unwrap() <= 0.1);
            assert!(report[split]["full_state_loss_ratio"].as_f64().unwrap() <= 0.1);
        }
        assert_eq!(report["requested_updates"], budget);
        assert!(report["updates"].as_u64().unwrap() > 0 && report["updates"].as_u64().unwrap() <= budget as u64);
        assert_eq!(report["optimization"]["extra_preparation_evaluations"], 0);
        assert_eq!(report["acceptance"]["passed"], true, "{report}");
        for (actual, expected) in report["initial_momentum"]["learned"]
            .as_array()
            .unwrap()
            .iter()
            .zip([0.2, -0.1, 0.3, -0.2])
        {
            assert!((actual.as_f64().unwrap() - expected).abs() <= 0.02);
        }
        if matches!(model, hamiltonian_fit::Model::Neural) {
            assert_eq!(report["learned_model_refinement"]["passed"], true);
            assert_eq!(
                report["acceptance"]["parameter_block_maximum_changes"]
                    .as_array()
                    .unwrap()
                    .len(),
                3
            );
            assert!(
                report["acceptance"]["parameter_block_maximum_changes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|change| change.as_f64().unwrap() > 0.)
            );
        }
        println!("HAMILTONIAN_LEARNED_MOMENTUM {report}");
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_learned_momentum_f32() -> Result<()> {
    verify_learned_momentum(DType::F32).await
}
#[clumsy_compute_macros::test]
async fn cpu_learned_momentum_f64() -> Result<()> {
    verify_learned_momentum(DType::F64).await
}
#[clumsy_compute_macros::test]
async fn cpu_learned_momentum_full_state() -> Result<()> {
    let options = hamiltonian_fit::FitOptions {
        learn_initial_momentum: true,
        ..hamiltonian_fit::FitOptions::new(
            hamiltonian_fit::Model::Duffing,
            hamiltonian_fit::Optimizer::GaussNewton,
            hamiltonian_fit::Observation::FullState,
        )
    };
    let report = hamiltonian_fit::run(&Device::Cpu, DType::F64, 20, options).await?;
    assert_eq!(report["configuration"]["observations"], "full-state");
    assert_eq!(report["acceptance"]["passed"], true, "{report}");
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_learned_momentum_decimal_update() -> Result<()> {
    for dtype in [DType::DECIMAL128, DType::DECIMAL512] {
        let options = hamiltonian_fit::FitOptions {
            learn_initial_momentum: true,
            ..hamiltonian_fit::FitOptions::new(
                hamiltonian_fit::Model::Duffing,
                hamiltonian_fit::Optimizer::GaussNewton,
                hamiltonian_fit::Observation::Position,
            )
        };
        let report = hamiltonian_fit::run(&Device::Cpu, dtype, 1, options).await?;
        assert_eq!(report["updates"], 1);
        assert!(report["training"]["loss_ratio"].as_f64().unwrap() < 1.);
        assert!(
            report["initial_momentum"]["learned"]
                .as_array()
                .unwrap()
                .iter()
                .all(|value| value.as_f64().unwrap().is_finite())
        );
        assert_ne!(
            report["initial_momentum"]["initial"],
            report["initial_momentum"]["learned"]
        );
        assert_eq!(report["gradient_check"]["checks"].as_array().unwrap().len(), 6);
        println!("HAMILTONIAN_LEARNED_MOMENTUM_DECIMAL {report}");
    }
    Ok(())
}
#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires an explicitly selected native device and matching images"]
async fn native_learned_momentum_updates_floats() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu), "select CLUMSY_DEVICE=cuda(N) or hip(N)");
    for dtype in [DType::F32, DType::F64] {
        for model in [hamiltonian_fit::Model::Duffing, hamiltonian_fit::Model::Neural] {
            let options = hamiltonian_fit::FitOptions {
                learn_initial_momentum: true,
                ..hamiltonian_fit::FitOptions::new(
                    model,
                    hamiltonian_fit::Optimizer::Sgd,
                    hamiltonian_fit::Observation::Position,
                )
            };
            let report = hamiltonian_fit::run(&device, dtype, 2, options).await?;
            assert_eq!(report["device"], device.to_string());
            assert_eq!(report["updates"], 2);
            assert_eq!(report["configuration"]["learn_initial_momentum"], true);
            assert!(report["training"]["loss_ratio"].as_f64().unwrap() < 1.);
            assert_ne!(
                report["initial_momentum"]["initial"],
                report["initial_momentum"]["learned"]
            );
            println!("HAMILTONIAN_LEARNED_MOMENTUM_UPDATES {report}");
        }
    }
    Ok(())
}
