//! Actual Diffusers schedules/updates, plus request state and DiT composition.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    SourceArchive,
    Tensor,
};
use clumsy_tensor::operation::creation;
use clumsy_transformer::{
    denoising::FlowMatchEuler,
    qwen::image2_1::{
        dit::Transformer,
        scheduler::{
            Config,
            DenoisingSession,
            model_timestep,
        },
    },
};
use serde::Deserialize;
use std::path::PathBuf;
mod fixtures;
mod support;

#[derive(Deserialize)]
struct Schedule {
    name: String,
    height: usize,
    width: usize,
    steps: usize,
    mu: f64,
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
    model_timesteps: Vec<f32>,
}
#[derive(Deserialize)]
struct Update {
    name: String,
    schedule: String,
    dtype: String,
}
#[derive(Deserialize)]
struct Reference {
    recipe: u32,
    tensor_file: String,
    schedules: Vec<Schedule>,
    updates: Vec<Update>,
}
fn fixture() -> PathBuf {
    fixtures::fixture("qwen_image21_scheduler")
}
fn reference(backend: &str) -> Result<Reference> {
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(fixture().join(format!("reference-{backend}.json")))?)?;
    ensure!(
        reference.recipe == 1 && reference.schedules.len() == 7 && reference.updates.len() == 14,
        "expected the complete scheduler fixture"
    );
    Ok(reference)
}
fn config_json() -> serde_json::Value {
    serde_json::json!({"_class_name":"FlowMatchEulerDiscreteScheduler", "num_train_timesteps":1000,
        "base_image_seq_len":256, "max_image_seq_len":8192, "base_shift":0.5, "max_shift":0.9,
        "shift":1.0, "shift_terminal":0.02, "use_dynamic_shifting":true, "time_shift_type":"exponential"})
}

#[test]
fn fixed_checkpoint_keeps_its_sample_grid() -> Result<()> {
    let mut config = config_json();
    config["use_dynamic_shifting"] = false.into();
    config["shift_terminal"] = serde_json::Value::Null;
    // The fixed branch must not apply the base scheduler's resolution shift.
    let samples = [1., 0.98, 0.95, 0.92, 0.89, 0.84, 0.7, 0.41];
    config["sample_sigmas"] = serde_json::json!(samples);
    let config = Config::from_json(config)?;
    let schedule = config.schedule(32, 32, 8)?;
    assert_eq!(&schedule.sigmas()[..8], &samples);
    assert_eq!(schedule.sigmas()[8], 0.);
    assert_eq!(schedule.timesteps()[7], samples[7] * 1000.);
    assert!(config.schedule(32, 32, 40).is_err());
    assert!(config.schedule(32, 31, 8).is_err());
    assert!(config.schedule(2048, 2, 8).is_ok());
    Ok(())
}

#[test]
fn configuration_and_schedule_limits() -> Result<()> {
    let config = Config::from_json(config_json())?;
    assert_eq!(Config::from_json(serde_json::to_value(&config)?)?, config);
    let mut dynamic = config.clone();
    dynamic.shift = 0.;
    assert_eq!(
        dynamic.schedule(16, 16, 40)?.sigmas(),
        config.schedule(16, 16, 40)?.sigmas()
    );
    for (key, value) in [
        ("_class_name", serde_json::json!("EulerDiscreteScheduler")),
        ("num_train_timesteps", serde_json::json!(999)),
        ("use_dynamic_shifting", serde_json::json!(false)),
        ("time_shift_type", serde_json::json!("linear")),
        ("shift_terminal", serde_json::json!(0)),
        ("shift_terminal", serde_json::json!(1)),
        ("base_image_seq_len", serde_json::json!(0)),
        ("max_image_seq_len", serde_json::json!(256)),
        ("invert_sigmas", serde_json::json!(true)),
        ("stochastic_sampling", serde_json::json!(true)),
        ("use_karras_sigmas", serde_json::json!(true)),
        ("use_exponential_sigmas", serde_json::json!(true)),
        ("use_beta_sigmas", serde_json::json!(true)),
    ] {
        let mut invalid = config_json();
        invalid[key] = value;
        let config = Config::from_json(invalid)?;
        assert!(config.schedule(16, 16, 40).is_err(), "{key}");
    }
    for steps in [0, 1, 1001, usize::MAX] {
        assert!(config.schedule(16, 16, steps).is_err());
    }
    for (height, width) in [(0, 16), (16, 1), (2050, 2), (usize::MAX, 2)] {
        assert!(config.schedule(height, width, 40).is_err());
    }
    for shift in [f64::NAN, f64::INFINITY, -f64::INFINITY, 1000., -1000.] {
        assert!(FlowMatchEuler::new(40, shift, 0.02, 1000).is_err());
    }
    for terminal in [f64::NAN, -0.1, 0., 1., 1.1] {
        assert!(FlowMatchEuler::new(40, 0.5, terminal, 1000).is_err());
    }
    let mut invalid = config.clone();
    invalid.base_shift = f64::NAN;
    assert!(invalid.shift_for_grid(16, 16).is_err());
    assert!(
        config.shift_for_grid(128, 128)? > config.max_shift,
        "anchor is not a cap"
    );
    assert_eq!(config.schedule(16, 16, 1000)?.num_steps(), 1000);
    // A degenerate F32 schedule is rejected instead of clamping the resolution.
    assert!(config.schedule(2048, 2048, 40).is_err());
    for time in [f32::NAN, f32::INFINITY, -0.1, 1000.1] {
        assert!(model_timestep(time).is_err());
    }
    assert_eq!(model_timestep(0.)?, 0.);
    assert_eq!(model_timestep(1000.)?, 1.);
    Ok(())
}

fn check_schedules(reference: &Reference, config: &Config) -> Result<()> {
    for expected in &reference.schedules {
        let actual = config.schedule(expected.height, expected.width, expected.steps)?;
        assert_eq!(
            config.shift_for_grid(expected.height, expected.width)?,
            expected.mu,
            "{} mu",
            expected.name
        );
        assert_eq!(actual.sigmas(), expected.sigmas, "{} sigmas", expected.name);
        assert_eq!(actual.timesteps(), expected.timesteps, "{} raw times", expected.name);
        let model_times = actual
            .timesteps()
            .iter()
            .map(|&t| model_timestep(t))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(model_times, expected.model_timesteps, "{} model times", expected.name);
        assert_eq!(actual.sigmas().last(), Some(&0.));
        assert_eq!(actual.sigmas().len(), expected.steps + 1);
        assert_eq!(actual.num_steps(), expected.steps);
    }
    println!(
        "SCHEDULE_EXACT cases={} including unclamped N16384 and all BF16 model times",
        reference.schedules.len()
    );
    Ok(())
}
#[test]
#[ignore = "generated pinned Diffusers fixture: see clumsy-transformer/MANUAL_TESTS.md"]
fn host_schedules_match_reference() -> Result<()> {
    check_schedules(&reference("cpu")?, &Config::load(fixture().join("scheduler"))?)
}

async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
fn item(tensor: &Tensor, index: usize) -> Result<Tensor> {
    tensor.narrow(0, index, 1)?.reshape(&tensor.shape()[1..])
}
#[derive(Default)]
struct Difference {
    comparisons: Vec<support::numerics::Comparison>,
}
impl Difference {
    async fn measure(actual: &Tensor, expected: &Tensor) -> Result<Self> {
        Ok(Self {
            comparisons: vec![support::numerics::compare(actual, expected).await?],
        })
    }
    fn add(&mut self, other: &Self) {
        self.comparisons.extend(other.comparisons.iter().cloned());
    }
    fn passed(&self) -> bool {
        self.comparisons.iter().all(|comparison| comparison.passed())
    }
    fn report(&self, name: &str) {
        if let [comparison] = self.comparisons.as_slice() {
            println!("SCHEDULER {name}: {comparison}");
            return;
        }
        println!(
            "SCHEDULER {name}: comparisons={} failed={}",
            self.comparisons.len(),
            self.comparisons
                .iter()
                .filter(|comparison| !comparison.passed())
                .count()
        );
        if let Some((index, comparison)) = self.comparisons.iter().enumerate().find(|(_, value)| !value.passed()) {
            println!("SCHEDULER {name}.first_failure[{index}]: {comparison}");
        }
        if let Some((index, comparison)) = self
            .comparisons
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.relative_l2.total_cmp(&b.relative_l2))
        {
            println!("SCHEDULER {name}.max_relative_l2[{index}]: {comparison}");
        }
    }
    fn require(&self, name: &str) -> Result<()> {
        for (index, comparison) in self.comparisons.iter().enumerate() {
            ensure!(comparison.passed(), "{name}[{index}]: {comparison}");
        }
        Ok(())
    }
}

async fn check_updates(device: Device, backend: &str) -> Result<()> {
    let reference = reference(backend)?;
    let config = Config::load(fixture().join("scheduler"))?;
    check_schedules(&reference, &config)?;
    let mut answers = SourceArchive::open(fixture().join(&reference.tensor_file)).await?;
    for case in &reference.updates {
        let schedule = reference
            .schedules
            .iter()
            .find(|s| s.name == case.schedule)
            .context("update schedule")?;
        let velocities = answers
            .load_tensor(&format!("{}.velocities", case.name), &device)
            .await?;
        let samples = answers.load_tensor(&format!("{}.samples", case.name), &device).await?;
        assert_eq!(
            samples.dtype(),
            if case.dtype == "bf16" { DType::BF16 } else { DType::F32 }
        );
        assert_eq!(velocities.layout().dim(0), schedule.steps);
        assert_eq!(samples.layout().dim(0), schedule.steps + 1);
        let initial = item(&samples, 0)?;
        let initial = if case.schedule == "n8192_k40" {
            initial.transpose(0, 1)?.contiguous().await?.transpose(0, 1)?
        } else {
            initial
        };
        let before = values(&initial).await?;
        let mut state = config
            .schedule(schedule.height, schedule.width, schedule.steps)?
            .start(initial.clone())?;
        let mut total = Difference::default();
        for index in 0..schedule.steps {
            assert_eq!(state.next_timestep(), Some(schedule.timesteps[index]));
            let velocity = item(&velocities, index)?;
            let velocity = if index == 9 {
                velocity.transpose(0, 1)?.contiguous().await?.transpose(0, 1)?
            } else {
                velocity
            };
            state.advance(&velocity).await?;
            assert_eq!(state.step_index(), index + 1);
            let difference = Difference::measure(state.sample(), &item(&samples, index + 1)?).await?;
            difference.require(&format!("{}.step{index}", case.name))?;
            total.add(&difference);
        }
        total.report(&format!("{backend}.{}", case.name));
        assert!(state.is_complete() && state.next_timestep().is_none());
        assert!(!state.sample().shares_storage(&initial));
        assert_eq!(values(&initial).await?, before, "initial input remains unchanged");
        let completed = state.sample().clone();
        assert!(state.advance(&item(&velocities, 0)?).await.is_err());
        assert!(state.sample().shares_storage(&completed));
        assert_eq!(state.step_index(), schedule.steps);
        assert_eq!(values(&state.into_sample()).await?, values(&completed).await?);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture"]
async fn cpu_euler_updates_strict() -> Result<()> {
    check_updates(Device::Cpu, "cpu").await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_euler_updates_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_updates(device, "cuda").await
}

async fn state_contract(device: Device) -> Result<()> {
    let schedule = FlowMatchEuler::new(2, 0.5, 0.02, 1000)?;
    let initial = Tensor::from_slice_on(&[1f32, -2., 3., 4., -5., 6.], &[2, 3], &device).await?;
    let mut first = schedule.clone().start(initial.clone())?;
    let second = schedule.start(initial.clone())?;
    let before = values(&initial).await?;
    for invalid in [
        creation::full(0f32, &[1, 3], &device).await?,
        initial.to_dtype(DType::BF16).await?,
        initial.with_grad()?,
    ] {
        assert!(first.advance(&invalid).await.is_err());
        assert_eq!(first.step_index(), 0);
        assert!(first.sample().shares_storage(&initial));
    }
    if !matches!(device, Device::Cpu) {
        assert!(first.advance(&initial.to_device(&Device::Cpu).await?).await.is_err());
        assert_eq!(first.step_index(), 0);
    }
    for invalid in [
        creation::full(0f32, &[], &device).await?,
        creation::full(0f32, &[0, 3], &device).await?,
        initial.to_dtype(DType::F64).await?,
        initial.with_grad()?,
    ] {
        assert!(first.schedule().clone().start(invalid).is_err());
    }
    first.advance(&initial).await?;
    assert_eq!(first.step_index(), 1);
    assert_eq!(second.step_index(), 0);
    assert_eq!(values(second.sample()).await?, before);
    assert_eq!(values(&initial).await?, before);
    assert!(!first.sample().shares_storage(&initial));
    assert_ne!(
        values(first.sample()).await?,
        before,
        "a successful step changes the sample"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_euler_state_contract() -> Result<()> {
    state_contract(Device::Cpu).await
}
#[test]
fn cancelled_euler_update_preserves_state_and_can_retry() -> Result<()> {
    let initial = clumsy_runtime::block_on(async {
        Tensor::from_slice_on(&[1f32, -2., 3., 4.], &[2, 2], &Device::Cpu)
            .await?
            .to_dtype(DType::BF16)
            .await
    })?;
    let schedule = FlowMatchEuler::new(40, 0.5, 0.02, 1000)?;
    for polls in [1, 2] {
        let mut cancelled = schedule.clone().start(initial.clone())?;
        let mut fresh = schedule.clone().start(initial.clone())?;
        {
            // CPU cooperation outside the local executor yields before multiply,
            // then before addition after the full-size product/casts exist.
            let mut pending = std::pin::pin!(cancelled.advance(&initial));
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            for _ in 0..polls {
                assert!(std::future::Future::poll(pending.as_mut(), &mut context).is_pending());
            }
        }
        assert_eq!(cancelled.step_index(), 0);
        assert!(cancelled.sample().shares_storage(&initial));
        clumsy_runtime::block_on(async {
            cancelled.advance(&initial).await?;
            fresh.advance(&initial).await?;
            assert_eq!(values(cancelled.sample()).await?, values(fresh.sample()).await?);
            Ok::<_, anyhow::Error>(())
        })?;
        assert_eq!(cancelled.step_index(), 1);
    }
    Ok(())
}
#[test]
#[ignore = "generated pinned Diffusers fixture"]
fn cancelled_denoising_preserves_state_and_releases_leases() -> Result<()> {
    let (model, initial, text) = clumsy_runtime::block_on(async {
        let model = Transformer::load(fixtures::fixture("qwen_image21_dit").join("transformer"), Device::Cpu).await?;
        let mut answers = SourceArchive::open(fixture().join(reference("cpu")?.tensor_file)).await?;
        let samples = answers.load_tensor("denoising.samples", &Device::Cpu).await?;
        let text = answers.load_tensor("denoising.conditioning", &Device::Cpu).await?;
        Ok::<_, anyhow::Error>((model, item(&samples, 0)?, text))
    })?;
    let config = Config::from_json(config_json())?;
    let mut cancelled = DenoisingSession::new(&model, &text, initial.clone(), &config, 40)?;
    let mut fresh = DenoisingSession::new(&model, &text, initial.clone(), &config, 40)?;
    {
        let mut pending = std::pin::pin!(cancelled.advance());
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(pending.as_mut(), &mut context).is_pending());
        assert!(
            model.placement().stats()?.active_leases > 0,
            "cancel while the DiT holds its execution scope"
        );
    }
    assert_eq!(model.placement().stats()?.active_leases, 0);
    assert_eq!(cancelled.state().step_index(), 0);
    assert!(cancelled.state().sample().shares_storage(&initial));
    clumsy_runtime::block_on(async {
        cancelled.advance().await?;
        fresh.advance().await?;
        assert_eq!(
            values(cancelled.state().sample()).await?,
            values(fresh.state().sample()).await?
        );
        Ok::<_, anyhow::Error>(())
    })?;
    assert_eq!(cancelled.state().step_index(), 1);
    assert_eq!(model.placement().stats()?.active_leases, 0);
    Ok(())
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA"]
async fn cuda_euler_state_contract() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    state_contract(device).await
}

async fn check_denoising(device: Device, backend: &str, strict: bool) -> Result<()> {
    let reference = reference(backend)?;
    let config = Config::load(fixture().join("scheduler"))?;
    let mut answers = SourceArchive::open(fixture().join(reference.tensor_file)).await?;
    let samples = answers.load_tensor("denoising.samples", &device).await?;
    let velocities = answers.load_tensor("denoising.velocities", &device).await?;
    let text = answers.load_tensor("denoising.conditioning", &device).await?;
    let initial = item(&samples, 0)?;
    let before = values(&initial).await?;
    let model = Transformer::load(
        fixtures::fixture("qwen_image21_dit").join("transformer"),
        device.clone(),
    )
    .await?;
    let acquired = model.placement().stats()?.outer_acquisitions;
    assert!(DenoisingSession::new(&model, &text, initial.clone(), &config, 1).is_err());
    assert!(DenoisingSession::new(&model, &text, initial.to_dtype(DType::F32).await?, &config, 40).is_err());
    assert!(DenoisingSession::new(&model, &text.narrow(1, 0, 32)?, initial.clone(), &config, 40).is_err());
    assert_eq!(
        model.placement().stats()?.outer_acquisitions,
        acquired,
        "validate before model execution"
    );
    let mut session = DenoisingSession::new(&model, &text, initial.clone(), &config, 40)?;
    let independent = DenoisingSession::new(&model, &text, initial.clone(), &config, 40)?;
    let mut total = Difference::default();
    let mut first_failure = None;
    for index in 0..40 {
        let previous = session.state().sample().clone();
        session.advance().await?;
        assert_eq!(session.state().step_index(), index + 1);
        let difference = Difference::measure(session.state().sample(), &item(&samples, index + 1)?).await?;
        if !difference.passed() {
            if first_failure.is_none() && !strict {
                Difference::measure(&previous, &item(&samples, index)?)
                    .await?
                    .report(&format!("{backend}.first_gap.previous_latent"));
                let time = model_timestep(session.state().schedule().timesteps()[index])?;
                let velocity = model.velocity(&item(&samples, index)?, &text, &[], time).await?;
                Difference::measure(&velocity, &item(&velocities, index)?)
                    .await?
                    .report(&format!("{backend}.first_gap.same_input_velocity"));
            }
            first_failure.get_or_insert(index);
        }
        if strict {
            difference.require(&format!("{backend}.denoising.step{index}"))?;
        }
        total.add(&difference);
        if index == 39 {
            difference.report(&format!("{backend}.denoising.final"));
        }
    }
    total.report(&format!("{backend}.denoising.all_steps"));
    println!("DENOISING_FIRST_FAILURE {backend}: {first_failure:?} (zero-based step)");
    assert_eq!(independent.state().step_index(), 0);
    assert_eq!(values(independent.state().sample()).await?, before);
    let completed = session.state().sample().clone();
    assert!(session.advance().await.is_err());
    assert!(session.state().sample().shares_storage(&completed));
    assert!(session.state().is_complete());
    assert_eq!(values(&initial).await?, before);
    let final_latents = session.into_latents();
    assert!(!final_latents.shares_storage(&initial));
    drop(independent);
    assert_eq!(model.placement().stats()?.active_leases, 0);
    drop(model);
    assert_eq!(values(&final_latents).await?, values(&completed).await?);
    // Replay the reference velocities separately on the actual CHW latent grid;
    // any model discrepancy must not be attributed to the Euler operator.
    let mut replay = config.schedule(2, 4, 40)?.start(initial)?;
    for index in 0..40 {
        replay.advance(&item(&velocities, index)?).await?;
        Difference::measure(replay.sample(), &item(&samples, index + 1)?)
            .await?
            .require(&format!("{backend}.recorded_velocity.step{index}"))?;
    }
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture; model numerical diagnostics"]
async fn cpu_denoising_diagnostics() -> Result<()> {
    check_denoising(Device::Cpu, "cpu", false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_denoising_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_denoising(device, "cuda", true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture; model numerical diagnostics"]
async fn cuda_denoising_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    check_denoising(device, "cuda", false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_euler_updates_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_updates(device, "cuda").await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_euler_state_contract() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    state_contract(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_denoising_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_denoising(device, "cuda", false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and the generated independent CUDA reference fixture"]
async fn hip_denoising_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    check_denoising(device, "cuda", true).await
}
