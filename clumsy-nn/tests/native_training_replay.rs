//! Keep the training cases in one CUDA test: unrelated teardown in the same
//! process can invalidate an active capture on the shared primary context.
#![cfg(feature = "cuda")]

#[path = "native_training_replay/replay.rs"]
mod replay;

use clumsy_nn::{
    builtin::Tanh,
    *,
};
use clumsy_tensor::{
    DeviceSelector,
    GradStore,
    autograd::{
        BackwardMode,
        backward,
    },
    without_tuning,
};

const ROWS: usize = 65;
const STEPS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Capture {
    Combined,
    BeforeBackward,
    BetweenLayers,
}

struct Mlp {
    hidden: Sequential,
    output: Linear,
}

fn batch(i: usize) -> ([f32; ROWS], [f32; ROWS]) {
    // Alternate broad and narrow windows so both host decisions take both branches.
    let width = if i.is_multiple_of(2) {
        1.0 - i as f32 / 1024.0
    } else {
        0.08 + i as f32 / 512.0
    };
    let x = std::array::from_fn(|j| (-2.0 + j as f32 / 16.0) * width);
    (x, x.map(f32::sin))
}

async fn training(device: &Device, rng: Rng) -> Result<(Linear, Linear, AdamW)> {
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, device.clone()).with_rng(rng);
    let (hidden, output) = with_linear_init(Init::XavierUniform { gain: 1.0 }, async {
        Ok::<_, Error>((
            linear(1, 16, vb.pp("hidden")).await?,
            linear(16, 1, vb.pp("output")).await?,
        ))
    })
    .await?;
    let optimizer = AdamW::new_with_options(
        store.parameters(),
        AdamWConfig {
            learning_rate: 0.01,
            weight_decay: 0.0,
            ..Default::default()
        },
        StepSchedules::default(),
        AdamWOptions {
            moments: MomentPolicy::Dense,
            ..Default::default()
        },
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    Ok((hidden, output, optimizer))
}

impl Mlp {
    async fn new(device: &Device, rng: Rng) -> Result<(Self, AdamW)> {
        let (hidden, output, optimizer) = training(device, rng).await?;
        Ok((
            Self {
                hidden: seq().add(hidden).add(Tanh::default()),
                output,
            },
            optimizer,
        ))
    }

    async fn forward(&self, input: &Tensor, target: &Tensor) -> Result<(Tensor, Tensor)> {
        let hidden = self.hidden.forward_single_t(input, true).await?;
        self.project(&hidden, target).await
    }

    async fn project(&self, hidden: &Tensor, target: &Tensor) -> Result<(Tensor, Tensor)> {
        let prediction = self.output.forward_single_t(hidden, true).await?;
        let loss = mse(&prediction, target).await?;
        Ok((prediction, loss))
    }

    async fn hidden_and_spread(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        let hidden = self.hidden.forward_single_t(input, true).await?;
        let spread = endpoint_spread(&hidden).await?;
        Ok((hidden, spread))
    }
}

async fn mse(prediction: &Tensor, target: &Tensor) -> Result<Tensor> {
    prediction.sub(target).await?.sqr().await?.mean(.., false).await
}

async fn endpoint_spread(hidden: &Tensor) -> Result<Tensor> {
    // Detach only the statistic for the host. Backward needs the original hidden activation.
    let values = hidden.detach();
    let last = values
        .dim(0)?
        .checked_sub(1)
        .ok_or_else(|| anyhow::anyhow!("empty batch"))?;
    let delta = values.narrow(0, 0, 1)?.sub(&values.narrow(0, last, 1)?).await?;
    delta.sqr().await?.mean(.., false).await
}

async fn capture<T>(device: &Device, work: impl AsyncFn() -> Result<T>) -> Result<(NativeGraph, T)> {
    drop(work().await?);
    device.synchronize().await?;
    let mut frame = NativeGraphCapture::record(device)?;
    drop(work().await?);
    // SAFETY: the stream is exclusive, both provisional results were discarded,
    // and the same operations will bind the recorded allocations in order.
    unsafe { frame.begin_capture()? };
    let output = work().await;
    let graph = frame.finish();
    Ok((graph?, output?))
}

async fn same(step: u64, name: &str, expected: &Tensor, actual: &Tensor) -> Result<Tensor> {
    let expected = expected.detach().to_device(&Device::Cpu).await?;
    let host = actual.detach().to_device(&Device::Cpu).await?;
    let expected = expected.as_slice::<f32>()?;
    assert_eq!(expected.len(), host.numel(), "step {step}: {name}");
    for (i, (&a, &b)) in expected.iter().zip(host.as_slice::<f32>()?.iter()).enumerate() {
        assert!(
            a.is_finite() && a.to_bits() == b.to_bits(),
            "step {step}: {name}[{i}] eager {a}, replay {b}"
        );
    }
    Ok(host)
}

async fn check_state(step: u64, eager: &AdamW, replay: &AdamW) -> Result<()> {
    assert_eq!(eager.step_count()?, step);
    assert_eq!(replay.step_count()?, step);
    for p in eager.parameters().iter() {
        let name = p.name();
        assert_eq!(eager.parameter_update_count(name)?, step);
        assert_eq!(replay.parameter_update_count(name)?, step);
        let q = replay.parameters().get(name)?;
        same(step, name, p.variable().tensor(), q.variable().tensor()).await?;
        let (m, v) = eager.moments(name)?;
        let (rm, rv) = replay.moments(name)?;
        same(step, "first moment", m, rm).await?;
        same(step, "second moment", v, rv).await?;
    }
    Ok(())
}

async fn check_gradients(
    step: u64,
    baseline: &GradStore,
    gradients: &GradStore,
    eager: &AdamW,
    replay: &AdamW,
) -> Result<()> {
    assert_eq!(baseline.len()?, gradients.len()?);
    let mut reached_hidden = false;
    for p in eager.parameters().iter() {
        let q = replay.parameters().get(p.name())?;
        let a = baseline.get(p.variable().tensor())?.expect("eager gradient");
        let b = gradients.get(q.variable().tensor())?.expect("replayed gradient");
        let gradient = same(step, p.name(), a, b).await?;
        if p.name() == "hidden.weight" {
            reached_hidden = gradient.as_slice::<f32>()?.iter().any(|&v| v != 0.0);
        }
    }
    assert!(reached_hidden, "step {step}: no gradient reached hidden.weight");
    Ok(())
}

async fn compare_training(device: &Device, case: Capture) -> Result<()> {
    let rng = Rng::new(42);
    let (model, mut replay) = Mlp::new(device, rng.clone()).await?;
    let (reference, mut eager) = Mlp::new(device, Rng::new(42)).await?;
    let positions = || (rng.position(), Rng::thread_default().position());
    let initial = positions();

    // The changing scalar is the backward seed or, between layers, the hidden gain.
    // Neither its preparation value nor the preparation batch occurs during training.
    let (x, y) = batch(111);
    let mut input = TensorMut::from_slice_on(&x, &[ROWS, 1], device).await?;
    let mut target = TensorMut::from_slice_on(&y, &[ROWS, 1], device).await?;
    let mut weight = TensorMut::from_slice_on(&[0.75f32], &[], device).await?;
    let unit = Tensor::from_slice_on(&[1f32], &[], device).await?;
    let (mut first, mut second, boundary, (prediction, loss), gradients) = match case {
        Capture::Combined => {
            let (graph, (outputs, gradients)) = capture(device, async || {
                let outputs = model.forward(&input, &target).await?;
                let gradients = backward(&outputs.1, Some(&weight), BackwardMode::Detached).await?;
                Ok((outputs, gradients))
            })
            .await?;
            weight.set_slice(&[1f32]).await?;
            (graph, None, None, outputs, gradients)
        }
        Capture::BeforeBackward => {
            let (mut a, outputs) = capture(device, || model.forward(&input, &target)).await?;
            // SAFETY: materialize A's final saved tensors for B's warmup and recording.
            unsafe { a.launch()? };
            let (b, gradients) =
                capture(device, || backward(&outputs.1, Some(&weight), BackwardMode::Detached)).await?;
            (a, Some(b), None, outputs, gradients)
        }
        Capture::BetweenLayers => {
            let (mut a, (hidden, spread)) = capture(device, || model.hidden_and_spread(&input)).await?;
            // SAFETY: populate the captured hidden activation before B reads it.
            unsafe { a.launch()? };
            let (b, (outputs, gradients)) = capture(device, async || {
                let gated = hidden.mul(&weight).await?;
                let outputs = model.project(&gated, &target).await?;
                let gradients = backward(&outputs.1, Some(&unit), BackwardMode::Detached).await?;
                Ok((outputs, gradients))
            })
            .await?;
            (a, Some(b), Some((hidden, spread)), outputs, gradients)
        }
    };
    check_state(0, &eager, &replay).await?;
    assert_eq!(positions(), initial);

    let mut half_weights = 0;
    for i in 0..STEPS {
        let step = i as u64 + 1;
        let (x, y) = batch(i);
        let x_ref = Tensor::from_slice_on(&x, &[ROWS, 1], device).await?;
        let y_ref = Tensor::from_slice_on(&y, &[ROWS, 1], device).await?;
        input.set_slice(&x).await?;
        target.set_slice(&y).await?;
        // SAFETY: fixed input and output storage stays alive and all writes are
        // ordered on this stream after the previous backward and optimizer step.
        unsafe { first.launch()? };
        let mut chosen = 1f32;
        let (expected, objective) = if let Some((hidden, spread)) = &boundary {
            let (h, s) = reference.hidden_and_spread(&x_ref).await?;
            same(step, "hidden", &h, hidden).await?;
            let score = same(step, "spread", &s, spread).await?.get::<f32>(&[])?;
            chosen = if score > 0.1 { 0.5 } else { 1.0 };
            let gain = Tensor::from_slice_on(&[chosen], &[], device).await?;
            reference.project(&h.mul(&gain).await?, &y_ref).await?
        } else {
            reference.forward(&x_ref, &y_ref).await?
        };
        let seed_ref = if case == Capture::BeforeBackward {
            let value = same(step, "loss", &objective, &loss).await?.get::<f32>(&[])?;
            chosen = if value > 0.02 { 0.5 } else { 1.0 };
            Tensor::from_slice_on(&[chosen], &[], device).await?
        } else {
            unit.clone()
        };
        if let Some(b) = &mut second {
            half_weights += usize::from(chosen == 0.5);
            weight.set_slice(&[chosen]).await?;
            // SAFETY: the seed or gain was written on the same stream. A's saved values are still live.
            unsafe { b.launch()? };
        }
        same(step, "prediction", &expected, &prediction).await?;
        if case != Capture::BeforeBackward {
            same(step, "loss", &objective, &loss).await?;
        }
        let baseline = backward(&objective, Some(&seed_ref), BackwardMode::Detached).await?;
        check_gradients(step, &baseline, &gradients, &eager, &replay).await?;
        // Replay overwrites the captured fresh-window destinations. Resetting the
        // host store would hide them; replay does not rerun the host bookkeeping.
        assert_eq!(eager.step(&baseline).await?, 4);
        assert_eq!(replay.step(&gradients).await?, 4);
        check_state(step, &eager, &replay).await?;
        assert_eq!(positions(), initial);
    }
    assert!(case == Capture::Combined || (1..STEPS).contains(&half_weights));
    Ok(())
}

async fn compare_branches(device: &Device) -> Result<()> {
    use replay::{
        Block,
        Replay,
    };
    let rng = Rng::new(42);
    let reference_rng = Rng::new(42);
    let (hidden, output, mut optimizer) = training(device, rng.clone()).await?;
    let trunk = Block::new(hidden, Some(Tanh::default()));
    let plain = Block::new(output.clone(), None);
    let nonlinear = Block::new(output, Some(Tanh::default()));
    let (reference, mut eager) = Mlp::new(device, reference_rng.clone()).await?;
    let positions = || {
        (
            rng.position(),
            reference_rng.position(),
            Rng::thread_default().position(),
        )
    };
    let initial = positions();
    assert_eq!(initial.0, initial.1);
    check_state(0, &eager, &optimizer).await?;

    let mut replay = Replay::new(device);
    let mut effects = 0;
    let mut plain_steps = 0;
    for i in 0..STEPS {
        let step = i as u64 + 1;
        let (x, y) = batch(i);
        let x = Tensor::from_slice_on(&x, &[ROWS, 1], device).await?;
        let y = Tensor::from_slice_on(&y, &[ROWS, 1], device).await?;
        let seed = Tensor::from_slice_on(&[1f32], &[], device).await?;

        let (hidden, score, update) = replay
            .run(async || {
                effects += 1;
                let hidden = trunk.forward(&x, true).await?;
                let score = hidden.score().await?;
                let head = if score > 0.1 { &plain } else { &nonlinear };
                let update = head.mse_backward(&hidden, &y, &seed).await?;
                Ok((hidden, score, update))
            })
            .await?;
        assert_eq!(effects, i + 1);

        // Eager makes its own decision, with its own weights and autograd graph.
        let (h, spread) = reference.hidden_and_spread(&x).await?;
        let expected = spread.to_device(&Device::Cpu).await?.get::<f32>(&[])?;
        assert!(
            expected.is_finite() && score.to_bits() == expected.to_bits(),
            "step {step}: spread"
        );
        same(step, "hidden", &h, &hidden.snapshot().await?).await?;
        let choose_plain = expected > 0.1;
        assert_eq!(score > 0.1, choose_plain);
        if i < 3 {
            assert_eq!(choose_plain, [true, false, true][i], "expected B → C → B");
        }
        plain_steps += usize::from(choose_plain);
        let projection = reference.output.forward_single_t(&h, true).await?;
        let prediction = if choose_plain {
            projection
        } else {
            projection.tanh().await?
        };
        let loss = mse(&prediction, &y).await?;
        let baseline = backward(&loss, Some(&seed), BackwardMode::Detached).await?;
        update
            .check(step, &(prediction, loss), &baseline, &eager, &optimizer)
            .await?;
        assert_eq!(eager.step(&baseline).await?, 4);
        assert_eq!(update.apply(&mut optimizer).await?, 4);
        check_state(step, &eager, &optimizer).await?;
        assert_eq!(positions(), initial);

        let actual = [&trunk, &plain, &nonlinear].map(|block| replay.counts(block));
        let launches = [i + 1, plain_steps, i + 1 - plain_steps];
        if matches!(device, Device::Cuda(_)) {
            assert_eq!(actual, launches.map(|n| (usize::from(n != 0), n)), "step {step}");
            if i < 3 || i + 1 == STEPS {
                eprintln!("CUDA segmented step {step}: A/B/C (preparations, launches) {actual:?}, effects {effects}");
            }
        } else {
            assert_eq!(actual, [(0, 0); 3]);
        }
    }
    assert_eq!(plain_steps, STEPS / 2);
    if matches!(device, Device::Cuda(_)) {
        check_reuse_guards(device, &mut replay, &trunk, &plain, &reference, &eager, &optimizer).await?;
    }
    Ok(())
}

async fn check_reuse_guards(
    device: &Device,
    replay: &mut replay::Replay,
    trunk: &replay::Block,
    head: &replay::Block,
    reference: &Mlp,
    eager: &AdamW,
    optimizer: &AdamW,
) -> Result<()> {
    let (x, y) = batch(0);
    let x = Tensor::from_slice_on(&x, &[ROWS, 1], device).await?;
    let y = Tensor::from_slice_on(&y, &[ROWS, 1], device).await?;
    let seed = Tensor::from_slice_on(&[1f32], &[], device).await?;
    let (held, update) = replay
        .run(async || {
            let h = trunk.forward(&x, true).await?;
            let update = head.mse_backward(&h, &y, &seed).await?;
            Ok((h, update))
        })
        .await?;
    let saved = held.snapshot().await?;
    let counts = [replay.counts(trunk), replay.counts(head)];
    // Keeping the prefix must protect both its output and its saved input.
    // A different evaluation cannot feed this old history to backward.
    let mut attempts = 0;
    let error = replay
        .run(async || {
            attempts += 1;
            head.mse_backward(&held, &y, &seed).await
        })
        .await
        .err()
        .expect("expired prefix must not reach backward");
    assert_eq!(error.to_string(), "expired training activation");
    assert_eq!(attempts, 1);
    replay
        .run(async || {
            let fresh = trunk.forward(&y, true).await?;
            assert_ne!(saved.as_slice::<f32>()?, fresh.snapshot().await?.as_slice::<f32>()?);
            head.mse_backward(&fresh, &x, &seed).await?;
            Ok(())
        })
        .await?;
    same(0, "leased hidden", &saved, &held.snapshot().await?).await?;
    assert_eq!([replay.counts(trunk), replay.counts(head)], counts);
    drop(held);

    // The prefix is free again, but the detached gradient destinations are not.
    replay
        .run(async || {
            let fresh = trunk.forward(&y, true).await?;
            head.mse_backward(&fresh, &x, &seed).await?;
            Ok(())
        })
        .await?;
    assert_eq!(replay.counts(trunk), (1, counts[0].1 + 1));
    assert_eq!(replay.counts(head), counts[1]);
    let expected = reference.forward(&x, &y).await?;
    let baseline = backward(&expected.1, Some(&seed), BackwardMode::Detached).await?;
    update.check(0, &expected, &baseline, eager, optimizer).await?;
    drop(update);

    // An identical layout is not the same saved lineage. Nor may changing
    // training mode, recording policy or layout launch the original prefix.
    let (other, _, _) = training(device, Rng::new(99)).await?;
    let other = replay::Block::new(other, Some(Tanh::default()));
    replay
        .run(async || {
            trunk.forward(&x, false).await?;
            clumsy_tensor::no_grad(trunk.forward(&x, true)).await?;
            trunk.forward(&x.narrow(0, 0, ROWS - 1)?, true).await?;
            let rebound = other.forward(&x, true).await?;
            head.mse_backward(&rebound, &y, &seed).await?;
            Ok(())
        })
        .await?;
    assert_eq!(replay.counts(&other), (1, 1));
    assert_eq!(replay.counts(trunk), (1, counts[0].1 + 1));
    assert_eq!(replay.counts(head), counts[1]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_training_blocks_stay_eager() -> Result<()> {
    compare_branches(&Device::Cpu).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device and matching kernel images"]
async fn cuda_combined_and_split_training_replay_match_eager_steps() -> Result<()> {
    let device = DeviceSelector::Cuda(0).open_with_env_images()?;
    without_tuning(async || {
        for case in [Capture::Combined, Capture::BeforeBackward, Capture::BetweenLayers] {
            eprintln!("CUDA training replay: {case:?}");
            compare_training(&device, case).await?;
        }
        compare_branches(&device).await
    })
    .await
}
