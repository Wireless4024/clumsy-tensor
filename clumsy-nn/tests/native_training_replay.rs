//! Keep all three capture boundaries in one test: unrelated CUDA teardown in the same
//! process can invalidate an active capture on the shared primary context.
#![cfg(feature = "cuda")]

use clumsy_nn::{
    builtin::Tanh,
    *,
};
use clumsy_tensor::{
    DeviceSelector,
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

async fn training(device: &Device, rng: Rng) -> Result<(Mlp, AdamW)> {
    let store = VarStore::for_training()?;
    let vb = VarBuilder::from_store(store.clone(), DType::F32, device.clone()).with_rng(rng);
    let model = with_linear_init(Init::XavierUniform { gain: 1.0 }, async {
        Ok::<_, Error>(Mlp {
            hidden: seq().add(linear(1, 16, vb.pp("hidden")).await?).add(Tanh::default()),
            output: linear(16, 1, vb.pp("output")).await?,
        })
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
    Ok((model, optimizer))
}

impl Mlp {
    async fn forward(&self, input: &Tensor, target: &Tensor) -> Result<(Tensor, Tensor)> {
        let hidden = self.hidden.forward_single_t(input, true).await?;
        self.project(&hidden, target).await
    }

    async fn project(&self, hidden: &Tensor, target: &Tensor) -> Result<(Tensor, Tensor)> {
        let prediction = self.output.forward_single_t(hidden, true).await?;
        let loss = prediction.sub(target).await?.sqr().await?.mean(.., false).await?;
        Ok((prediction, loss))
    }

    async fn hidden_and_spread(&self, input: &Tensor) -> Result<(Tensor, Tensor)> {
        let hidden = self.hidden.forward_single_t(input, true).await?;
        // Detach only the statistic for the host. Backward needs the original hidden activation.
        let values = hidden.detach();
        let delta = values.narrow(0, 0, 1)?.sub(&values.narrow(0, ROWS - 1, 1)?).await?;
        let spread = delta.sqr().await?.mean(.., false).await?;
        Ok((hidden, spread))
    }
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
    let expected = expected.to_device(&Device::Cpu).await?;
    let host = actual.to_device(&Device::Cpu).await?;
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

async fn compare_training(device: &Device, case: Capture) -> Result<()> {
    let rng = Rng::new(42);
    let (model, mut replay) = training(device, rng.clone()).await?;
    let (reference, mut eager) = training(device, Rng::new(42)).await?;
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

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device and matching kernel images"]
async fn cuda_combined_and_split_training_replay_match_eager_steps() -> Result<()> {
    let device = DeviceSelector::Cuda(0).open_with_env_images()?;
    without_tuning(async || {
        for case in [Capture::Combined, Capture::BeforeBackward, Capture::BetweenLayers] {
            eprintln!("CUDA training replay: {case:?}");
            compare_training(&device, case).await?;
        }
        Ok(())
    })
    .await
}
