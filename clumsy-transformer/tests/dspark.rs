use anyhow::Result;
use clumsy_nn::{
    DType,
    Device,
    Tensor,
    VarBuilder,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_transformer::dspark::MarkovHead;
use std::collections::BTreeMap;

mod fixtures;

#[clumsy_tensor::test]
async fn markov_scores_and_target_feedback() -> Result<()> {
    let device = Device::from_env()?;
    let e = 1.0f32 / 256.;
    let w1 = Tensor::from_slice_on(&[0., 0., 0., 0., 0., 0., 0., 2., 2., 0., 1., e], &[6, 2], &device)
        .await?
        .to_dtype(DType::BF16)
        .await?
        .with_grad()?;
    let w2 = Tensor::from_slice_on(&[1f32, 0., 0., 1., 1., 1.], &[3, 2], &device)
        .await?
        .to_dtype(DType::BF16)
        .await?
        .with_grad()?;
    let offsets = Tensor::from_slice_on(&[1i64, 2, 2], &[3], &device).await?;
    let mut weights = BTreeMap::from([
        ("markov_head.markov_w1.weight".into(), w1.clone()),
        ("markov_head.markov_w2.weight".into(), w2.clone()),
        ("d2t".into(), offsets),
    ]);
    let head = MarkovHead::load(&VarBuilder::new(weights.clone(), DType::BF16, device.clone())).await?;
    let base = Tensor::from_slice_on(&[0f32, 1., 0., 0., 0., 0.25, 0., 0., 0.], &[3, 3], &device)
        .await?
        .to_dtype(DType::BF16)
        .await?
        .with_grad()?;
    let previous = Tensor::from_slice_on(&[5u32, 3, 4], &[3], &device).await?;
    let scores = head.scores(&previous, &base).await?;
    // w1[5] dot w2[2] rounds 1 + e to 1 in BF16. Adding base[0,1]
    // to its projected bias in F32 preserves the same increment instead.
    assert_eq!(
        scores.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        &[1., 1. + e, 1., 0., 2., 2.25, 2., 0., 2.]
    );
    let proposals = head.propose(5, &base).await?;
    assert!(proposals.device().same_device(&base.device()) && !proposals.requires_grad());
    assert_eq!(proposals.to_device(&Device::Cpu).await?.as_slice::<u32>()?, &[3, 4, 1]);
    let grads = backward(&scores.sum(.., false).await?, None, BackwardMode::Detached).await?;
    for (leaf, expected) in [
        (&base, vec![1.; 9]),
        (&w1, vec![0., 0., 0., 0., 0., 0., 2., 2., 2., 2., 2., 2.]),
        (&w2, vec![3., 2. + e, 3., 2. + e, 3., 2. + e]),
    ] {
        assert_eq!(
            grads
                .get(leaf)?
                .unwrap()
                .to_device(&Device::Cpu)
                .await?
                .as_slice::<f32>()?,
            expected.as_slice()
        );
    }
    assert!(head.propose(6, &base).await.is_err());
    weights.insert(
        "d2t".into(),
        Tensor::from_slice_on(&[0i64, 0, i64::MAX], &[3], &device).await?,
    );
    assert!(
        MarkovHead::load(&VarBuilder::new(weights, DType::BF16, device))
            .await
            .is_err()
    );
    Ok(())
}

async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    let host = tensor
        .detach()
        .to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?;
    Ok(host.as_slice::<f32>()?.to_vec())
}

#[clumsy_tensor::test]
async fn full_vocabulary_markov_map_is_optional() -> Result<()> {
    let device = Device::Cpu;
    let matrix = Tensor::from_slice_on(&[0f32; 3], &[3, 1], &device)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    let logits = Tensor::from_slice_on(&[0f32, 1., 0.], &[1, 3], &device)
        .await?
        .to_dtype(DType::BF16)
        .await?;
    let mut weights = BTreeMap::from([
        ("markov_head.markov_w1.weight".into(), matrix.clone()),
        ("markov_head.markov_w2.weight".into(), matrix),
    ]);
    for (offsets, expected) in [(None, 1), (Some([0i64, -1, 0]), 0)] {
        if let Some(offsets) = offsets {
            weights.insert("d2t".into(), Tensor::from_slice_on(&offsets, &[3], &device).await?);
        }
        let head = MarkovHead::load(&VarBuilder::new(weights.clone(), DType::BF16, device.clone())).await?;
        assert_eq!(head.propose(0, &logits).await?.as_slice::<u32>()?, &[expected]);
    }
    Ok(())
}
/// Cosine of the angle between two gradients, and their distance relative to `expected`.
fn agreement(actual: &[f32], expected: &[f32]) -> (f64, f64) {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>();
    let norm = dot(expected, expected).sqrt();
    let distance = actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>()
        .sqrt();
    (
        dot(actual, expected) / (dot(actual, actual).sqrt() * norm),
        distance / norm,
    )
}
/// The training loss of the seeded draft model and the gradient of every one of
/// its weights follow PyTorch's F32 answers for the same blocks: inside, across
/// and past the sliding window, with rows the loss skips. BF16 arithmetic moves
/// both by rounding alone, which PyTorch's own BF16 answers show beside ours.
/// Many different forwards share one loss, so every gradient has to match its
/// reference in direction and size as well.
#[clumsy_tensor::test]
#[ignore = "DSpark training reference: python clumsy-transformer/tests/fixture.py qwen3-5-dspark"]
async fn training_loss_and_gradients_match_pytorch() -> Result<()> {
    use clumsy_transformer::dspark::training::{
        Sequence,
        Trainer,
    };
    /// Relative distance allowed for the loss and for a gradient, and the least
    /// cosine of a gradient with its reference.
    const LOSS: f64 = 0.01;
    const DISTANCE: f64 = 0.05;
    const COSINE: f64 = 0.999;
    let device = Device::from_env()?;
    let cpu = Device::Cpu;
    let path = fixtures::fixture("qwen3_5_dspark_training/reference.safetensors");
    anyhow::ensure!(
        path.is_file(),
        "{}: run clumsy-transformer/tests/fixture.py qwen3-5-dspark first",
        path.display()
    );
    let mut reference = clumsy_nn::SourceArchive::open(&path).await?;
    let mut ids = Vec::new();
    for name in ["tokens", "choices", "anchors"] {
        let tensor = reference.load_tensor(name, &cpu).await?;
        ids.push(
            tensor
                .as_slice::<i64>()?
                .iter()
                .map(|&id| id as u32)
                .collect::<Vec<_>>(),
        );
    }
    let [tokens, choices, anchors] = ids.try_into().unwrap();
    let anchors = anchors.into_iter().map(|anchor| anchor as usize).collect::<Vec<_>>();
    let sequence = Sequence {
        tokens,
        choices,
        taps: vec![
            reference.load_tensor("tap.0", &device).await?,
            reference.load_tensor("tap.1", &device).await?,
        ],
        embeddings: reference.load_tensor("embeddings", &device).await?,
    };
    let mask = reference.load_tensor("mask", &device).await?;
    let trainer = Trainer::load(fixtures::fixture("qwen3_5_dspark"), device.clone()).await?;
    for anchors in [&[][..], &[usize::MAX]] {
        assert!(
            trainer.loss(&sequence, &mask, anchors).await.is_err(),
            "accepted invalid anchors: {anchors:?}"
        );
    }
    let (loss, scored) = trainer
        .loss(&sequence, &mask, &anchors)
        .await?
        .expect("the reference labels rows");
    assert!(scored.rows < anchors.len() * trainer.config().block_size && loss.device().to_owned().same_device(&device));
    let ours = f64::from(values(&loss).await?[0]);
    let expected = f64::from(values(&reference.load_tensor("loss", &cpu).await?).await?[0]);
    let rounded = f64::from(values(&reference.load_tensor("bf16.loss", &cpu).await?).await?[0]);
    println!(
        "DSPARK_TRAINING_REFERENCE device={device:?} loss={ours:.6} pytorch={expected:.6} pytorch_bf16={rounded:.6} \
         rows={}",
        scored.rows
    );
    assert!(
        (ours - expected).abs() <= LOSS * expected,
        "loss {ours} against {expected}"
    );
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    let parameters = trainer.parameters();
    for parameter in parameters.iter() {
        let name = parameter.name();
        let gradient = gradients
            .get(parameter.variable().tensor())?
            .unwrap_or_else(|| panic!("{name}: no gradient"));
        assert!(
            gradient.device().to_owned().same_device(&device),
            "{name}: gradient left the device"
        );
        let ours = values(gradient).await?;
        let expected = values(&reference.load_tensor(&format!("gradient.{name}"), &cpu).await?).await?;
        let rounded = values(&reference.load_tensor(&format!("bf16.gradient.{name}"), &cpu).await?).await?;
        let (cosine, distance) = agreement(&ours, &expected);
        let (rounded_cosine, rounded_distance) = agreement(&rounded, &expected);
        println!(
            "DSPARK_TRAINING_REFERENCE gradient={name} cosine={cosine:.5} distance={distance:.4} \
             pytorch_bf16_cosine={rounded_cosine:.5} pytorch_bf16_distance={rounded_distance:.4}"
        );
        assert!(
            cosine >= COSINE && distance <= DISTANCE,
            "{name}: gradient cosine {cosine}, distance {distance}"
        );
    }
    let stored = reference
        .tensors()
        .keys()
        .filter(|name| name.starts_with("gradient."))
        .count();
    assert_eq!(
        parameters.len(),
        stored,
        "the reference and the trainer cover the same weights"
    );
    Ok(())
}
