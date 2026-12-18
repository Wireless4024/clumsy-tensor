//! Actual pinned ordered-reference DiT observations and request contracts.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    BF16,
    DType,
    Device,
    Result,
    SourceArchive,
    Tensor,
    TensorMut,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::{
    creation,
    shape,
};
use clumsy_transformer::qwen::image2_1::{
    dit::{
        Config,
        PrefixCache,
        ReferenceImage,
        ReferenceShape,
        Transformer,
    },
    scheduler::{
        Config as SchedulerConfig,
        DenoisingSession,
        model_timestep,
    },
};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    ops::Range,
};
mod fixtures;
mod support;

#[derive(Deserialize)]
struct Step {
    name: String,
    mode: String,
    timestep: f32,
    trace: Vec<String>,
}
#[derive(Deserialize)]
struct ReferenceInput {
    slots: [usize; 2],
    geometry: [usize; 2],
    tensor: String,
}
#[derive(Deserialize)]
struct Case {
    name: String,
    references: Vec<ReferenceInput>,
    target_geometry: [usize; 2],
    text_rows: usize,
    prefix_rows: usize,
    retained_bytes: usize,
    steps: Vec<Step>,
}
impl Case {
    fn reference<'a>(&self, latents: &'a Tensor) -> ReferenceImage<'a> {
        assert_eq!(self.references.len(), 1);
        let slots = self.references[0].slots;
        ReferenceImage {
            latents,
            slots: slots[0]..slots[1],
        }
    }
    fn references<'a>(&self, latents: &'a [Tensor]) -> Vec<ReferenceImage<'a>> {
        assert_eq!(self.references.len(), latents.len());
        self.references
            .iter()
            .zip(latents)
            .map(|(reference, latents)| ReferenceImage {
                latents,
                slots: reference.slots[0]..reference.slots[1],
            })
            .collect()
    }
    fn shapes(&self) -> Vec<ReferenceShape> {
        self.references
            .iter()
            .map(|reference| ReferenceShape {
                slots: reference.slots[0]..reference.slots[1],
                geometry: reference.geometry,
            })
            .collect()
    }
}
#[derive(Deserialize)]
struct Reference {
    recipe: usize,
    tensor_file: String,
    cases: Vec<Case>,
}
fn metadata(backend: &str) -> Result<Reference> {
    Ok(serde_json::from_slice(&std::fs::read(
        fixtures::fixture("qwen_image21_edit_dit").join(format!("reference-bf16-{backend}.json")),
    )?)?)
}
async fn model(device: Device) -> Result<Transformer> {
    Transformer::load(fixtures::fixture("qwen_image21_dit").join("transformer"), device).await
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
async fn same(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape(), "{name}");
    assert_eq!(actual.dtype(), expected.dtype(), "{name}");
    assert_eq!(to_le_bytes(actual).await?, to_le_bytes(expected).await?, "{name}");
    Ok(())
}
async fn compare(actual: &Tensor, expected: &Tensor, name: &str, strict: bool) -> Result<()> {
    let comparison = support::numerics::compare(actual, expected)
        .await
        .with_context(|| format!("{name}: invalid reference comparison"))?;
    println!(
        "IMAGE21_EDIT_DIT_{} {name}: {comparison}",
        if strict { "PARITY" } else { "DIAGNOSTIC" }
    );
    ensure!(
        !strict || comparison.passed(),
        "{name}: Diffusers edit reference budget exceeded: {comparison}"
    );
    Ok(())
}
async fn diagnose_internal(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    let comparison =
        support::numerics::compare_with(actual, expected, support::numerics::Budget::SameImplementation).await?;
    println!("IMAGE21_EDIT_DIT_INTERNAL_DIAGNOSTIC {name}: {comparison}");
    Ok(())
}

#[test]
fn reference_cache_geometry() -> Result<()> {
    let config = Config::from_json(serde_json::json!({
        "_class_name":"QwenImage21Transformer2DModel", "patch_size":1,
        "in_channels":64, "out_channels":64, "num_layers":2, "attention_head_dim":128,
        "num_attention_heads":2, "context_in_dim":64, "mlp_ratio":3,
        "axes_dims_rope":[16,56,56], "eps":1e-6, "causal_condition":true,
    }))?;
    let shape = |slots, geometry| ReferenceShape { slots, geometry };
    assert_eq!(
        config.references_prefix_cache_bytes(7, &[shape(2..4, [2, 4])])?,
        13 * 2 * 256 * 4
    );
    assert_eq!(
        config.references_prefix_cache_bytes(4, &[shape(0..1, [2, 2])])?,
        7 * 2 * 256 * 4
    );
    assert_eq!(
        config.references_prefix_cache_bytes(4, &[shape(3..4, [2, 2])])?,
        7 * 2 * 256 * 4
    );
    // Expanded reference rows are not rotary frame positions.
    assert_eq!(
        config.references_prefix_cache_bytes(4097, &[shape(0..4096, [128, 128])])?,
        16385 * 2 * 256 * 4
    );
    assert!(
        config
            .references_prefix_cache_bytes(8190, &[shape(0..1, [2, 2])])
            .is_ok()
    );
    let reversed = Range {
        start: usize::MAX,
        end: 0,
    };
    for (rows, slots, geometry) in [
        (7, 2..2, [2, 4]),
        (7, 2..8, [2, 4]),
        (7, 2..3, [2, 4]),
        (1, 0..1, [2, 2]),
        (7, 2..4, [1, 8]),
        (7, 2..4, [0, 4]),
        (7, 2..4, [2, 2050]),
        (8191, 0..1, [2, 2]),
        (usize::MAX, 0..1, [2, 2]),
        (7, reversed, [2, 4]),
    ] {
        assert!(
            config
                .references_prefix_cache_bytes(rows, &[shape(slots, geometry)])
                .is_err()
        );
    }
    assert_eq!(
        config.references_prefix_cache_bytes(7, &[])?,
        config.prefix_cache_bytes(7)?
    );
    assert_eq!(
        config.references_prefix_cache_bytes(15, &[shape(2..4, [2, 4]), shape(7..13, [4, 6]),])?,
        39 * 2 * 256 * 4
    );
    assert_eq!(
        config.references_prefix_cache_bytes(13, &[shape(2..4, [2, 4]), shape(4..10, [4, 6]),])?,
        37 * 2 * 256 * 4
    );
    for references in [
        vec![shape(7..13, [4, 6]), shape(2..4, [2, 4])],
        vec![shape(2..4, [2, 4]), shape(3..9, [4, 6])],
        vec![shape(2..4, [2, 4]), shape(4..6, [4, 6])],
        vec![shape(2..4, [2, 4]), shape(10..16, [4, 6])],
    ] {
        assert!(config.references_prefix_cache_bytes(15, &references).is_err());
    }
    assert!(
        config
            .references_prefix_cache_bytes(8, &[shape(0..2, [2, 4]), shape(2..8, [4, 6]),])
            .is_err()
    );
    // Each reference fits alone, but their combined frame advancement does not.
    assert!(
        config
            .references_prefix_cache_bytes(8188, &[shape(0..2, [2, 4])])
            .is_ok()
    );
    assert!(
        config
            .references_prefix_cache_bytes(8188, &[shape(0..2, [2, 4]), shape(2..4, [2, 4]),])
            .is_err()
    );
    Ok(())
}

async fn traces(
    observed: &BTreeMap<String, Tensor>,
    archive: &mut SourceArchive<'_>,
    case: &Case,
    step: &Step,
    strict: bool,
) -> Result<()> {
    for field in &step.trace {
        let key = format!("{}.{}.{field}", case.name, step.name);
        let actual = observed.get(field).with_context(|| format!("missing {key}"))?;
        compare(actual, &archive.load_tensor(&key, &Device::Cpu).await?, &key, strict).await?;
    }
    let target_rows = case.target_geometry.iter().product::<usize>();
    let active_rows = target_rows + if step.mode == "cached" { 0 } else { case.prefix_rows };
    assert_eq!(observed["joint_input"].layout().dim(0), active_rows);
    if step.mode == "cached" {
        assert!(!observed.keys().any(|name| name.starts_with("txt_in.")));
        assert_eq!(observed["packed_latents"].layout().dim(0), target_rows);
        for (name, tensor) in observed
            .iter()
            .filter(|(name, _)| name.starts_with("transformer_blocks."))
        {
            assert_eq!(tensor.layout().dim(0), target_rows, "target-only work in {name}");
        }
    }
    Ok(())
}
async fn numerical(device: Device, backend: &str, multiple: Option<bool>, strict: bool) -> Result<()> {
    let reference = metadata(backend)?;
    assert_eq!(reference.recipe, 2);
    assert_eq!(
        reference
            .cases
            .iter()
            .map(|case| case.name.as_str())
            .collect::<Vec<_>>(),
        [
            "middle2x4",
            "middle4x2",
            "leading2x2",
            "trailing2x2",
            "separated2x4_4x6",
            "reversed4x6_2x4",
            "adjacent2x4_4x6",
        ]
    );
    assert_eq!(
        reference
            .cases
            .iter()
            .map(|case| case.references.len())
            .collect::<Vec<_>>(),
        [1, 1, 1, 1, 2, 2, 2]
    );
    let mut archive =
        SourceArchive::open(fixtures::fixture("qwen_image21_edit_dit").join(reference.tensor_file)).await?;
    let model = model(device.clone()).await?;
    for case in reference.cases {
        if multiple.is_some_and(|multiple| multiple != (case.references.len() > 1)) {
            continue;
        }
        let conditioning = archive
            .load_tensor(&format!("{}.conditioning", case.name), &device)
            .await?;
        let mut images = Vec::with_capacity(case.references.len());
        for reference in &case.references {
            let image = archive.load_tensor(&reference.tensor, &device).await?;
            assert_eq!(image.shape()[1..], reference.geometry);
            images.push(image);
        }
        let references = case.references(&images);
        assert_eq!(
            model.references_prefix_cache_bytes(conditioning.layout().dim(0), &case.shapes())?,
            case.retained_bytes
        );
        assert_eq!(case.steps.len(), 3);
        let first = &case.steps[0];
        assert_eq!(first.mode, "extract");
        let latents = archive
            .load_tensor(&format!("{}.{}.latents", case.name, first.name), &device)
            .await?;
        assert_eq!(latents.shape()[1..], case.target_geometry);
        let mut observed = BTreeMap::new();
        let (velocity, cache) = model
            .prefill_with_references_observed(
                &latents,
                &conditioning,
                &references,
                first.timestep,
                case.retained_bytes,
                |name, tensor| {
                    assert!(observed.insert(name.to_owned(), tensor.clone()).is_none());
                },
            )
            .await?;
        assert_eq!(cache.text_rows(), case.text_rows);
        assert_eq!(cache.prefix_rows(), case.prefix_rows);
        assert_eq!(cache.retained_bytes(), case.retained_bytes);
        assert_eq!(cache.geometry(), case.target_geometry);
        assert!(!velocity.shares_storage(&observed["proj_out"]));
        assert_eq!(velocity.storage().num_bytes(), velocity.numel() * 2);
        traces(&observed, &mut archive, &case, first, strict).await?;
        let heads = model.config().num_attention_heads;
        let head_dim = model.config().attention_head_dim;
        for index in 0..model.config().num_layers {
            for (kind, observed_key) in [("key", "attn.rotary_k"), ("value", "attn.to_v")] {
                let full = &observed[&format!("transformer_blocks.{index}.{observed_key}")];
                let full = full.reshape(&[full.layout().dim(0), heads, head_dim])?;
                let key = format!("{}.cache.{index}.{kind}", case.name);
                compare(
                    &full.narrow(0, 0, case.prefix_rows)?,
                    &archive.load_tensor(&key, &Device::Cpu).await?,
                    &key,
                    strict,
                )
                .await?;
            }
        }
        let full = model
            .velocity_with_references(&latents, &conditioning, &references, first.timestep)
            .await?;
        same(&velocity, &full, "cache extraction preserves the full pass").await?;
        for step in &case.steps[1..] {
            assert_eq!(step.mode, "cached");
            let key = format!("{}.{}", case.name, step.name);
            let latents = archive.load_tensor(&format!("{key}.latents"), &device).await?;
            observed.clear();
            let cached = cache
                .velocity_observed(&latents, step.timestep, |name, tensor| {
                    assert!(observed.insert(name.to_owned(), tensor.clone()).is_none());
                })
                .await?;
            traces(&observed, &mut archive, &case, step, strict).await?;
            let full = model
                .velocity_with_references(&latents, &conditioning, &references, step.timestep)
                .await?;
            compare(
                &full,
                &archive
                    .load_tensor(&format!("{key}.full_velocity"), &Device::Cpu)
                    .await?,
                &format!("{key}.full_velocity"),
                strict,
            )
            .await?;
            // Reduced-precision cached/full equality is not promised by the donor.
            diagnose_internal(&cached, &full, &format!("{key}.cached_vs_full")).await?;
        }
    }
    assert_eq!(model.placement().stats()?.active_leases, 0);
    Ok(())
}

async fn full_output(
    model: &Transformer,
    latents: &Tensor,
    conditioning: &Tensor,
    reference: ReferenceImage<'_>,
    timestep: f32,
) -> Result<(Tensor, Tensor)> {
    full_outputs(model, latents, conditioning, std::slice::from_ref(&reference), timestep).await
}
async fn full_outputs(
    model: &Transformer,
    latents: &Tensor,
    conditioning: &Tensor,
    references: &[ReferenceImage<'_>],
    timestep: f32,
) -> Result<(Tensor, Tensor)> {
    let mut full = None;
    let output = model
        .velocity_with_references_observed(latents, conditioning, references, timestep, |name, tensor| {
            if name == "proj_out" {
                full = Some(tensor.clone());
            }
        })
        .await?;
    Ok((output, full.context("missing full projection")?))
}
async fn changed_rows(input: &Tensor, rows: Range<usize>, delta: f32) -> Result<Tensor> {
    let mut parts = Vec::new();
    if rows.start > 0 {
        parts.push(input.narrow(0, 0, rows.start)?);
    }
    parts.push(
        input
            .narrow(0, rows.start, rows.end - rows.start)?
            .add_scalar(BF16::from_f32(delta))
            .await?,
    );
    if rows.end < input.layout().dim(0) {
        parts.push(input.narrow(0, rows.end, input.layout().dim(0) - rows.end)?);
    }
    shape::cat(&parts.iter().collect::<Vec<_>>(), 0).await
}
async fn contracts(device: Device) -> Result<()> {
    let reference = metadata("cpu")?;
    let case = &reference.cases[0];
    let mut archive =
        SourceArchive::open(fixtures::fixture("qwen_image21_edit_dit").join(&reference.tensor_file)).await?;
    let conditioning = archive.load_tensor("middle2x4.conditioning", &device).await?;
    let image = archive.load_tensor("middle2x4.reference_latents", &device).await?;
    let latents = archive.load_tensor("middle2x4.prefill.latents", &device).await?;
    let model = model(device.clone()).await?;
    let (velocity, full) = full_output(&model, &latents, &conditioning, case.reference(&image), 0.73).await?;
    let image_rows = image.layout().dim(1) * image.layout().dim(2);
    let before = case.references[0].slots[0];
    let suffix = before + image_rows;
    let mut changed_image = TensorMut::copy(&image).await?;
    changed_image
        .set_region(
            &[0, 1, 3],
            &image
                .narrow(1, 1, 1)?
                .narrow(2, 3, 1)?
                .add_scalar(BF16::from_f32(4.))
                .await?,
        )
        .await?;
    let (influenced, changed_full) = full_output(
        &model,
        &latents,
        &conditioning,
        case.reference(changed_image.as_tensor()),
        0.73,
    )
    .await?;
    same(
        &full.narrow(0, 0, before)?,
        &changed_full.narrow(0, 0, before)?,
        "text before reference stays causal",
    )
    .await?;
    assert_ne!(
        values(&full.narrow(0, before, 1)?).await?,
        values(&changed_full.narrow(0, before, 1)?).await?,
        "first reference row sees the last reference row"
    );
    assert_ne!(
        values(&full.narrow(0, suffix, 1)?).await?,
        values(&changed_full.narrow(0, suffix, 1)?).await?,
        "text after reference sees the reference block"
    );
    assert_ne!(
        values(&velocity).await?,
        values(&influenced).await?,
        "reference affects target velocity"
    );

    let changed = changed_rows(
        &conditioning,
        conditioning.layout().dim(0) - 1..conditioning.layout().dim(0),
        3.,
    )
    .await?;
    let (_, changed_full) = full_output(&model, &latents, &changed, case.reference(&image), 0.73).await?;
    same(
        &full.narrow(0, 0, case.prefix_rows - 1)?,
        &changed_full.narrow(0, 0, case.prefix_rows - 1)?,
        "suffix text stays causal after the image block",
    )
    .await?;
    let replaced = changed_rows(
        &conditioning,
        case.references[0].slots[0]..case.references[0].slots[1],
        5.,
    )
    .await?;
    let (replaced_velocity, replaced_full) =
        full_output(&model, &latents, &replaced, case.reference(&image), 0.73).await?;
    same(&full, &replaced_full, "VLM image slots are replaced, not concatenated").await?;
    same(&velocity, &replaced_velocity, "replaced slots do not affect velocity").await?;
    let changed_target = latents.add_scalar(BF16::from_f32(0.5)).await?;
    let (_, changed_full) = full_output(&model, &changed_target, &conditioning, case.reference(&image), 0.73).await?;
    same(
        &full.narrow(0, 0, case.prefix_rows)?,
        &changed_full.narrow(0, 0, case.prefix_rows)?,
        "prefix cannot see target",
    )
    .await?;
    let (_, changed_full) = full_output(&model, &latents, &conditioning, case.reference(&image), 0.11).await?;
    same(
        &full.narrow(0, 0, case.prefix_rows)?,
        &changed_full.narrow(0, 0, case.prefix_rows)?,
        "all prefix rows use timestep zero",
    )
    .await?;
    let strided = image.transpose(1, 2)?.contiguous().await?.transpose(1, 2)?;
    same(
        &velocity,
        &model
            .velocity_with_references(&latents, &conditioning, &[case.reference(&strided)], 0.73)
            .await?,
        "strided reference grid",
    )
    .await?;

    let acquisitions = model.placement().stats()?.outer_acquisitions;
    for slots in [0..0, 2..3, 2..8] {
        let reference = ReferenceImage { latents: &image, slots };
        assert!(
            model
                .velocity_with_references(&latents, &conditioning, &[reference], 0.5)
                .await
                .is_err()
        );
    }
    for invalid in [
        image.to_dtype(DType::F32).await?,
        creation::full(BF16::from_f32(0.), &[64, 1, 8], &device).await?,
        creation::full(BF16::from_f32(0.), &[32, 2, 4], &device).await?,
        creation::full(BF16::from_f32(0.), &[64, 8], &device).await?,
    ] {
        assert!(
            model
                .velocity_with_references(&latents, &conditioning, &[case.reference(&invalid)], 0.5)
                .await
                .is_err()
        );
    }
    if !matches!(device, Device::Cpu) {
        assert!(
            model
                .velocity_with_references(
                    &latents,
                    &conditioning,
                    &[case.reference(&image.to_device(&Device::Cpu).await?)],
                    0.5
                )
                .await
                .is_err()
        );
    }
    assert!(
        model
            .prefill_with_references(
                &latents,
                &conditioning,
                &[case.reference(&image)],
                0.73,
                case.retained_bytes - 1
            )
            .await
            .is_err()
    );
    assert_eq!(
        model.placement().stats()?.outer_acquisitions,
        acquisitions,
        "validate before weight acquisition"
    );

    let mut source_image = TensorMut::copy(&image).await?;
    let mut source_text = TensorMut::copy(&conditioning).await?;
    let image_alias = source_image.to_tensor();
    let text_alias = source_text.to_tensor();
    let (_, cache) = model
        .prefill_with_references(
            &latents,
            &text_alias,
            &[case.reference(&image_alias)],
            0.73,
            case.retained_bytes,
        )
        .await?;
    let expected = cache.velocity(&latents, 0.23).await?;
    source_image.fill(BF16::from_f32(0.)).await?;
    source_text.fill(BF16::from_f32(0.)).await?;
    same(
        &expected,
        &cache.velocity(&latents, 0.23).await?,
        "cache snapshots both input owners",
    )
    .await?;
    drop((source_image, source_text, image_alias, text_alias));
    same(
        &expected,
        &cache.velocity(&latents, 0.23).await?,
        "cache survives source release",
    )
    .await?;
    assert!(cache.velocity(&latents.transpose(1, 2)?, 0.23).await.is_err());

    let schedule = SchedulerConfig::load(fixtures::fixture("qwen_image21_scheduler").join("scheduler"))?;
    assert!(
        DenoisingSession::new_with_references(
            &model,
            &conditioning,
            &[case.reference(&image)],
            latents.copy().await?,
            &schedule,
            3
        )?
        .with_prefix_cache(case.retained_bytes - 1)
        .is_err()
    );
    let mut session = DenoisingSession::new_with_references(
        &model,
        &conditioning,
        &[case.reference(&image)],
        latents.copy().await?,
        &schedule,
        3,
    )?
    .with_prefix_cache(case.retained_bytes)?;
    let mut manual = schedule
        .schedule(case.target_geometry[0], case.target_geometry[1], 3)?
        .start(latents.copy().await?)?;
    assert_eq!(
        session.state().schedule().sigmas(),
        manual.schedule().sigmas(),
        "schedule counts target rows only"
    );
    let mut manual_prefix: Option<PrefixCache<'_>> = None;
    for index in 0..3 {
        let timestep = model_timestep(manual.next_timestep().context("missing manual timestep")?)?;
        let prediction = if let Some(prefix) = &manual_prefix {
            prefix.velocity(manual.sample(), timestep).await?
        } else {
            let (prediction, prefix) = model
                .prefill_with_references(
                    manual.sample(),
                    &conditioning,
                    &[case.reference(&image)],
                    timestep,
                    case.retained_bytes,
                )
                .await?;
            manual_prefix = Some(prefix);
            prediction
        };
        manual.advance(&prediction).await?;
        session.advance().await?;
        assert_eq!(session.state().step_index(), index + 1);
        assert_eq!(
            session
                .prefix_cache()
                .context("missing committed prefix")?
                .prefix_rows(),
            case.prefix_rows
        );
        same(
            session.state().sample(),
            manual.sample(),
            "reference-conditioned Euler integration",
        )
        .await?;
    }
    assert_eq!(model.placement().stats()?.active_leases, 0);
    Ok(())
}

async fn multiple_contracts(device: Device) -> Result<()> {
    let metadata = metadata("cpu")?;
    assert_eq!(metadata.recipe, 2);
    let case = metadata
        .cases
        .iter()
        .find(|case| case.name == "adjacent2x4_4x6")
        .context("missing adjacent-reference case")?;
    let mut archive =
        SourceArchive::open(fixtures::fixture("qwen_image21_edit_dit").join(&metadata.tensor_file)).await?;
    let conditioning = archive
        .load_tensor(&format!("{}.conditioning", case.name), &device)
        .await?;
    let latents = archive
        .load_tensor(&format!("{}.prefill.latents", case.name), &device)
        .await?;
    let mut images = Vec::new();
    for reference in &case.references {
        images.push(archive.load_tensor(&reference.tensor, &device).await?);
    }
    let references = case.references(&images);
    assert_eq!(references.len(), 2);
    assert_eq!(references[0].slots.end, references[1].slots.start);
    let model = model(device.clone()).await?;
    let (velocity, full) = full_outputs(&model, &latents, &conditioning, &references, 0.41).await?;
    let second_start = references[0].slots.start + case.references[0].geometry.iter().product::<usize>();
    let second_changed = images[1].add_scalar(BF16::from_f32(4.)).await?;
    let changed_references = [
        references[0].clone(),
        ReferenceImage {
            latents: &second_changed,
            slots: references[1].slots.clone(),
        },
    ];
    let (changed_velocity, changed_full) =
        full_outputs(&model, &latents, &conditioning, &changed_references, 0.41).await?;
    same(
        &full.narrow(0, 0, second_start)?,
        &changed_full.narrow(0, 0, second_start)?,
        "adjacent references are distinct blocks: the first cannot see the second",
    )
    .await?;
    assert_ne!(
        values(&velocity).await?,
        values(&changed_velocity).await?,
        "second reference affects target"
    );
    let first_changed = images[0].add_scalar(BF16::from_f32(4.)).await?;
    let changed_references = [
        ReferenceImage {
            latents: &first_changed,
            slots: references[0].slots.clone(),
        },
        references[1].clone(),
    ];
    let (_, changed_full) = full_outputs(&model, &latents, &conditioning, &changed_references, 0.41).await?;
    assert_ne!(
        values(&full.narrow(0, second_start, 1)?).await?,
        values(&changed_full.narrow(0, second_start, 1)?).await?,
        "second reference can see the first reference"
    );
    let mut replaced = conditioning.clone();
    for reference in &references {
        replaced = changed_rows(&replaced, reference.slots.clone(), 5.).await?;
    }
    let (replaced_velocity, replaced_full) = full_outputs(&model, &latents, &replaced, &references, 0.41).await?;
    same(&full, &replaced_full, "all VLM image slots are replaced").await?;
    same(
        &velocity,
        &replaced_velocity,
        "no reference placeholder survives replacement",
    )
    .await?;
    let changed_target = latents.add_scalar(BF16::from_f32(0.5)).await?;
    let (_, changed_full) = full_outputs(&model, &changed_target, &conditioning, &references, 0.11).await?;
    same(
        &full.narrow(0, 0, case.prefix_rows)?,
        &changed_full.narrow(0, 0, case.prefix_rows)?,
        "all reference prefixes are independent of target and timestep",
    )
    .await?;
    let strided = images[1].transpose(1, 2)?.contiguous().await?.transpose(1, 2)?;
    same(
        &velocity,
        &model
            .velocity_with_references(
                &latents,
                &conditioning,
                &[
                    references[0].clone(),
                    ReferenceImage {
                        latents: &strided,
                        slots: references[1].slots.clone(),
                    },
                ],
                0.41,
            )
            .await?,
        "strided later reference grid",
    )
    .await?;

    let acquisitions = model.placement().stats()?.outer_acquisitions;
    assert!(
        model
            .velocity_with_references(
                &latents,
                &conditioning,
                &[references[1].clone(), references[0].clone()],
                0.41
            )
            .await
            .is_err()
    );
    assert!(
        model
            .velocity_with_references(
                &latents,
                &conditioning,
                &[
                    references[0].clone(),
                    ReferenceImage {
                        latents: &images[1],
                        slots: 3..9
                    }
                ],
                0.41
            )
            .await
            .is_err()
    );
    let invalid = images[1].to_dtype(DType::F32).await?;
    assert!(
        model
            .velocity_with_references(
                &latents,
                &conditioning,
                &[
                    references[0].clone(),
                    ReferenceImage {
                        latents: &invalid,
                        slots: references[1].slots.clone()
                    }
                ],
                0.41
            )
            .await
            .is_err()
    );
    assert!(
        model
            .prefill_with_references(&latents, &conditioning, &references, 0.41, case.retained_bytes - 1)
            .await
            .is_err()
    );
    assert_eq!(
        model.placement().stats()?.outer_acquisitions,
        acquisitions,
        "validate every reference before acquisition"
    );

    let mut mutable_images = Vec::new();
    for image in &images {
        mutable_images.push(TensorMut::copy(image).await?);
    }
    let aliases = mutable_images.iter().map(TensorMut::to_tensor).collect::<Vec<_>>();
    let mut mutable_text = TensorMut::copy(&conditioning).await?;
    let text_alias = mutable_text.to_tensor();
    let (_, cache) = model
        .prefill_with_references(
            &latents,
            &text_alias,
            &case.references(&aliases),
            0.41,
            case.retained_bytes,
        )
        .await?;
    let expected = cache.velocity(&latents, 0.23).await?;
    for image in &mut mutable_images {
        image.fill(BF16::from_f32(0.)).await?;
    }
    mutable_text.fill(BF16::from_f32(0.)).await?;
    drop((mutable_images, aliases, mutable_text, text_alias));
    same(
        &expected,
        &cache.velocity(&latents, 0.23).await?,
        "cache owns a snapshot of every reference and text",
    )
    .await?;

    let schedule = SchedulerConfig::load(fixtures::fixture("qwen_image21_scheduler").join("scheduler"))?;
    let mut session = {
        let temporary = case.references(&images);
        DenoisingSession::new_with_references(&model, &conditioning, &temporary, latents.copy().await?, &schedule, 3)?
    }
    .with_prefix_cache(case.retained_bytes)?;
    let mut manual = schedule
        .schedule(case.target_geometry[0], case.target_geometry[1], 3)?
        .start(latents.copy().await?)?;
    assert_eq!(
        session.state().schedule().sigmas(),
        manual.schedule().sigmas(),
        "schedule excludes reference rows"
    );
    let mut prefix: Option<PrefixCache<'_>> = None;
    for index in 0..3 {
        let timestep = model_timestep(manual.next_timestep().context("missing manual timestep")?)?;
        let prediction = if let Some(prefix) = &prefix {
            prefix.velocity(manual.sample(), timestep).await?
        } else {
            let (prediction, retained) = model
                .prefill_with_references(
                    manual.sample(),
                    &conditioning,
                    &references,
                    timestep,
                    case.retained_bytes,
                )
                .await?;
            prefix = Some(retained);
            prediction
        };
        manual.advance(&prediction).await?;
        session.advance().await?;
        assert_eq!(session.state().step_index(), index + 1);
        assert_eq!(
            session
                .prefix_cache()
                .context("missing committed prefix")?
                .prefix_rows(),
            case.prefix_rows
        );
        same(
            session.state().sample(),
            manual.sample(),
            "ordered-reference Euler integration",
        )
        .await?;
    }
    // The reversed donor case preserves the same images and target, not merely
    // a second random example with swapped geometry labels.
    for (left, right) in [
        (
            "separated2x4_4x6.reference.0.latents",
            "reversed4x6_2x4.reference.1.latents",
        ),
        (
            "separated2x4_4x6.reference.1.latents",
            "reversed4x6_2x4.reference.0.latents",
        ),
        ("separated2x4_4x6.prefill.latents", "reversed4x6_2x4.prefill.latents"),
    ] {
        same(
            &archive.load_tensor(left, &device).await?,
            &archive.load_tensor(right, &device).await?,
            "reversed fixture preserves input identity",
        )
        .await?;
    }
    assert_eq!(model.placement().stats()?.active_leases, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers ordered-reference fixtures"]
async fn cpu_edit_dit_reference_diagnostics() -> Result<()> {
    numerical(Device::Cpu, "cpu", None, false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers ordered-reference fixtures"]
async fn cuda_edit_dit_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    numerical(device, "cuda", Some(false), true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers ordered-reference fixtures"]
async fn cuda_multiple_edit_dit_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    numerical(device, "cuda", Some(true), true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers ordered-reference fixtures"]
async fn cuda_multiple_edit_dit_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    numerical(device, "cuda", Some(true), false).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated ordered-reference DiT and scheduler fixtures"]
async fn cpu_edit_dit_contracts() -> Result<()> {
    contracts(Device::Cpu).await?;
    multiple_contracts(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated ordered-reference DiT and scheduler fixtures"]
async fn cuda_edit_dit_contracts() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    contracts(device.clone()).await?;
    multiple_contracts(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_edit_dit_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    numerical(device, "cuda", Some(false), true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_multiple_edit_dit_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    numerical(device, "cuda", Some(true), false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_edit_dit_contracts() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    contracts(device.clone()).await?;
    multiple_contracts(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and the generated independent CUDA reference fixture"]
async fn hip_multiple_edit_dit_reference_strict() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    numerical(device, "cuda", Some(true), true).await
}
