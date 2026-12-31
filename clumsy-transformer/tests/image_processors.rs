use anyhow::ensure;
use clumsy_nn::{
    DType,
    Device,
    Result,
    Tensor,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use clumsy_transformer::{
    gemma::gemma4,
    image::{
        ImagePlan,
        RgbImage,
    },
    qwen::qwen3_5,
};
use safetensors::{
    Dtype,
    SafeTensors,
};
use serde::Deserialize;
#[path = "support/image_coordinates.rs"]
mod image_coordinates;

#[derive(Deserialize)]
struct Case {
    name: String,
    family: String,
    sizes: Vec<[usize; 2]>,
    soft_tokens: Option<Vec<usize>>,
}
#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    cases: Vec<Case>,
}
async fn compare(
    pixels: &Tensor,
    positions: &Tensor,
    plan: &ImagePlan,
    name: &str,
    tensors: &SafeTensors<'_>,
) -> Result<()> {
    let expected = tensors.tensor(&format!("{name}.pixels"))?;
    ensure!(
        pixels.dtype() == DType::F32 && pixels.shape() == expected.shape(),
        "{name}: pixel shape/dtype"
    );
    let actual = pixels.to_device(&Device::Cpu).await?;
    let reference = from_le_bytes(expected.data(), DType::F32, expected.shape(), &Device::Cpu).await?;
    let mut maximum = 0.0f32;
    for (index, (&a, &b)) in actual
        .as_slice::<f32>()?
        .iter()
        .zip(reference.as_slice::<f32>()?.iter())
        .enumerate()
    {
        maximum = maximum.max((a - b).abs());
        ensure!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 3e-5 + 3e-5 * b.abs(),
            "{name}.pixels[{index}]: {a} != {b}"
        );
    }
    let expected = tensors.tensor(&format!("{name}.positions"))?;
    ensure!(
        expected.dtype() == Dtype::I64 && positions.dtype() == DType::I64 && positions.shape() == expected.shape(),
        "{name}: position shape/dtype"
    );
    ensure!(
        to_le_bytes(positions).await? == expected.data(),
        "{name}: position/grid mismatch"
    );
    assert_eq!(plan.pixel_shape(), pixels.shape().as_slice());
    assert_eq!(plan.output_bytes(), pixels.shape().iter().product::<usize>() * 4);
    println!(
        "IMAGE_PROCESSOR_PASS {name} max_abs={maximum} output_bytes={}",
        plan.output_bytes()
    );
    Ok(())
}
async fn reference(device: Device) -> Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/image_processors");
    let metadata: Reference = serde_json::from_slice(&std::fs::read(root.join("reference.json"))?)?;
    let bytes = std::fs::read(root.join(metadata.tensor_file))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    for case in metadata.cases {
        let images = case
            .sizes
            .iter()
            .enumerate()
            .map(|(i, &size)| {
                let raw = tensors.tensor(&format!("{}.source.{i}", case.name))?;
                ensure!(
                    raw.dtype() == Dtype::U8 && raw.shape() == [size[0], size[1], 3],
                    "source layout"
                );
                RgbImage::new(size, raw.data().to_vec())
            })
            .collect::<Result<Vec<_>>>()?;
        if case.family == "qwen" {
            let processor = qwen3_5::ImageProcessor::load(root.join(&case.name))?;
            let plan = processor.plan(&case.sizes)?;
            assert!(
                processor
                    .prepare(&images, &device, plan.output_bytes() - 1)
                    .await
                    .is_err()
            );
            let output = processor.prepare(&images, &device, plan.output_bytes()).await?;
            assert_eq!(&plan, output.plan());
            compare(
                &output.pixel_values,
                &image_coordinates::qwen_grid(output.plan()).await?,
                &plan,
                &case.name,
                &tensors,
            )
            .await?;
            for image in plan.images() {
                assert_eq!(image.visual_rows, image.patch_rows / processor.merge_size.pow(2));
            }
            if case.name == "qwen_mixed" {
                assert_eq!(
                    plan.images().iter().map(|i| i.resized_size).collect::<Vec<_>>(),
                    [[8, 12], [12, 16], [8, 12], [8, 16], [8, 12]]
                );
            }
        } else {
            let processor = gemma4::ImageProcessor::load(root.join(&case.name))?;
            let plan = processor.plan(&case.sizes)?;
            assert!(
                processor
                    .prepare(&images, &device, plan.output_bytes() - 1)
                    .await
                    .is_err()
            );
            let output = processor.prepare(&images, &device, plan.output_bytes()).await?;
            assert_eq!(&plan, output.plan());
            assert_eq!(
                Some(output.num_soft_tokens_per_image().collect::<Vec<_>>()),
                case.soft_tokens
            );
            compare(
                &output.pixel_values,
                &image_coordinates::gemma_positions(output.plan()).await?,
                &plan,
                &case.name,
                &tensors,
            )
            .await?;
        }
    }
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "run tests/fixture.py image-processors first"]
async fn cpu_reference() -> Result<()> {
    reference(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires image processor references and current native conv image"]
async fn cuda_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected CUDA");
    reference(device).await
}

#[test]
fn processor_type_may_be_absent_or_null() -> Result<()> {
    let json = serde_json::json!({"image_processor_type":null});
    assert_eq!(
        serde_json::to_value(qwen3_5::ImageProcessor::from_json(json.clone())?)?,
        serde_json::to_value(qwen3_5::ImageProcessor::default())?
    );
    assert_eq!(
        serde_json::to_value(gemma4::ImageProcessor::from_json(json)?)?,
        serde_json::to_value(gemma4::ImageProcessor::default())?
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn flat_transform_overrides_preserve_family_defaults() -> Result<()> {
    let json = serde_json::json!({"patch_size":1, "do_resize":false, "do_rescale":false, "image_mean":[1,2,3]});
    let qwen = qwen3_5::ImageProcessor::from_json(json.clone())?;
    let gemma = gemma4::ImageProcessor::from_json(serde_json::json!({"image_processor":json}))?;
    let images = [RgbImage::new([6, 6], [1, 2, 3].repeat(36))?];
    // Qwen normalizes the unscaled pixels; Gemma leaves them alone.
    let patches = qwen.prepare(&images, &Device::Cpu, usize::MAX).await?;
    assert!(patches.pixel_values.as_slice::<f32>()?.iter().all(|&v| v == 0.));
    let patches = gemma.prepare(&images, &Device::Cpu, usize::MAX).await?;
    assert_eq!(&patches.pixel_values.as_slice::<f32>()?[..3], &[1., 2., 3.]);
    for value in [serde_json::to_value(qwen)?, serde_json::to_value(gemma)?] {
        assert!(value.get("transform").is_none());
        assert_eq!(value["do_rescale"], false);
        assert_eq!(value["image_mean"], serde_json::json!([1., 2., 3.]));
    }
    Ok(())
}

#[test]
fn interpolation_is_used_only_when_resizing() -> Result<()> {
    let mut json = serde_json::json!({"do_resize":false, "resample":2});
    qwen3_5::ImageProcessor::from_json(json.clone())?;
    gemma4::ImageProcessor::from_json(json.clone())?;
    json["do_resize"] = true.into();
    assert!(qwen3_5::ImageProcessor::from_json(json.clone()).is_err());
    assert!(gemma4::ImageProcessor::from_json(json).is_err());
    Ok(())
}

#[test]
fn prepared_output_budget_counts_only_patch_pixels() -> Result<()> {
    let qwen = qwen3_5::ImageProcessor::from_json(serde_json::json!({
        "patch_size":2,"merge_size":2,"temporal_patch_size":2,"do_resize":false
    }))?;
    let gemma = gemma4::ImageProcessor::from_json(serde_json::json!({
        "patch_size":2,"pooling_kernel_size":3,"max_soft_tokens":70,"do_resize":false
    }))?;
    for plan in [qwen.plan(&[[12, 12]])?, gemma.plan(&[[12, 12]])?] {
        assert_eq!(plan.output_bytes(), plan.pixel_shape().iter().product::<usize>() * 4);
    }
    Ok(())
}

#[test]
fn checked_assets_geometry_and_input() -> Result<()> {
    assert!(RgbImage::new([0, 2], vec![]).is_err());
    assert!(RgbImage::new([2, 2], vec![0; 11]).is_err());
    assert!(RgbImage::new([usize::MAX, 2], vec![]).is_err());
    let mut qwen = qwen3_5::ImageProcessor::from_json(serde_json::json!({
        "patch_size":2,"merge_size":2,"temporal_patch_size":2,
        "size":{"shortest_edge":64,"longest_edge":256},
        "min_pixels":128,"max_pixels":512
    }))?;
    assert_eq!(qwen.size.shortest_edge, 128);
    assert_eq!(qwen.size.longest_edge, 512);
    assert!(qwen.plan(&[]).is_err());
    assert!(qwen.plan(&[[8, 12], [0, 4]]).is_err());
    assert!(qwen.plan(&[[1, 201]]).is_err());
    assert!(qwen.plan(&[[1, 200]]).is_ok());
    qwen.transform.do_resize = false;
    assert!(qwen.plan(&[[7, 12]]).is_err());
    qwen.temporal_patch_size = usize::MAX;
    assert!(qwen.plan(&[[8, 12]]).is_err());
    for invalid in [
        serde_json::json!(42),
        serde_json::json!({"resample":2}),
        serde_json::json!({"do_center_crop":true}),
        serde_json::json!({"patch_size":0}),
        serde_json::json!({"image_std":[0.0,1.0,1.0]}),
        serde_json::json!({"image_processor_type":"Qwen2VLImageProcessorPil"}),
        serde_json::json!({"image_processor_type":"Gemma4ImageProcessor"}),
        serde_json::json!({"backend":"pil"}),
    ] {
        assert!(qwen3_5::ImageProcessor::from_json(invalid).is_err());
    }
    let mut gemma = gemma4::ImageProcessor::from_json(
        serde_json::json!({"image_processor":{"patch_size":2,"pooling_kernel_size":3,"max_soft_tokens":70,"do_resize":false}}),
    )?;
    assert!(gemma.plan(&[[13, 18]]).is_err());
    assert!(gemma.plan(&[[120, 180]]).is_err());
    let plan = gemma.plan(&[[12, 18]])?;
    assert_eq!(plan.images()[0].visual_rows, 6);
    assert_eq!(plan.images()[0].patch_rows, 54);
    assert_eq!(plan.pixel_shape(), [1, 630, 12]);
    gemma.pooling_kernel_size = usize::MAX;
    assert!(gemma.plan(&[[12, 18]]).is_err());
    assert!(gemma4::ImageProcessor::from_json(serde_json::json!({"max_soft_tokens":71})).is_err());
    assert!(gemma4::ImageProcessor::from_json(serde_json::json!({"image_processor":null})).is_err());
    assert!(
        gemma4::ImageProcessor::from_json(serde_json::json!({"image_processor_type":"Gemma4ImageProcessorPil"}))
            .is_err()
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected HIP");
    reference(device).await
}
