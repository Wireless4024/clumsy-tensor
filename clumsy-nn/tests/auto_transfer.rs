#![cfg(all(feature = "cuda", feature = "hip"))]
//! Explicit group placement is not a consumer of the global convenience permission.
use clumsy_nn::*;
use clumsy_tensor::transfer::{
    auto_transfer_enabled,
    set_auto_transfer,
};
use safetensors::tensor::TensorView;

#[clumsy_compute_macros::test]
#[ignore = "requires actual CUDA and HIP devices and current NN images"]
async fn placed_owner_wins_with_permission_off_and_on() -> Result<()> {
    assert!(!auto_transfer_enabled());
    let path = std::env::temp_dir().join(format!("clumsy-placed-auto-{}.safetensors", std::process::id()));
    struct Remove(std::path::PathBuf);
    impl Drop for Remove {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let _remove = Remove(path.clone());
    let w = [1f32, 2., 3., 4.].map(f32::to_le_bytes);
    let b = [5f32, 6.].map(f32::to_le_bytes);
    let bytes = safetensors::serialize(
        [
            (
                "proj.weight",
                TensorView::new(safetensors::Dtype::F32, vec![2, 2], w.as_flattened())?,
            ),
            (
                "proj.bias",
                TensorView::new(safetensors::Dtype::F32, vec![2], b.as_flattened())?,
            ),
        ],
        None,
    )?;
    std::fs::write(&path, &bytes)?;
    let hip = Device::hip(0)?;
    let placement = Placement::new(
        SourceArchive::open(&path).await?,
        vec![
            PlacementOwner::new("nvidia", Device::cuda(0)?, 0),
            PlacementOwner::new("amd", hip.clone(), 24),
        ],
    )?;
    let layer = linear(2, 2, placement.builder(DType::F32)?.pp("proj")).await?;
    placement.resolve(Some(&PlacementProfile {
        rules: vec![PlacementRule {
            select: PlacementSelector::Group("proj".into()),
            compute: "amd".into(),
            residency: Residency::Deferred,
        }],
        ..Default::default()
    }))?;
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    let input = Tensor::from_slice(&[10f32, 20.], &[1, 2])?;
    for enabled in [false, true] {
        set_auto_transfer(enabled);
        let output = layer.forward_single(&input).await?;
        assert!(output.device().same_device(&hip.as_ref()));
        assert_eq!(output.to_device(&Device::Cpu).await?.as_slice::<f32>()?, [55., 116.]);
    }
    // Standalone matmul follows lhs, not the stored weight's group owner.
    let weight = layer.weight().acquire().await?;
    let standalone = input.matmul(&weight.permute(&[1, 0])?, None).await?;
    assert!(standalone.device().same_device(&Device::Cpu.as_ref()));
    assert_eq!(standalone.as_slice::<f32>()?, [50., 110.]);
    weight.finish().await?;
    set_auto_transfer(false);
    let erased = DynModule::new(layer);
    let output = erased.forward_single(&input).await?;
    assert!(output[0].device().same_device(&hip.as_ref()));
    assert_eq!(output[0].to_device(&Device::Cpu).await?.as_slice::<f32>()?, [55., 116.]);
    let stats = placement.stats()?;
    assert_eq!(stats.source.payload_bytes, 24);
    assert_eq!(stats.input_transfer_bytes, 24);
    assert_eq!(stats.active_leases, 0);
    assert_eq!(std::fs::read(path)?, bytes);
    assert_eq!(input.as_slice::<f32>()?, [10., 20.]);
    println!(
        "PLACED_AUTO_TRANSFER_PASS: typed/erased HIP owner with permission off/on, standalone lhs CPU, 24 source bytes, unchanged source/input"
    );
    Ok(())
}
