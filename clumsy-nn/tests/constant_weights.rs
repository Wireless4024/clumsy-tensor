//! Immutable checkpoint buffers retain their role through ordinary and logical loading.
use clumsy_nn::*;
use safetensors::tensor::TensorView;

fn archive() -> Result<SourceArchive<'static>> {
    let limit = 0.75f32.to_le_bytes();
    let parameter = [1f32.to_le_bytes(), 2f32.to_le_bytes()];
    let bytes = safetensors::serialize(
        [
            ("limit", TensorView::new(safetensors::Dtype::F32, vec![], &limit)?),
            (
                "weight",
                TensorView::new(safetensors::Dtype::F32, vec![2], parameter.as_flattened())?,
            ),
        ],
        None,
    )?;
    Ok(SourceArchive::from_bytes(&bytes)?.into_owned())
}
#[clumsy_compute_macros::test]
async fn plain_constant_weights_are_strict_and_excluded_from_training() -> Result<()> {
    let (vb, store) = VarBuilder::from_archive_for_training(archive()?, DType::F32, Device::Cpu)?;
    let constant = vb.get_weight(&[], "limit", WeightOptions::Constant).await?;
    let parameter = vb.get_weight(&[2], "weight", Default::default()).await?;
    assert_eq!(constant.as_tensor()?.as_slice::<f32>()?, [0.75]);
    let resident = vb.get(&[], "limit", WeightOptions::Constant).await?;
    assert!(resident.shares_storage(constant.as_tensor()?));
    assert!(!constant.as_tensor()?.requires_grad());
    assert!(parameter.as_tensor()?.requires_grad());
    assert!(store.get_mutable("limit").is_err());
    assert_eq!(
        store.info().iter().find(|v| v.name.as_ref() == "limit").unwrap().role,
        Role::Constant
    );
    assert_eq!(store.info().iter().filter(|v| v.role == Role::Parameter).count(), 1);
    assert!(vb.get_weight(&[1], "limit", WeightOptions::Constant).await.is_err());
    assert!(
        vb.with_dtype(DType::F64)
            .get_weight(&[], "limit", WeightOptions::Constant)
            .await
            .is_err()
    );
    assert!(
        vb.clone()
            .with_init(Init::Zeros)
            .get_weight(&[], "missing", WeightOptions::Constant)
            .await
            .is_err()
    );
    assert!(vb.get_weight(&[], "limit", Default::default()).await.is_err());
    let fresh = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu);
    assert!(fresh.get_weight(&[], "limit", WeightOptions::Constant).await.is_err());
    Ok(())
}
#[clumsy_compute_macros::test]
async fn logical_constants_survive_placement_training_and_export() -> Result<()> {
    let placement = Placement::from_archive(archive()?, vec![PlacementOwner::new("cpu", Device::Cpu, 12)])?;
    let vb = placement.builder(DType::F32)?;
    let (constant, parameter) = vb
        .with_group("vision", async |v| {
            Ok((
                v.get_weight(&[], "limit", WeightOptions::Constant).await?,
                v.get_weight(&[2], "weight", Default::default()).await?,
            ))
        })
        .await?;
    assert!(constant.is_logical());
    assert!(constant.as_tensor().is_err());
    assert_eq!(placement.stats()?.source.payload_bytes, 0);
    placement.resolve(None)?;
    let store = placement.materialize_training().await?;
    assert!(!store.get("limit")?.requires_grad());
    assert!(store.get("weight")?.requires_grad());
    assert!(store.get_mutable("limit").is_err());
    assert_eq!(
        store.info().iter().find(|v| v.name.as_ref() == "limit").unwrap().role,
        Role::Constant
    );
    let lease = constant.acquire().await?;
    assert_eq!(lease.as_slice::<f32>()?, [0.75]);
    lease.finish().await?;
    assert_eq!(parameter.layout().dims().collect::<Vec<_>>(), [2]);
    let path = std::env::temp_dir().join(format!("clumsy-constant-weights-{}.safetensors", std::process::id()));
    store.save(&path).await?;
    let loaded = VarStore::load(&path, Device::Cpu, LoadMode::Training).await;
    std::fs::remove_file(&path)?;
    let loaded = loaded?;
    assert_eq!(
        loaded.info().iter().find(|v| v.name.as_ref() == "limit").unwrap().role,
        Role::Constant
    );
    assert!(!loaded.get("limit")?.requires_grad());
    assert!(loaded.get_mutable("limit").is_err());
    Ok(())
}
