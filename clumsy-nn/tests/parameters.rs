use clumsy_nn::*;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use std::{
    collections::BTreeMap,
    rc::Rc,
};

#[test]
fn full_rank_scopes_resolve_before_placement() -> Result<()> {
    let inventory: Vec<_> = (0..12)
        .flat_map(|layer| {
            [("proj.weight", vec![3, 4]), ("norm.weight", vec![4])].map(|(leaf, dims)| mesh::Parameter {
                name: format!("model.layers.{layer}.{leaf}").into(),
                dims: dims.into(),
                dtype: DType::BF16,
                policy: ParameterPolicy::default(),
            })
        })
        .collect();
    let aliases = BTreeMap::from([
        ("head.weight".into(), inventory[2].name.clone()),
        ("tied.table".into(), inventory[2].name.clone()),
    ]);
    let chosen = |selection: FullRank| -> Result<Vec<usize>> {
        let mut parameters = inventory.clone();
        selection.select(&mut parameters, &aliases)?;
        Ok(parameters
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.policy.enabled.then_some(i))
            .collect())
    };
    assert_eq!(
        chosen(FullRank {
            subtrees: ["model.layers".into()].into(),
            ..Default::default()
        })?,
        (0..24).collect::<Vec<_>>()
    );
    assert_eq!(
        chosen(FullRank {
            subtrees: (0..12)
                .step_by(2)
                .map(|i| format!("model.layers.{i}").into_boxed_str())
                .collect(),
            kinds: WeightKinds::Matrices,
            ..Default::default()
        })?,
        [0, 4, 8, 12, 16, 20]
    );
    assert_eq!(
        chosen(FullRank {
            subtrees: ["tied".into()].into(),
            kinds: WeightKinds::Matrices,
            ..Default::default()
        })?,
        [2]
    );
    assert_eq!(
        chosen(FullRank {
            subtrees: ["model.layers.1".into()].into(),
            matrices: ["head".into(), "model.layers.3.proj".into()].into(),
            ..Default::default()
        })?,
        [2, 3, 6]
    );
    assert!(chosen(FullRank::default()).is_err());
    let mut parameters = inventory;
    parameters[0].policy.enabled = false;
    for scope in [
        "model.layers.0.proj",
        "model.layers.2.norm",
        "model.layers.2.proj.weight",
        "typo",
    ] {
        let selection = FullRank {
            matrices: ["head".into(), scope.into()].into(),
            ..Default::default()
        };
        assert!(selection.select(&mut parameters, &aliases).is_err());
        assert!(parameters[1].policy.enabled);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn selections_share_canonical_names_but_keep_independent_options() -> Result<()> {
    let store = VarStore::new();
    for name in ["encoder.weight", "encoder.bias", "encoder2.weight"] {
        store.insert_parameter(name, TensorMut::full(1f32, &[2, 2], &Device::Cpu).await?)?;
    }
    store.insert_buffer("running", TensorMut::full(0f32, &[2], &Device::Cpu).await?)?;
    store.alias("tied", "encoder.weight")?;
    let policy = ParameterPolicy {
        geometry: ParameterGeometry::DenseMatrix,
        ..Default::default()
    };
    store.declare_parameter_policy("tied", policy.clone())?;
    let held = Held::new(&[4, 2], [(0, 0..2)])?;
    store.declare_held("encoder.weight", held.clone())?;
    assert!(store.declare_held("tied", Held::entire(&[2, 2])).is_err());
    assert!(
        store
            .declare_parameter_policy("encoder.weight", ParameterPolicy::default())
            .is_err()
    );
    let info = store.info();
    let again = store.info();
    assert!(Rc::ptr_eq(&info[0].name, &again[0].name));
    let selection = store.parameters();
    assert_eq!(selection.len(), 3);
    assert_eq!(selection.get("tied")?.name(), "encoder.weight");
    let mut local = selection.clone();
    local.exclude_prefix("encoder")?;
    assert_eq!(local.active_len(), 1);
    assert_eq!(selection.active_len(), 3);
    local.options_for("tied")?.enabled = true;
    local.options_for("tied")?.decay = Some(ParameterDecay::Disabled);
    assert_eq!(
        local.get("tied")?.resolved_policy().geometry,
        ParameterGeometry::DenseMatrix
    );
    assert_eq!(selection.get("tied")?.resolved_policy().decay, ParameterDecay::Inherit);
    assert_eq!(local.select_prefix("encoder")?.len(), 2);
    assert!(local.select_prefix("missing").is_err());
    assert!(local.select_names(&[]).is_err());
    assert!(local.select_names(&["tied", "encoder.weight"]).is_err());
    let before = local.active_len();
    assert!(local.exclude_names(&["encoder2.weight", "unknown"]).is_err());
    assert_eq!(local.active_len(), before);
    let (matrix, other) = selection.partition(|p| p.resolved_policy().geometry == ParameterGeometry::DenseMatrix)?;
    assert_eq!(matrix.len(), 1);
    assert_eq!(other.len(), 2);
    let mut merged = matrix.clone();
    merged.extend(other)?;
    assert_eq!(merged.len(), 3);
    assert!(merged.extend(matrix).is_err());
    assert_eq!(merged.len(), 3);
    store.get_mutable("encoder.weight")?.fill(7f32).await?;
    assert_eq!(selection.get("tied")?.variable().tensor().as_slice::<f32>()?, [7.; 4]);
    assert_eq!(store.named_parameter("tied")?.name(), "encoder.weight");
    assert!(store.named_parameter("running").is_err());
    let checkpoint = store.to_safetensors().await?;
    let loaded = VarStore::from_safetensors(&checkpoint, Device::Cpu, LoadMode::Inference).await?;
    assert_eq!(loaded.info(), store.info());
    assert_eq!(loaded.named_parameter("tied")?.policy(), policy);
    assert_eq!(loaded.named_parameter("tied")?.held(), Some(&held));
    assert_eq!(
        loaded.parameters().get("encoder.weight")?.variable().held(),
        Some(&held)
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn omitted_aliases_cannot_rebind_when_another_stores_selection_is_merged() -> Result<()> {
    let original = VarStore::new();
    let other = VarStore::new();
    for name in ["a", "b"] {
        original.insert_parameter(name, TensorMut::full(1f32, &[1], &Device::Cpu).await?)?;
    }
    original.insert_buffer("c", TensorMut::full(0f32, &[1], &Device::Cpu).await?)?;
    original.alias("tied", "b")?;
    original.alias("buffer_tied", "c")?;
    for name in ["b", "c"] {
        other.insert_parameter(name, TensorMut::full(2f32, &[1], &Device::Cpu).await?)?;
    }
    let parameters = original.parameters();
    for mut selected in [
        parameters.select_names(&["a"])?,
        parameters.select_prefix("a")?,
        parameters.select(|p| p.name() == "a")?,
        parameters.partition(|p| p.name() == "a")?.0,
    ] {
        assert!(selected.aliases().is_empty());
        selected.extend(other.parameters())?;
        assert!(selected.get("tied").is_err());
        assert!(selected.options_for("buffer_tied").is_err());
        assert!(selected.exclude_names(&["tied"]).is_err());
        assert_eq!(selected.active_len(), 3);
        assert!(selected.get("b")?.variable().tensor().shares_storage(&other.get("b")?));
    }
    let mut all = parameters;
    all.extend(other.parameters().select_names(&["c"])?)?;
    assert!(all.get("buffer_tied").is_err());
    assert_eq!(all.get("tied")?.name(), "b");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn duplicate_identity_and_conflicting_layer_policy_are_rejected() -> Result<()> {
    let a = VarStore::new();
    let b = VarStore::new();
    let value = TensorMut::full(1f32, &[2, 2], &Device::Cpu).await?;
    a.insert_parameter("x", value.clone())?;
    let shared = b.insert_parameter("y", value);
    assert!(
        shared.is_err(),
        "capture already rejects renaming a shared named header"
    );
    let c = VarStore::new();
    c.insert_parameter("x", TensorMut::full(2f32, &[2, 2], &Device::Cpu).await?)?;
    assert!(Parameters::from_vars([a.named_parameter("x")?, c.named_parameter("x")?]).is_err());
    let vb = VarBuilder::from_store(a.clone(), DType::F32, Device::Cpu);
    let matrix = ParameterPolicy {
        geometry: ParameterGeometry::DenseMatrix,
        ..Default::default()
    };
    vb.get(
        &[2, 2],
        "x",
        WeightOptions::Parameter {
            init: Init::Zeros,
            policy: Some(matrix.clone()),
        },
    )
    .await?;
    assert!(
        vb.get(
            &[2, 2],
            "x",
            WeightOptions::Parameter {
                init: Init::Zeros,
                policy: Some(ParameterPolicy::default())
            }
        )
        .await
        .is_err()
    );
    assert!(
        vb.get(
            &[4],
            "invalid",
            WeightOptions::Parameter {
                init: Init::Zeros,
                policy: Some(matrix)
            }
        )
        .await
        .is_err()
    );
    assert!(!a.contains("invalid")?);
    assert!(ParameterDecay::exact(f32::NAN).is_err());
    assert!(ParameterDecay::exact(-1f32).is_err());
    assert!(ParameterDecay::exact(f32::MAX)?.resolve(f32::MAX).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn builder_buffers_and_metadata_preserve_strictness_exact_values_and_borrows() -> Result<()> {
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu).pp("optimizer");
    let mut buffer = vb.get_buffer_mut(&[3], "first", Init::Zeros).await?;
    buffer.fill(2f32).await?;
    let same = vb.get_buffer_mut(&[3], "first", Init::Const(9f32.into())).await?;
    assert!(same.shares_storage(buffer.as_tensor()));
    assert_eq!(same.as_slice::<f32>()?, [2.; 3]);
    assert_eq!(store.parameters().len(), 0);
    assert!(
        VarBuilder::from_existing(store.clone(), DType::F32, Device::Cpu)
            .pp("optimizer")
            .get_buffer_mut(&[3], "missing", Init::Zeros)
            .await
            .is_err()
    );
    vb.set_metadata("step", &u64::MAX)?;
    assert_eq!(vb.clone().get_metadata::<u64>("step")?, Some(u64::MAX));
    assert!(vb.get_metadata::<String>("step").is_err());
    {
        let guard = store.get_metadata("optimizer.step").unwrap();
        let map = store.metadata();
        assert!(Rc::ptr_eq(&guard, &map["optimizer.step"]));
        assert!(vb.set_metadata("step", &0u64).is_err());
    }
    let bindings = BTreeMap::from([("step".into(), "elsewhere".into())]);
    vb.with_bindings(&bindings)?.set_metadata("step", &7u64)?;
    assert_eq!(vb.get_metadata::<u64>("step")?, Some(7));
    assert!(store.get_metadata("elsewhere").is_none());
    store.put_metadata("optimizer.bad", "[")?;
    assert!(vb.get_metadata::<u64>("bad").is_err());
    let readonly = VarBuilder::new(BTreeMap::<std::rc::Rc<str>, Tensor>::new(), DType::F32, Device::Cpu);
    assert!(readonly.get_buffer_mut(&[1], "first", Init::Zeros).await.is_err());
    assert!(readonly.set_metadata("step", &1u64).is_err());
    Ok(())
}

#[test]
fn metadata_serialization_and_deserialization_can_reenter_the_store() -> Result<()> {
    use serde::{
        Deserialize,
        Serialize,
    };
    struct Write(VarStore);
    impl Serialize for Write {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
            self.0
                .put_metadata("during_write", "ok")
                .map_err(serde::ser::Error::custom)?;
            u64::MAX.serialize(serializer)
        }
    }
    thread_local! { static REENTER: std::cell::RefCell<Option<VarStore>> = const { std::cell::RefCell::new(None) }; }
    struct Read(u64);
    impl<'de> Deserialize<'de> for Read {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
            let value = u64::deserialize(deserializer)?;
            REENTER
                .with(|slot| slot.borrow().as_ref().unwrap().put_metadata("during_read", "ok"))
                .map_err(serde::de::Error::custom)?;
            Ok(Self(value))
        }
    }
    let store = VarStore::new();
    let vb = VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu);
    vb.set_metadata("value", &Write(store.clone()))?;
    REENTER.with(|slot| *slot.borrow_mut() = Some(store.clone()));
    assert_eq!(vb.get_metadata::<Read>("value")?.unwrap().0, u64::MAX);
    REENTER.with(|slot| *slot.borrow_mut() = None);
    assert!(store.get_metadata("during_write").is_some());
    assert!(store.get_metadata("during_read").is_some());
    Ok(())
}

#[clumsy_compute_macros::test]
#[allow(clippy::await_holding_refcell_ref)] // The held metadata guard is the conflict whose rejection this test verifies.
async fn a_metadata_guard_blocks_restore_before_parameter_writes() -> Result<()> {
    let store = VarStore::new();
    store.insert_parameter("x", TensorMut::full(1f32, &[1], &Device::Cpu).await?)?;
    let bytes = store.to_safetensors().await?;
    store.get_mutable("x")?.fill(2f32).await?;
    let metadata = store.metadata();
    assert!(store.restore_safetensors(&bytes).await.is_err());
    assert_eq!(store.get("x")?.as_slice::<f32>()?, [2.]);
    drop(metadata);
    store.restore_safetensors(&bytes).await?;
    assert_eq!(store.get("x")?.as_slice::<f32>()?, [1.]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn selection_exclusion_keeps_autograd_identity_and_gradient_flow() -> Result<()> {
    let store = VarStore::for_training()?;
    let weight = store.insert_parameter("w", TensorMut::full(3f32, &[], &Device::Cpu).await?)?;
    let mut parameters = store.parameters();
    parameters.exclude_names(&["w"])?;
    assert_eq!(parameters.get("w")?.variable().tensor().id(), weight.id());
    assert!(weight.requires_grad());
    let x = Tensor::from_slice(&[2f32], &[])?.with_grad()?;
    let output = x.mul(&weight).await?.add(&x).await?;
    let gradients = backward(&output, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&x).unwrap().unwrap().as_slice::<f32>()?, [4.]);
    assert!(gradients.get(&weight).unwrap().is_some());
    Ok(())
}
