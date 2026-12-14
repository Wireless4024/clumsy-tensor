//! Real composite forwards retain profile scope and native input-axis identity.
use clumsy_nn::{
    capture,
    tuning::{
        AxisSweep,
        ModelProfile,
        WorkloadPartition,
    },
    *,
};
use clumsy_tensor::{
    capture::{
        ShapeRule,
        shapes::InputAxis,
    },
    tuning::{
        ProfileFamily,
        without_tuning,
    },
};
use clumsy_transformer::gated_mlp::MlpConfig;
use std::cell::Cell;

fn values(shape: &[usize]) -> Result<Tensor> {
    Tensor::from_slice(
        &(0..shape.iter().product())
            .map(|i| (i % 13) as f32 / 16.)
            .collect::<Vec<_>>(),
        shape,
    )
}
fn partition() -> WorkloadPartition {
    WorkloadPartition {
        phase: "prefill".into(),
        context: vec![("kv_context".into(), "0".into())],
    }
}

#[clumsy_compute_macros::test]
async fn actual_mlp_scopes_projections_and_direct_ops_without_flattening_batch() -> Result<()> {
    let profile = ModelProfile::new();
    let variables = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu).pp("mlp");
    let config = MlpConfig {
        hidden_size: 4.try_into().unwrap(),
        intermediate_size: 8.try_into().unwrap(),
        hidden_act: clumsy_nn::Activation::Silu,
    };
    let plain = config.clone().load(variables.clone()).await?;
    let model = config.load(variables.with_tuning_profile(&profile)).await?;
    for (shape, dynamic_axis, row_bindings) in [(vec![3, 4], 0, 3), (vec![3, 1, 4], 0, 0), (vec![2, 3, 4], 1, 0)] {
        let input = values(&shape)?;
        let captured = capture::with_capture(model.forward_single(&input)).await?;
        assert_eq!(
            captured.output.as_slice::<f32>()?,
            plain.forward_single(&input).await?.as_slice::<f32>()?
        );
        let sweep = AxisSweep::new(
            &captured.trace,
            &[InputAxis {
                input: "input".into(),
                axis: dynamic_axis,
                name: "tokens".into(),
            }],
            "tokens",
            1..=8,
            vec![1, 4],
        )?;
        let matmuls: Vec<_> = sweep
            .operations()
            .iter()
            .filter(|node| matches!(node.rule, ShapeRule::Matmul))
            .collect();
        assert_eq!(matmuls.len(), 3);
        assert!(matmuls.iter().all(|node| node.site.is_some() && node.is_affected()));
        assert!(
            sweep
                .operations()
                .iter()
                .any(|node| node.operation == "clumsy.math.silu" && node.site.is_some())
        );
        assert!(
            sweep
                .operations()
                .iter()
                .any(|node| node.operation == "clumsy.math.mul" && node.site.is_some())
        );
        let bound = sweep.bind(&profile, partition())?;
        assert_eq!(bound.row_bindings().len(), row_bindings);
        for &tokens in sweep.anchors() {
            let mut concrete = shape.clone();
            concrete[dynamic_axis] = tokens;
            let input = values(&concrete)?;
            let result = bound
                .scope_at(tokens, std::slice::from_ref(&input), || model.forward_single(&input))
                .await?;
            let expected = plain.forward_single(&input).await?;
            assert_eq!(result.as_slice::<f32>()?, expected.as_slice::<f32>()?);
            assert_eq!(result.layout().dims().collect::<Vec<_>>(), concrete);
        }
    }
    let report = profile.report();
    for suffix in ["gate_proj", "up_proj", "down_proj"] {
        let group = report
            .groups
            .iter()
            .find(|group| group.name == format!("mlp.{suffix}"))
            .unwrap();
        assert!(
            group
                .families
                .iter()
                .any(|family| family.family == ProfileFamily::Matmul && family.counts.unenrolled > 0)
        );
    }
    let composite = report.groups.iter().find(|group| group.name == "mlp").unwrap();
    for family in [ProfileFamily::Unary, ProfileFamily::Binary] {
        assert!(
            composite
                .families
                .iter()
                .any(|entry| entry.family == family && entry.counts.unenrolled > 0)
        );
    }
    assert!(
        report
            .groups
            .iter()
            .flat_map(|group| &group.families)
            .all(|entry| entry.counts.measured == 0)
    );

    let before: u64 = report
        .groups
        .iter()
        .flat_map(|group| &group.families)
        .map(|entry| entry.counts.unenrolled)
        .sum();
    let input = values(&[3, 4])?;
    without_tuning(|| model.forward_single(&input)).await?;
    let after: u64 = profile
        .report()
        .groups
        .iter()
        .flat_map(|group| &group.families)
        .map(|entry| entry.counts.unenrolled)
        .sum();
    assert_eq!(before, after, "explicit bypass must not update profile bookkeeping");
    Ok(())
}

struct FlattenLinear {
    projection: Linear,
    context: clumsy_nn::tuning::ProfileContext,
}
#[clumsy_nn::module]
impl ModuleImpl for FlattenLinear {
    fn tuning_context(&self) -> Option<&clumsy_nn::tuning::ProfileContext> {
        Some(&self.context)
    }
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], _train: bool) -> Result<Tensor> {
        self.projection.forward_single(&input.flatten(0, 1)?).await
    }
}

#[clumsy_compute_macros::test]
async fn native_declared_axis_binding_proves_scale_and_rejects_wrong_inputs_or_owner() -> Result<()> {
    let profile = ModelProfile::new();
    let variables = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu)
        .with_tuning_profile(&profile)
        .pp("projection");
    let model = FlattenLinear {
        projection: linear_b(4, 8, false, variables).await?,
        context: profile.context(),
    };
    let input = values(&[2, 3, 4])?;
    let captured = capture::with_capture(model.forward_single(&input)).await?;
    let sweep = AxisSweep::new(
        &captured.trace,
        &[InputAxis {
            input: "input".into(),
            axis: 1,
            name: "tokens".into(),
        }],
        "tokens",
        1..=8,
        vec![2, 4],
    )?;
    let bound = sweep.bind(&profile, partition())?;
    assert_eq!(bound.row_bindings().len(), 1);
    assert_eq!(bound.row_bindings()[0].scale, 2);
    assert!(sweep.bind(&ModelProfile::new(), partition()).is_err());
    let input = values(&[2, 4, 4])?;
    let output = bound
        .scope_at(4, std::slice::from_ref(&input), || model.forward_single(&input))
        .await?;
    assert_eq!(output.layout().dims().collect::<Vec<_>>(), [8, 8]);

    let called = Cell::new(false);
    let wrong = values(&[2, 5, 4])?;
    let result = bound
        .scope_at(4, std::slice::from_ref(&wrong), || async {
            called.set(true);
            model.forward_single(&wrong).await
        })
        .await;
    assert!(result.is_err());
    assert!(
        !called.get(),
        "root metadata must be checked before numerical execution"
    );
    let before: u64 = profile
        .report()
        .groups
        .iter()
        .flat_map(|group| &group.families)
        .map(|entry| entry.counts.unenrolled)
        .sum();
    let output = without_tuning(|| {
        bound.scope_at(99, std::slice::from_ref(&wrong), || async {
            called.set(true);
            model.forward_single(&wrong).await
        })
    })
    .await?;
    assert!(called.get());
    assert_eq!(output.layout().dims().collect::<Vec<_>>(), [10, 8]);
    let after: u64 = profile
        .report()
        .groups
        .iter()
        .flat_map(|group| &group.families)
        .map(|entry| entry.counts.unenrolled)
        .sum();
    assert_eq!(
        before, after,
        "bypassed profile wrappers must not record the unrelated input point"
    );
    Ok(())
}

#[test]
fn derived_builders_retain_numeric_contexts_and_root_restores_the_root() {
    let profile = ModelProfile::new();
    let variables = VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu).with_tuning_profile(&profile);
    let nested = variables.pp("layer").pp("projection");
    let direct = variables.pp("layer.projection");
    assert_eq!(
        nested.tuning_context().unwrap().site(),
        direct.tuning_context().unwrap().site()
    );
    assert_eq!(nested.root().tuning_context().unwrap().site(), profile.context().site());
}
