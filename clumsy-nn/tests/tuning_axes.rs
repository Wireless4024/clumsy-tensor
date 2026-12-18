//! Workload planning follows declared native dimensions, including consumed axes.
use clumsy_nn::{
    capture,
    tuning::AxisSweep,
    *,
};
use clumsy_tensor::capture::{
    ShapeRule,
    shapes::InputAxis,
};
use clumsy_tensor::operation::shape;

fn axis(input: &str, axis: usize, name: &str) -> InputAxis {
    InputAxis {
        input: input.into(),
        axis,
        name: name.into(),
    }
}

#[clumsy_compute_macros::test]
async fn sweep_includes_contracted_inputs_even_when_output_is_fixed() -> Result<()> {
    let lhs = Tensor::from_slice(&[1f32, 2.], &[1, 2])?;
    let rhs = Tensor::from_slice(&[3f32, 4.], &[2, 1])?;
    let captured = capture::with_capture(async {
        capture::input("lhs", &lhs)?;
        capture::input("rhs", &rhs)?;
        lhs.matmul(&rhs, None).await
    })
    .await?;
    let sweep = AxisSweep::new(
        &captured.trace,
        &[axis("lhs", 1, "features"), axis("rhs", 0, "features")],
        "features",
        1..=16,
        vec![2, 8],
    )?;
    let operation = sweep
        .operations()
        .iter()
        .find(|node| matches!(node.rule, ShapeRule::Matmul))
        .unwrap();
    assert!(operation.is_affected() && operation.is_proven());
    assert_eq!(operation.inputs[0].dimensions, [1]);
    assert_eq!(operation.inputs[1].dimensions, [0]);
    assert!(operation.outputs.is_empty());
    let point = sweep.specialize(8)?;
    assert_eq!(point.value(captured.trace.inputs[0].value)?.shape, [1, 8]);
    assert_eq!(point.value(captured.trace.outputs[0].value)?.shape, [1, 1]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn sweep_keeps_shape_only_dependencies_and_fixed_coincident_extents_separate() -> Result<()> {
    let dynamic = Tensor::from_slice(&[1f32; 6], &[2, 3])?;
    let fixed = Tensor::from_slice(&[2f32; 6], &[2, 3])?;
    let row = Tensor::from_slice(&[3f32; 3], &[1, 3])?;
    let captured = capture::with_capture(async {
        capture::input("dynamic", &dynamic)?;
        capture::input("fixed", &fixed)?;
        capture::input("row", &row)?;
        let independent = fixed.neg().await?;
        let expanded = shape::broadcast_like(&row, &dynamic)?;
        Ok([independent, expanded])
    })
    .await?;
    let sweep = AxisSweep::new(
        &captured.trace,
        &[axis("dynamic", 0, "tokens")],
        "tokens",
        2..=8,
        vec![2, 4],
    )?;
    let fixed = sweep
        .operations()
        .iter()
        .find(|node| {
            captured.trace.nodes[node.node]
                .outputs
                .contains(&captured.trace.outputs[0].value)
        })
        .unwrap();
    assert!(fixed.is_proven() && !fixed.is_affected());
    let expanded = sweep
        .operations()
        .iter()
        .find(|node| matches!(node.rule, ShapeRule::BroadcastLike { .. }))
        .unwrap();
    assert!(expanded.inputs.is_empty());
    assert_eq!(expanded.shape_inputs[0].dimensions, [0]);
    assert_eq!(expanded.outputs[0].dimensions, [0]);
    let point = sweep.specialize(4)?;
    assert_eq!(point.value(captured.trace.outputs[0].value)?.shape, [2, 3]);
    assert_eq!(point.value(captured.trace.outputs[1].value)?.shape, [4, 3]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn sweep_reports_blocked_branches_without_classifying_them_as_fixed() -> Result<()> {
    let input = Tensor::from_slice(&[1f32; 6], &[2, 3])?;
    let captured = capture::with_capture(async {
        capture::input("input", &input)?;
        Ok([input.reshape(&[2, 3])?, input.neg().await?])
    })
    .await?;
    let sweep = AxisSweep::new(
        &captured.trace,
        &[axis("input", 0, "tokens")],
        "tokens",
        1..=8,
        vec![2, 4],
    )?;
    let blocked = sweep
        .operations()
        .iter()
        .find(|node| matches!(node.rule, ShapeRule::ReshapeLiteral))
        .unwrap();
    assert!(!blocked.is_proven());
    assert!(!blocked.blocked.is_empty());
    let point = sweep.specialize(4)?;
    assert!(point.value(captured.trace.outputs[0].value).is_err());
    assert_eq!(point.value(captured.trace.outputs[1].value)?.shape, [4, 3]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn sweep_checks_anchors_and_later_points_against_native_layout_decisions() -> Result<()> {
    let input = Tensor::from_slice(&[1f32; 3], &[1, 3])?;
    let captured = capture::with_capture(async {
        capture::input("input", &input)?;
        input.squeeze(0)
    })
    .await?;
    let declarations = [axis("input", 0, "tokens")];
    assert!(AxisSweep::new(&captured.trace, &declarations, "tokens", 1..=8, vec![1, 4]).is_err());
    let sweep = AxisSweep::new(&captured.trace, &declarations, "tokens", 1..=8, vec![1])?;
    assert!(sweep.specialize(4).is_err());
    assert!(sweep.specialize(9).is_err());
    assert!(AxisSweep::new(&captured.trace, &declarations, "other", 1..=8, vec![1]).is_err());
    assert!(AxisSweep::new(&captured.trace, &declarations, "tokens", 1..=8, vec![1, 1]).is_err());
    assert!(AxisSweep::new(&captured.trace, &declarations, "tokens", 0..=8, vec![1]).is_err());
    Ok(())
}
