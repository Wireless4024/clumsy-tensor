use super::*;
use crate::operation::shape;
use crate::{
    DType,
    Tensor,
    capture::{
        self,
        Boundary,
        Description,
    },
};

fn info(shape: &[usize]) -> Result<ValueInfo> {
    let layout = DynLayout::contiguous(shape)?;
    Ok(ValueInfo {
        dtype: DType::F32,
        shape: shape.to_vec(),
        strides: layout.strides().collect(),
        offset: 0,
    })
}
fn boundary(trace: &mut Trace, name: &str, value: ValueInfo, state: bool) -> usize {
    let id = trace.values.len();
    trace.values.push(value);
    let boundary = Boundary {
        name: name.into(),
        value: id,
    };
    if state {
        trace.state.push(boundary);
    } else {
        trace.inputs.push(boundary);
    }
    id
}
fn node(trace: &mut Trace, rule: ShapeRule, inputs: &[usize], shape_inputs: &[usize], output: ValueInfo) -> usize {
    let id = trace.values.len();
    trace.values.push(output);
    trace.nodes.push(Node {
        name: format!("test.{}", trace.nodes.len()),
        operation: Description::new("test", 1, serde_json::json!({}), &[], &[]).with_shape_rule(rule),
        profile_site: None,
        inputs: inputs.to_vec(),
        shape_inputs: shape_inputs.to_vec(),
        outputs: vec![id],
        gradients: false,
    });
    id
}
fn axis(input: &str, axis: usize, name: &str) -> InputAxis {
    InputAxis {
        input: input.into(),
        axis,
        name: name.into(),
    }
}

#[test]
fn canonical_singleton_inputs_grow_and_state_keeps_its_original_layout() -> Result<()> {
    let mut trace = Trace::default();
    let x = boundary(&mut trace, "x", info(&[1, 1, 4])?, false);
    let mut weight = info(&[4, 8])?;
    weight.strides = vec![1, 4];
    weight.offset = 7;
    let weight = boundary(&mut trace, "weight", weight, true);
    let mm = node(&mut trace, ShapeRule::Matmul, &[x, weight], &[], info(&[1, 1, 8])?);
    let mut cast_info = info(&[1, 1, 8])?;
    cast_info.dtype = DType::F16;
    let cast = node(&mut trace, ShapeRule::Preserve { input: 0 }, &[mm], &[], cast_info);
    let analysis = trace.infer_shapes(&[axis("x", 0, "B"), axis("x", 1, "T")])?;
    assert!(analysis.value(mm)?.shape[0].depends_on("B"));
    assert!(!analysis.value(mm)?.shape[0].depends_on("T"));
    assert!(analysis.value(mm)?.shape[1].depends_on("T"));
    assert_eq!(analysis.symbols().collect::<Vec<_>>(), [("B", 1), ("T", 1)]);
    let specialized = analysis.specialize(&[("B", 3), ("T", 5)])?;
    assert_eq!(specialized.value(x)?.shape, [3, 5, 4]);
    assert_eq!(specialized.value(x)?.strides, [20, 4, 1]);
    assert_eq!(specialized.value(cast)?.shape, [3, 5, 8]);
    assert_eq!(specialized.value(cast)?.strides, [40, 8, 1]);
    assert_eq!(specialized.value(cast)?.dtype, DType::F16);
    assert_eq!(specialized.value(weight)?.shape, [4, 8]);
    assert_eq!(specialized.value(weight)?.strides, [1, 4]);
    assert_eq!(specialized.value(weight)?.offset, 7);
    assert_eq!(analysis.value(x)?.observed.shape, [1, 1, 4]);
    Ok(())
}

#[test]
fn noncanonical_dynamic_input_blocks_only_its_dependents() -> Result<()> {
    let mut trace = Trace::default();
    let mut unusual = info(&[1, 4])?;
    // Contiguous for this observed singleton, but not evidence that its outer
    // stride will become four after rebinding the singleton to a larger extent.
    unusual.strides[0] = 0;
    let x = boundary(&mut trace, "x", unusual, false);
    let y = boundary(&mut trace, "y", info(&[1, 4])?, false);
    let blocked = node(&mut trace, ShapeRule::Preserve { input: 0 }, &[x], &[], info(&[1, 4])?);
    let supported = node(&mut trace, ShapeRule::Alias, &[y], &[], info(&[1, 4])?);
    let analysis = trace.infer_shapes(&[axis("x", 0, "B"), axis("y", 0, "B")])?;
    let specialized = analysis.specialize(&[("B", 3)])?;
    assert_eq!(specialized.blocked_by(x)?, Some(ShapeBlocker::Input(x)));
    assert_eq!(specialized.blocked_by(blocked)?, Some(ShapeBlocker::Input(x)));
    assert!(
        specialized
            .value(blocked)
            .unwrap_err()
            .to_string()
            .contains("canonical row-major")
    );
    assert_eq!(specialized.value(supported)?.shape, [3, 4]);
    assert_eq!(specialized.value(supported)?.strides, [4, 1]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn structural_views_keep_products_shape_references_and_offsets() -> Result<()> {
    let backing = Tensor::from_slice(&[0f32; 32], &[32])?;
    let x = backing.view(DynLayout::contiguous(&[2, 3, 4])?, 5)?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        let flat = x.flatten(0, 1)?;
        let restored = shape::unflatten_like(&flat, 0, &x, 0, 1)?;
        let permuted = restored.permute([1, 0, 2])?;
        let reshaped = shape::reshape_like(&flat, &x)?;
        Ok([flat, restored, permuted, reshaped])
    })
    .await?;
    let trace = &captured.trace;
    let input = trace.inputs[0].value;
    let flat = trace.outputs[0].value;
    let restored = trace.outputs[1].value;
    let permuted = trace.outputs[2].value;
    let reshaped = trace.outputs[3].value;
    let unflatten = &trace.nodes[1];
    assert_eq!(unflatten.inputs, [flat]);
    assert_eq!(unflatten.shape_inputs, [input]);
    let analysis = trace.infer_shapes(&[axis("x", 0, "B"), axis("x", 1, "T")])?;
    assert!(analysis.value(flat)?.shape[0].depends_on("B"));
    assert!(analysis.value(flat)?.shape[0].depends_on("T"));
    let specialized = analysis.specialize(&[("B", 5), ("T", 7)])?;
    assert_eq!(specialized.value(flat)?.shape, [35, 4]);
    assert_eq!(specialized.value(flat)?.strides, [4, 1]);
    for id in [restored, reshaped] {
        assert_eq!(specialized.value(id)?.shape, [5, 7, 4]);
        assert_eq!(specialized.value(id)?.strides, [28, 4, 1]);
    }
    assert_eq!(specialized.value(permuted)?.shape, [7, 5, 4]);
    assert_eq!(specialized.value(permuted)?.strides, [4, 28, 1]);
    for id in [input, flat, restored, permuted, reshaped] {
        assert_eq!(specialized.value(id)?.offset, 5);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn broadcast_like_carries_reference_axes_without_numerical_dependency() -> Result<()> {
    let x = Tensor::from_slice(&[0f32; 4], &[1, 1, 4])?;
    let bias = Tensor::from_slice(&[1f32; 4], &[4])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        shape::broadcast_like(&bias, &x)
    })
    .await?;
    let trace = &captured.trace;
    assert_eq!(trace.nodes[0].inputs, [trace.state[0].value]);
    assert_eq!(trace.nodes[0].shape_inputs, [trace.inputs[0].value]);
    let analysis = trace.infer_shapes(&[axis("x", 0, "B"), axis("x", 1, "T")])?;
    let specialized = analysis.specialize(&[("B", 3), ("T", 7)])?;
    let output = specialized.value(trace.outputs[0].value)?;
    assert_eq!(output.shape, [3, 7, 4]);
    assert_eq!(output.strides, [0, 0, 1]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn squeeze_guards_both_removed_and_skipped_singletons() -> Result<()> {
    for batch in [1, 2] {
        let x = Tensor::from_slice(&vec![0f32; batch * 4], &[batch, 1, 4])?;
        let captured = capture::with_capture(async {
            capture::input("x", &x)?;
            Ok([x.squeeze(0)?, x.squeeze_all()?])
        })
        .await?;
        let analysis = captured.trace.infer_shapes(&[axis("x", 0, "B"), axis("x", 2, "K")])?;
        assert!(analysis.specialize(&[("B", if batch == 1 { 2 } else { 1 })]).is_err());
        assert!(analysis.specialize(&[("K", 1)]).is_err());
        let specialized = analysis.specialize(&[("B", if batch == 1 { 1 } else { 3 })])?;
        let squeezed = specialized.value(captured.trace.outputs[0].value)?;
        let all = specialized.value(captured.trace.outputs[1].value)?;
        assert_eq!(squeezed.shape, if batch == 1 { vec![1, 4] } else { vec![3, 1, 4] });
        assert_eq!(all.shape, if batch == 1 { vec![4] } else { vec![3, 4] });
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn skipped_squeeze_preserves_a_noncontiguous_alias() -> Result<()> {
    let x = Tensor::from_slice(&[0f32; 24], &[2, 3, 4])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        x.permute([1, 0, 2])?.squeeze(1)
    })
    .await?;
    let analysis = captured.trace.infer_shapes(&[axis("x", 0, "B")])?;
    assert!(analysis.specialize(&[("B", 1)]).is_err());
    let specialized = analysis.specialize(&[("B", 5)])?;
    let output = specialized.value(captured.trace.outputs[0].value)?;
    assert_eq!(output.shape, [3, 5, 4]);
    assert_eq!(output.strides, [4, 12, 1]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn contiguous_guards_both_alias_and_copy_decisions() -> Result<()> {
    for batch in [1, 2] {
        let x = Tensor::from_slice(&vec![0f32; batch * 12], &[batch, 3, 4])?;
        let captured = capture::with_capture(async {
            capture::input("x", &x)?;
            x.permute([1, 0, 2])?.contiguous().await
        })
        .await?;
        assert_eq!(captured.trace.nodes[1].operation.shape, ShapeRule::Contiguous);
        let analysis = captured.trace.infer_shapes(&[axis("x", 0, "B")])?;
        assert!(analysis.specialize(&[("B", if batch == 1 { 2 } else { 1 })]).is_err());
        let specialized = analysis.specialize(&[("B", if batch == 1 { 1 } else { 3 })])?;
        let output = specialized.value(captured.trace.outputs[0].value)?;
        if batch == 1 {
            assert_eq!(output.shape, [3, 1, 4]);
            assert_eq!(output.strides, [4, 12, 1]);
        } else {
            assert_eq!(output.shape, [3, 3, 4]);
            assert_eq!(output.strides, [12, 4, 1]);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn structural_reshape_rechecks_contiguity_after_singleton_growth() -> Result<()> {
    let x = Tensor::from_slice(&[0f32; 12], &[1, 3, 4])?;
    let captured = capture::with_capture(async {
        capture::input("x", &x)?;
        x.permute([1, 0, 2])?.unsqueeze(0)
    })
    .await?;
    let analysis = captured.trace.infer_shapes(&[axis("x", 0, "B")])?;
    assert_eq!(
        analysis.specialize(&[])?.value(captured.trace.outputs[0].value)?.shape,
        [1, 3, 1, 4]
    );
    assert!(
        analysis
            .specialize(&[("B", 2)])
            .unwrap_err()
            .to_string()
            .contains("contiguity")
    );
    Ok(())
}

#[test]
fn equal_observed_sizes_do_not_establish_broadcast_provenance() -> Result<()> {
    let mut trace = Trace::default();
    let x = boundary(&mut trace, "x", info(&[2, 4])?, false);
    let y = boundary(&mut trace, "y", info(&[2, 4])?, false);
    let output = node(&mut trace, ShapeRule::Elementwise, &[x, y], &[], info(&[2, 4])?);
    let axes = [axis("x", 0, "B"), axis("y", 0, "T")];
    let analysis = trace.infer_shapes(&axes)?;
    let specialized = analysis.specialize(&[("B", 3), ("T", 5)])?;
    assert_eq!(specialized.blocked_by(output)?, Some(ShapeBlocker::Node(0)));
    assert!(specialized.value(output).is_err());
    assert_eq!(specialized.value(x)?.shape, [3, 4]);
    assert_eq!(specialized.value(y)?.shape, [5, 4]);

    // The stronger checked same-shape API explicitly contributes equality.
    trace.nodes[0].operation.shape = ShapeRule::SameShape;
    let checked = trace.infer_shapes(&axes)?;
    assert_eq!(checked.specialize(&[("B", 3), ("T", 3)])?.value(output)?.shape, [3, 4]);
    assert!(checked.specialize(&[("B", 3), ("T", 5)]).is_err());

    // Declaring the same input symbol is also an explicit relationship.
    trace.nodes[0].operation.shape = ShapeRule::Elementwise;
    let shared = trace.infer_shapes(&[axis("x", 0, "B"), axis("y", 0, "B")])?;
    assert_eq!(shared.specialize(&[("B", 7)])?.value(output)?.shape, [7, 4]);
    Ok(())
}

#[test]
fn opaque_and_literal_targets_block_dependencies_without_poisoning_other_branches() -> Result<()> {
    let mut trace = Trace::default();
    let x = boundary(&mut trace, "x", info(&[2, 3])?, false);
    let bias = boundary(&mut trace, "bias", info(&[3])?, true);
    let flat = boundary(&mut trace, "flat", info(&[6])?, true);
    let opaque = node(&mut trace, ShapeRule::Opaque, &[x], &[], info(&[2, 3])?);
    let suffix = node(
        &mut trace,
        ShapeRule::Preserve { input: 0 },
        &[opaque],
        &[],
        info(&[2, 3])?,
    );
    let supported = node(&mut trace, ShapeRule::Preserve { input: 0 }, &[x], &[], info(&[2, 3])?);
    let mut broadcast = info(&[2, 3])?;
    broadcast.strides = vec![0, 1];
    let literal = node(&mut trace, ShapeRule::BroadcastLiteral, &[bias], &[], broadcast);
    let literal_reshape = node(&mut trace, ShapeRule::ReshapeLiteral, &[bias], &[], info(&[1, 3])?);
    let shape_only = node(
        &mut trace,
        ShapeRule::ReshapeLike { reference: 0 },
        &[flat],
        &[opaque],
        info(&[2, 3])?,
    );
    let analysis = trace.infer_shapes(&[axis("x", 0, "B")])?;
    let specialized = analysis.specialize(&[("B", 7)])?;
    for value in [opaque, suffix, shape_only] {
        assert_eq!(specialized.blocked_by(value)?, Some(ShapeBlocker::Node(0)));
        assert!(specialized.value(value).is_err());
    }
    assert_eq!(specialized.blocked_by(literal)?, Some(ShapeBlocker::Node(3)));
    assert_eq!(specialized.blocked_by(literal_reshape)?, Some(ShapeBlocker::Node(4)));
    assert_eq!(specialized.value(supported)?.shape, [7, 3]);
    // No declared dimensions can vary in the symbol-free analysis.
    let fixed = trace.infer_shapes(&[])?.specialize(&[])?;
    assert_eq!(fixed.value(literal)?.shape, [2, 3]);
    assert_eq!(fixed.value(literal_reshape)?.shape, [1, 3]);
    assert!(fixed.value(opaque).is_err());
    Ok(())
}

#[test]
fn an_unsupported_rule_does_not_leave_partial_guards_on_supported_inputs() -> Result<()> {
    let mut trace = Trace::default();
    let x = boundary(&mut trace, "x", info(&[2, 3])?, false);
    let reference = boundary(&mut trace, "reference", info(&[2, 3])?, false);
    let output = node(
        &mut trace,
        ShapeRule::BroadcastLike { reference: 0 },
        &[x],
        &[reference],
        info(&[2, 3])?,
    );
    // Axis zero is structurally shared, but axis one is only numerically equal.
    let analysis = trace.infer_shapes(&[axis("x", 0, "B"), axis("reference", 0, "B"), axis("reference", 1, "K")])?;
    let specialized = analysis.specialize(&[("B", 1), ("K", 5)])?;
    assert_eq!(specialized.blocked_by(output)?, Some(ShapeBlocker::Node(0)));
    assert_eq!(specialized.value(x)?.shape, [1, 3]);
    assert_eq!(specialized.value(reference)?.shape, [1, 5]);
    Ok(())
}

#[test]
fn normalization_and_matmul_constrain_weight_contracted_dimensions() -> Result<()> {
    let mut trace = Trace::default();
    let x = boundary(&mut trace, "x", info(&[2, 4])?, false);
    let scale = boundary(&mut trace, "scale", info(&[4])?, true);
    let weight = boundary(&mut trace, "weight", info(&[4, 3])?, true);
    let norm = node(&mut trace, ShapeRule::Normalize, &[x, scale], &[], info(&[2, 4])?);
    let output = node(&mut trace, ShapeRule::Matmul, &[norm, weight], &[], info(&[2, 3])?);
    let analysis = trace.infer_shapes(&[axis("x", 0, "B"), axis("x", 1, "K")])?;
    assert_eq!(analysis.specialize(&[("B", 7)])?.value(output)?.shape, [7, 3]);
    assert!(analysis.specialize(&[("K", 5)]).is_err());
    Ok(())
}

#[test]
fn products_are_structural_and_overflow_is_checked_without_allocating_tensors() -> Result<()> {
    let b = DimExpr::Symbol("B".into());
    let t = DimExpr::Symbol("T".into());
    let product = DimExpr::product([b.clone(), DimExpr::product([DimExpr::Constant(4), t.clone()])?])?;
    assert_eq!(product, DimExpr::product([t, b, DimExpr::Constant(4)])?);
    assert_eq!(
        DimExpr::product([
            DimExpr::Constant(usize::MAX),
            DimExpr::Constant(2),
            DimExpr::Constant(0)
        ])?,
        DimExpr::Constant(0)
    );
    let mut trace = Trace::default();
    boundary(&mut trace, "x", info(&[1, 4])?, false);
    let analysis = trace.infer_shapes(&[axis("x", 0, "B")])?;
    assert!(analysis.specialize(&[("B", usize::MAX)]).is_err());
    Ok(())
}

#[test]
fn empty_layout_specialization_respects_native_zero_stride_decisions() -> Result<()> {
    for observed in [0, 2] {
        let mut trace = Trace::default();
        let x = boundary(&mut trace, "x", info(&[observed, 4])?, false);
        let analysis = trace.infer_shapes(&[axis("x", 0, "B")])?;
        assert!(
            analysis
                .specialize(&[("B", if observed == 0 { 2 } else { 0 })])
                .is_err()
        );
        assert_eq!(
            analysis.specialize(&[])?.value(x)?.strides,
            if observed == 0 { vec![0, 0] } else { vec![4, 1] }
        );
    }
    let mut trace = Trace::default();
    let x = boundary(&mut trace, "x", info(&[2, 0, 3])?, false);
    let analysis = trace.infer_shapes(&[axis("x", 0, "B")])?;
    let specialized = analysis.specialize(&[("B", 7)])?;
    assert_eq!(specialized.value(x)?.shape, [7, 0, 3]);
    assert_eq!(specialized.value(x)?.strides, [0, 0, 0]);
    Ok(())
}

#[test]
fn native_rules_must_match_the_captured_metadata() -> Result<()> {
    let mut trace = Trace::default();
    let mut source = info(&[2, 3])?;
    source.offset = 7;
    let x = boundary(&mut trace, "x", source, false);
    let wrong = node(&mut trace, ShapeRule::Preserve { input: 0 }, &[x], &[], info(&[2, 4])?);
    let error = trace.infer_shapes(&[axis("x", 0, "B")]).unwrap_err();
    assert!(error.to_string().contains("metadata mismatch"));
    trace.nodes[0].operation.shape = ShapeRule::Alias;
    trace.values[wrong] = info(&[2, 3])?;
    assert!(
        trace
            .infer_shapes(&[])
            .unwrap_err()
            .to_string()
            .contains("metadata mismatch")
    );
    Ok(())
}

#[test]
fn declarations_bindings_and_graph_dependencies_are_validated() -> Result<()> {
    let mut trace = Trace::default();
    let x = boundary(&mut trace, "x", info(&[2, 3])?, false);
    boundary(&mut trace, "y", info(&[3, 3])?, false);
    assert!(trace.infer_shapes(&[axis("missing", 0, "B")]).is_err());
    assert!(trace.infer_shapes(&[axis("x", 2, "B")]).is_err());
    assert!(trace.infer_shapes(&[axis("x", 0, "B"), axis("x", 0, "T")]).is_err());
    assert!(trace.infer_shapes(&[axis("x", 0, "B"), axis("y", 0, "B")]).is_err());
    let analysis = trace.infer_shapes(&[axis("x", 0, "B")])?;
    assert!(analysis.specialize(&[("unknown", 2)]).is_err());
    assert!(analysis.specialize(&[("B", 2), ("B", 3)]).is_err());
    assert!(analysis.value(usize::MAX).is_err());
    let output = node(&mut trace, ShapeRule::Alias, &[x], &[], info(&[2, 3])?);
    trace.nodes[0].inputs = vec![output];
    assert!(
        trace
            .infer_shapes(&[])
            .unwrap_err()
            .to_string()
            .contains("earlier boundary or producer")
    );
    Ok(())
}
