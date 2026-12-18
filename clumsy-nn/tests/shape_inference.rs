//! Axis inference follows the same native operations as a real residual MLP.
use clumsy_nn::{
    capture,
    *,
};
use clumsy_tensor::capture::shapes::InputAxis;

struct ResidualMlp {
    norm: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl ResidualMlp {
    async fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm: rms_norm(4, 1e-5, vb.pp("norm")).await?,
            gate: linear_b(4, 8, true, vb.pp("gate")).await?,
            up: linear_b(4, 8, true, vb.pp("up")).await?,
            down: linear_b(8, 4, true, vb.pp("down")).await?,
        })
    }
}
impl ModuleImpl for ResidualMlp {
    type Parameters = [Tensor; 1];
    type Output = Tensor;
    fn parameter_names() -> &'static [&'static str] {
        &["activations"]
    }
    fn output_names() -> &'static [&'static str] {
        &["residual"]
    }
    async fn forward_impl_t(&self, [input]: &Self::Parameters, _train: bool) -> Result<Tensor> {
        let normalized = self.norm.forward_single(input).await?;
        let gate = self
            .gate
            .forward_single(&normalized)
            .await?
            .apply(clumsy_compute::ops::Silu::default())
            .await?;
        let up = self.up.forward_single(&normalized).await?;
        self.down
            .forward_single(&gate.mul(&up).await?)
            .await?
            .add_same_shape(input)
            .await
    }
}
fn activations(shape: &[usize]) -> Result<Tensor> {
    let count = shape.iter().product();
    Tensor::from_slice(&(0..count).map(|i| (i % 11) as f32 / 10.).collect::<Vec<_>>(), shape)
}
fn axis(axis: usize, name: &str) -> InputAxis {
    InputAxis {
        input: "activations".into(),
        axis,
        name: name.into(),
    }
}

#[clumsy_compute_macros::test]
async fn residual_mlp_infers_every_intermediate_across_token_and_batch_axes() -> Result<()> {
    let store = VarStore::new();
    let model = ResidualMlp::new(VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu)).await?;
    let input = activations(&[1, 1, 4])?;
    let captured = capture::with_capture(model.forward_single(&input)).await?;
    let inferred = captured.trace.infer_shapes(&[axis(0, "batch"), axis(1, "tokens")])?;
    let output = captured.trace.outputs[0].value;
    let shape = &inferred.value(output)?.shape;
    assert!(shape[0].depends_on("batch"));
    assert!(!shape[0].depends_on("tokens"));
    assert!(shape[1].depends_on("tokens"));
    assert!(!shape[1].depends_on("batch"));
    assert!(!shape[2].depends_on("tokens"));
    assert_eq!(
        captured
            .trace
            .nodes
            .iter()
            .filter(|node| node.operation.kind == "clumsy.nn.matmul")
            .count(),
        3
    );
    assert!(
        captured
            .trace
            .nodes
            .iter()
            .any(|node| node.operation.kind == "clumsy.function.rms_norm")
    );
    for state in &captured.trace.state {
        assert!(
            inferred
                .value(state.value)?
                .shape
                .iter()
                .all(|dim| !dim.depends_on("tokens"))
        );
    }

    for (batch, tokens) in [(1, 1), (2, 3), (4, 1), (1, 7)] {
        let specialized = inferred.specialize(&[("batch", batch), ("tokens", tokens)])?;
        let actual = capture::with_capture(model.forward_single(&activations(&[batch, tokens, 4])?)).await?;
        assert_eq!(actual.trace.nodes.len(), captured.trace.nodes.len());
        assert_eq!(actual.trace.values.len(), captured.trace.values.len());
        for (expected, observed) in captured.trace.nodes.iter().zip(&actual.trace.nodes) {
            assert_eq!(expected.operation.kind, observed.operation.kind);
            assert_eq!(expected.inputs, observed.inputs);
            assert_eq!(expected.outputs, observed.outputs);
        }
        for (id, observed) in actual.trace.values.iter().enumerate() {
            let derived = specialized.value(id)?;
            assert_eq!(derived.dtype, observed.dtype, "value {id}");
            assert_eq!(derived.shape, observed.shape, "value {id}");
            assert_eq!(derived.strides, observed.strides, "value {id}");
            assert_eq!(derived.offset, observed.offset, "value {id}");
        }
    }

    // Geometry constraints remain effective even if the caller declares a
    // weight-contracted activation dimension as dynamic.
    let features = captured.trace.infer_shapes(&[axis(2, "features")])?;
    assert!(features.specialize(&[("features", 5)]).is_err());

    // Symbolic metadata does not silently relax the serialized observed recipe.
    let expected = captured.output.as_slice::<f32>()?.to_vec();
    let replay = captured
        .into_model(store, Device::Cpu, &ModuleRegistry::with_builtins()?, Rng::new(0))
        .await?;
    assert_eq!(replay.forward(&[input]).await?[0].as_slice::<f32>()?, expected);
    assert!(replay.forward(&[activations(&[2, 3, 4])?]).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn linear_rows_remain_distinct_from_leading_batch_dimensions() -> Result<()> {
    let layer = linear_b(
        4,
        3,
        false,
        VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu),
    )
    .await?;
    for (shape, dynamic_axis) in [(vec![2, 4], 0), (vec![2, 1, 4], 0), (vec![2, 3, 4], 1)] {
        let captured = capture::with_capture(layer.forward_single(&activations(&shape)?)).await?;
        let inferred = captured.trace.infer_shapes(&[InputAxis {
            input: "input".into(),
            axis: dynamic_axis,
            name: "tokens".into(),
        }])?;
        let matmul = captured
            .trace
            .nodes
            .iter()
            .find(|node| node.operation.kind == "clumsy.nn.matmul")
            .unwrap();
        let lhs = &inferred.value(matmul.inputs[0])?.shape;
        assert_eq!(lhs.len(), shape.len());
        assert_eq!(lhs[lhs.len() - 2].depends_on("tokens"), dynamic_axis == shape.len() - 2);
        let specialized = inferred.specialize(&[("tokens", 7)])?;
        let mut expected = shape;
        expected[dynamic_axis] = 7;
        *expected.last_mut().unwrap() = 3;
        assert_eq!(specialized.value(captured.trace.outputs[0].value)?.shape, expected);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn inference_retains_source_layout_before_anonymous_snapshot_canonicalization() -> Result<()> {
    let weight = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[3, 2])?.transpose(-2, -1)?;
    let input = activations(&[1, 2])?;
    let captured = capture::with_capture(async {
        capture::input("activations", &input)?;
        input.matmul(&weight, None).await
    })
    .await?;
    let state = &captured.trace.state[0];
    assert_eq!(captured.trace.values[state.value].strides, [1, 2]);
    let recipe: GraphConfig = serde_json::from_value(captured.spec.root.config.clone())?;
    assert_eq!(recipe.state[0].strides.as_deref(), Some([3, 1].as_slice()));
    let inferred = captured.trace.infer_shapes(&[axis(0, "tokens")])?;
    let specialized = inferred.specialize(&[("tokens", 7)])?;
    assert_eq!(specialized.value(state.value)?.strides, [1, 2]);
    assert_eq!(specialized.value(captured.trace.outputs[0].value)?.shape, [7, 3]);
    Ok(())
}
