use clumsy_compute::ops::{
    EmptyConfig,
    OperationConfig,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::capture::{
    self,
    ShapeRule,
    shapes::InputAxis,
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::operation::shape;
use clumsy_tensor::operation::{
    self as api,
    Forward,
    ForwardContext,
    Operation,
    TensorOperation,
    Vjp,
};
use clumsy_tensor::{
    DType,
    GradientSpec,
    OutputSpec,
    Result,
    Tensor,
    ValueSpec,
};
use std::{
    cell::Cell,
    rc::Rc,
};

struct NoBackward;
impl Vjp<1, 1> for NoBackward {}

struct DeclaredCopy {
    shape_calls: Rc<Cell<usize>>,
}
impl Operation for DeclaredCopy {
    const KEY: &'static str = "test.shape-rule.copy";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl OperationConfig for DeclaredCopy {
    type Config = EmptyConfig;
    type Error = core::convert::Infallible;
    fn config(&self) -> EmptyConfig {
        EmptyConfig {}
    }
    fn from_config(_: EmptyConfig) -> core::result::Result<Self, Self::Error> {
        Ok(Self {
            shape_calls: Rc::new(Cell::new(0)),
        })
    }
}
impl TensorOperation<1, 1> for DeclaredCopy {
    type Output = Tensor;
    type Backward = NoBackward;
    fn shape_rule(&self) -> ShapeRule {
        self.shape_calls.set(self.shape_calls.get() + 1);
        ShapeRule::Preserve { input: 0 }
    }
    fn resolve(&self, [input]: &[ValueSpec; 1], _: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        anyhow::ensure!(input.dtype == DType::F32, "this fixture requires F32");
        Ok([OutputSpec {
            value: ValueSpec::dense::<f32>(&input.layout.dims().collect::<Vec<_>>(), input.owner.clone())?,
            cotangent: None,
        }])
    }
    async fn forward(self, [input]: &[Tensor; 1], context: ForwardContext<'_>) -> Result<Forward<Tensor, NoBackward>> {
        context.finish(input.copy().await?, |_| Ok(NoBackward))
    }
}

// Same numerical implementation, deliberately retaining TensorOperation's
// default shape rule instead of inheriting the wrapped operation's declaration.
struct OpaqueCopy(DeclaredCopy);
impl Operation for OpaqueCopy {
    const KEY: &'static str = "test.shape-rule.opaque-copy";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl OperationConfig for OpaqueCopy {
    type Config = EmptyConfig;
    type Error = core::convert::Infallible;
    fn config(&self) -> EmptyConfig {
        EmptyConfig {}
    }
    fn from_config(config: EmptyConfig) -> core::result::Result<Self, Self::Error> {
        Ok(Self(DeclaredCopy::from_config(config)?))
    }
}
impl TensorOperation<1, 1> for OpaqueCopy {
    type Output = Tensor;
    type Backward = NoBackward;
    fn resolve(&self, inputs: &[ValueSpec; 1], gradients: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        self.0.resolve(inputs, gradients)
    }
    async fn forward(self, inputs: &[Tensor; 1], context: ForwardContext<'_>) -> Result<Forward<Tensor, NoBackward>> {
        self.0.forward(inputs, context).await
    }
}

fn token_axis() -> InputAxis {
    InputAxis {
        input: "activation".into(),
        axis: 0,
        name: "tokens".into(),
    }
}

#[clumsy_compute_macros::test]
async fn custom_rule_runs_only_during_capture_and_propagates_input_axis() -> Result<()> {
    let input = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[2, 3])?;
    let calls = Rc::new(Cell::new(0));
    let ordinary = api::invoke(
        DeclaredCopy {
            shape_calls: calls.clone(),
        },
        core::array::from_ref(&input),
    )
    .await?;
    assert_eq!(ordinary.as_slice::<f32>()?, [1., 2., 3., 4., 5., 6.]);
    assert_eq!(calls.get(), 0, "ordinary execution constructed shape metadata");

    let captured = capture::with_capture(async {
        capture::input("activation", &input)?;
        api::invoke(
            DeclaredCopy {
                shape_calls: calls.clone(),
            },
            core::array::from_ref(&input),
        )
        .await
    })
    .await?;
    assert_eq!(calls.get(), 1);
    assert_eq!(captured.trace.nodes.len(), 1);
    assert!(matches!(
        captured.trace.nodes[0].operation.shape,
        ShapeRule::Preserve { input: 0 }
    ));
    let output = captured.trace.outputs[0].value;
    let analysis = captured.trace.infer_shapes(&[token_axis()])?;
    assert!(analysis.value(output)?.shape.iter().any(|dim| dim.depends_on("tokens")));
    let specialized = analysis.specialize(&[("tokens", 5)])?;
    assert_eq!(specialized.value(output)?.shape, [5, 3]);
    assert_eq!(calls.get(), 1, "metadata analysis reinvoked the operation callback");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn undeclared_custom_rule_stays_opaque_despite_matching_observed_shapes() -> Result<()> {
    let input = Tensor::from_slice(&[1f32; 6], &[2, 3])?;
    let calls = Rc::new(Cell::new(0));
    let captured = capture::with_capture(async {
        capture::input("activation", &input)?;
        api::invoke(
            OpaqueCopy(DeclaredCopy {
                shape_calls: calls.clone(),
            }),
            core::array::from_ref(&input),
        )
        .await
    })
    .await?;
    assert_eq!(calls.get(), 0);
    assert_eq!(captured.trace.nodes.len(), 1);
    assert!(matches!(captured.trace.nodes[0].operation.shape, ShapeRule::Opaque));
    let output = captured.trace.outputs[0].value;
    let analysis = captured.trace.infer_shapes(&[token_axis()])?;
    let specialized = analysis.specialize(&[("tokens", 5)])?;
    assert!(
        specialized.value(output).is_err(),
        "opaque output became a reusable shape relation"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shape_reference_is_separate_from_numerical_inputs_and_gradients() -> Result<()> {
    let input = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[6])?.with_grad()?;
    let reference = Tensor::from_slice(&[99f32; 6], &[3, 2])?.with_grad()?;
    let captured = capture::with_capture(async {
        capture::input("values", &input)?;
        capture::input("reference", &reference)?;
        shape::reshape_like(&input, &reference)
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    let node = &captured.trace.nodes[0];
    assert_eq!(node.inputs, [captured.trace.inputs[0].value]);
    assert_eq!(node.shape_inputs, [captured.trace.inputs[1].value]);
    assert!(captured.trace.state.is_empty());
    assert!(captured.unnamed_state.is_empty());
    assert_eq!(captured.output.shape(), [3, 2]);
    assert_eq!(captured.output.as_slice::<f32>()?, [1., 2., 3., 4., 5., 6.]);
    let gradients = backward(&captured.output, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&input)?.unwrap().as_slice::<f32>()?, [1.; 6]);
    assert!(gradients.get(&reference)?.is_none());

    let captured = capture::with_capture(async {
        capture::input("values", &input)?;
        capture::input("reference", &reference)?;
        shape::unflatten_like(&input, -1, &reference, 0, -1)
    })
    .await?;
    assert_eq!(captured.output.shape(), [3, 2]);
    let node = &captured.trace.nodes[0];
    assert_eq!(node.inputs, [captured.trace.inputs[0].value]);
    assert_eq!(node.shape_inputs, [captured.trace.inputs[1].value]);
    assert!(shape::unflatten_like(&input, 0, &reference, 0, 0).is_err());

    let source = Tensor::from_slice(&[2f32, 3.], &[2])?.with_grad()?;
    let expanded = shape::broadcast_like(&source, &reference)?;
    let gradients = backward(&expanded, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&source)?.unwrap().as_slice::<f32>()?, [3., 3.]);
    assert!(gradients.get(&reference)?.is_none());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn unregistered_shape_reference_requires_an_explicit_boundary() -> Result<()> {
    let input = Tensor::from_slice(&[1f32; 6], &[6])?;
    let reference = Tensor::from_slice(&[0f32; 6], &[3, 2])?;
    let error = capture::with_capture(async {
        capture::input("values", &input)?;
        shape::reshape_like(&input, &reference)
    })
    .await
    .expect_err("shape-only references must not be captured as external numerical state");
    assert!(
        error
            .to_string()
            .contains("shape-only reference requires an existing capture producer or explicit input/state boundary"),
        "{error:#}"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn global_and_empty_axis_reductions_capture_distinct_targets() -> Result<()> {
    let input = Tensor::from_slice(&[1f32; 6], &[2, 3])?;
    for (keepdim, target) in [(false, &[][..]), (true, &[1, 1][..])] {
        let captured = capture::with_capture(async {
            capture::input("activation", &input)?;
            input.sum(.., keepdim).await
        })
        .await?;
        let nodes = &captured.trace.nodes;
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].operation.kind, "clumsy.view.sum_to");
        assert_eq!(nodes[0].operation.config, serde_json::json!({"dims":target}));
    }
    let captured = capture::with_capture(async {
        capture::input("activation", &input)?;
        input.sum((), false).await
    })
    .await?;
    assert_eq!(
        captured.trace.nodes[0].operation.config,
        serde_json::json!({"dims":[2,3]})
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn skipped_literal_reduction_is_not_inferred_as_a_shape_identity() -> Result<()> {
    let input = Tensor::from_slice(&[1f32; 3], &[1, 3])?;
    let captured = capture::with_capture(async {
        capture::input("activation", &input)?;
        reduction::sum_to_shape(&input, [1, 3]).await
    })
    .await?;
    let analysis = captured.trace.infer_shapes(&[token_axis()])?;
    let specialized = analysis.specialize(&[("tokens", 4)])?;
    let output = captured.trace.outputs[0].value;
    assert!(
        specialized.value(output).is_err(),
        "a skipped literal reduction became a symbolic identity"
    );
    let actual = reduction::sum_to_shape(&Tensor::from_slice(&[1f32; 12], &[4, 3])?, [1, 3]).await?;
    assert_eq!(actual.shape(), [1, 3]);
    assert_eq!(actual.as_slice::<f32>()?, [4.; 3]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn softmax_retains_contiguous_singleton_strides_and_resets_offset() -> Result<()> {
    let backing = Tensor::from_slice(&[1f32; 64], &[64])?;
    let input = backing.view(clumsy_tensor::DynLayout::contiguous(&[1, 3, 4])?, 5)?;
    let captured = capture::with_capture(async {
        capture::input("activation", &input)?;
        input.permute([1, 0, 2])?.softmax(-1).await
    })
    .await?;
    let analysis = captured.trace.infer_shapes(&[InputAxis {
        input: "activation".into(),
        axis: 2,
        name: "width".into(),
    }])?;
    let specialized = analysis.specialize(&[("width", 7)])?;
    let derived = specialized.value(captured.trace.outputs[0].value)?;
    let actual = backing
        .view(clumsy_tensor::DynLayout::contiguous(&[1, 3, 7])?, 5)?
        .permute([1, 0, 2])?
        .softmax(-1)
        .await?;
    assert_eq!(derived.shape, actual.shape());
    assert_eq!(derived.strides, actual.layout().strides().collect::<Vec<_>>());
    assert_eq!(derived.strides, [7, 21, 1]);
    assert_eq!(derived.offset, 0);
    assert_eq!(actual.start_offset(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn skipped_mapped_reshape_is_not_inferred_as_a_shape_identity() -> Result<()> {
    let input = Tensor::from_slice(&[1f32; 6], &[1, 2, 3])?;
    let captured = capture::with_capture(async {
        capture::input("activation", &input)?;
        clumsy_tensor::vmap([&input], [Some(0)], [Some(0)], async |[value]| {
            Ok([value.reshape(&[2, 3]).await?])
        })
        .await
    })
    .await?;
    let analysis = captured.trace.infer_shapes(&[InputAxis {
        input: "activation".into(),
        axis: 1,
        name: "tokens".into(),
    }])?;
    let specialized = analysis.specialize(&[("tokens", 4)])?;
    assert!(
        specialized.value(captured.trace.outputs[0].value).is_err(),
        "a skipped mapped reshape became a symbolic identity"
    );
    let changed = Tensor::from_slice(&[1f32; 12], &[1, 4, 3])?;
    assert!(
        clumsy_tensor::vmap([&changed], [Some(0)], [Some(0)], async |[value]| {
            Ok([value.reshape(&[2, 3]).await?])
        })
        .await
        .is_err()
    );
    Ok(())
}
