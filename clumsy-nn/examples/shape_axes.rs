//! Declare an activation axis once, then infer a residual MLP's intermediate shapes.
use clumsy_nn::{
    capture,
    *,
};
use clumsy_tensor::capture::shapes::InputAxis;

struct Mlp {
    norm: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Mlp {
    async fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm: rms_norm(4, 1e-5, vb.pp("norm")).await?,
            gate: linear_b(4, 8, false, vb.pp("gate")).await?,
            up: linear_b(4, 8, false, vb.pp("up")).await?,
            down: linear_b(8, 4, false, vb.pp("down")).await?,
        })
    }
}
#[module(outputs("residual"))]
impl ModuleImpl for Mlp {
    async fn forward_impl_t(&self, [activations]: &[Tensor; 1], _train: bool) -> Result<Tensor> {
        let input = self.norm.forward_single(activations).await?;
        let gate = self
            .gate
            .forward_single(&input)
            .await?
            .apply(clumsy_compute::ops::Silu::default())
            .await?;
        let up = self.up.forward_single(&input).await?;
        self.down
            .forward_single(&gate.mul(&up).await?)
            .await?
            .add_same_shape(activations)
            .await
    }
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let model = Mlp::new(VarBuilder::from_store(VarStore::new(), DType::F32, Device::Cpu)).await?;
    let input = Tensor::from_slice(&[1f32, 2., 3., 4.], &[1, 4])?;
    let captured = capture::with_capture(model.forward_single(&input)).await?;
    let inferred = captured.trace.infer_shapes(&[InputAxis {
        input: "activations".into(),
        axis: 0,
        name: "tokens".into(),
    }])?;

    // Inspect actual operation inputs, including contraction dimensions whose
    // influence may disappear from an output shape. State-only operations need
    // no token-axis sweep. Numeric node/value IDs are retained for later binding.
    for (index, node) in captured.trace.nodes.iter().enumerate() {
        let mut affected = Vec::new();
        for (port, &value) in node.inputs.iter().enumerate() {
            for (axis, dimension) in inferred.value(value)?.shape.iter().enumerate() {
                if dimension.depends_on("tokens") {
                    affected.push((port, axis));
                }
            }
        }
        if !affected.is_empty() {
            println!("node {index}: {} input axes {affected:?}", node.operation.kind);
        }
    }
    let output = captured.trace.outputs[0].value;
    for tokens in [1, 16, 64, 2048] {
        // This evaluates metadata only. No activation allocation, forward, kernel
        // timing or native graph capture happens during specialization.
        let specialized = inferred.specialize(&[("tokens", tokens)])?;
        println!("tokens={tokens}: residual shape {:?}", specialized.value(output)?.shape);
    }
    Ok(())
}
