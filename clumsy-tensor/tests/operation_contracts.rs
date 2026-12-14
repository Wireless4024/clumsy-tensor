use clumsy_compute::ops::{
    Operation,
    UnaryOp,
};
use clumsy_tensor::{
    Result,
    Tensor,
    TensorOutputs,
};

struct OwnedShift {
    bias: Box<f64>,
}
impl Operation for OwnedShift {
    const KEY: &'static str = "test.owned-shift";
    const INPUTS: &'static [&'static str] = &["x"];
}
impl UnaryOp<f64> for OwnedShift {
    type Output = f64;
    fn scalar(&self, value: f64) -> f64 {
        value + *self.bias
    }
}
impl clumsy_compute::ops::OperationConfig for OwnedShift {
    type Config = f64;
    type Error = std::convert::Infallible;
    fn config(&self) -> f64 {
        *self.bias
    }
    fn from_config(bias: f64) -> std::result::Result<Self, Self::Error> {
        Ok(Self { bias: Box::new(bias) })
    }
}

#[clumsy_compute_macros::test]
async fn metadata_identity_accepts_owned_noncopy_operations() -> Result<()> {
    assert_eq!(OwnedShift::INPUTS, ["x"]);
    let x = Tensor::from_slice(&[1f64, 2.], &[2])?;
    assert_eq!(
        x.apply(OwnedShift { bias: Box::new(3.) }).await?.as_slice::<f64>()?,
        [4., 5.]
    );
    Ok(())
}

#[test]
fn output_visits_keep_order_and_repeated_handles_without_capture() -> Result<()> {
    struct Nested {
        a: Tensor,
        rest: ([Tensor; 2], Vec<Tensor>),
    }
    impl TensorOutputs for Nested {
        fn visit(&self, f: &mut dyn FnMut(&Tensor)) {
            self.a.visit(f);
            self.rest.visit(f);
        }
        fn visit_mut(&mut self, f: &mut dyn FnMut(&mut Tensor)) {
            self.a.visit_mut(f);
            self.rest.visit_mut(f);
        }
    }
    let a = Tensor::from_slice(&[1f32], &[])?;
    let b = Tensor::from_slice(&[2f32], &[])?;
    let mut output = Nested {
        a: a.clone(),
        rest: ([b.clone(), a.clone()], vec![b, a]),
    };
    let mut before = Vec::new();
    output.visit(&mut |t| before.push(t.as_slice::<f32>().unwrap()[0]));
    let mut mutable = Vec::new();
    output.visit_mut(&mut |t| mutable.push(t.as_slice::<f32>().unwrap()[0]));
    assert_eq!(before, [1., 2., 1., 2., 1.]);
    assert_eq!(mutable, before);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn owned_metadata_is_described_through_the_existing_capture_path() -> Result<()> {
    let x = Tensor::from_slice(&[1f64, 2.], &[2])?;
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("x", &x)?;
        x.apply(OwnedShift { bias: Box::new(3.) }).await
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.trace.nodes[0].operation.kind, OwnedShift::KEY);
    assert_eq!(captured.trace.nodes[0].operation.config, serde_json::json!(3.));
    Ok(())
}
