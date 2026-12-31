use clumsy_nn::{
    Activation,
    Module,
    Result,
    Tensor,
};

#[clumsy_compute_macros::test]
async fn checkpoint_name_selects_the_forward_formula() -> Result<()> {
    let x = Tensor::from_slice(&[-2f32, 2.], &[2])?;
    for (name, expected) in [
        ("gelu", [-0.0455003, 1.9544997]),
        ("gelu_pytorch_tanh", [-0.0454023, 1.9545977]),
        ("quick_gelu", [-0.0643414, 1.9356586]),
        ("silu", [-0.2384058, 1.7615942]),
        ("swish", [-0.2384058, 1.7615942]),
        ("relu", [0., 2.]),
        ("sigmoid", [0.1192029, 0.8807971]),
        ("tanh", [-0.9640276, 0.9640276]),
        ("clumsy.tanh.accurate", [-0.9640276, 0.9640276]),
        ("linear", [-2., 2.]),
    ] {
        let activation: Activation = serde_json::from_value(name.into())?;
        let result = activation.forward_single(&x).await?;
        for (&actual, expected) in result.as_slice::<f32>()?.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{name}: {actual} != {expected}");
        }
        let canonical = if name == "swish" { "silu" } else { name };
        assert_eq!(serde_json::to_value(activation)?, canonical);
    }
    let error = serde_json::from_value::<Activation>("not_an_activation".into()).unwrap_err();
    assert!(error.to_string().contains("not_an_activation"));
    // At -inf the explicit native evaluator produces NaN; Accurate produces negative zero.
    let native: Activation = serde_json::from_value("clumsy.silu.native".into())?;
    let tail = Tensor::from_slice(&[f32::NEG_INFINITY], &[1])?;
    assert!(native.forward_single(&tail).await?.as_slice::<f32>()?[0].is_nan());
    Ok(())
}
