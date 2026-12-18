//! Encoded state keeps its codec while native matmul supplies logical axis flow.
#![cfg(feature = "ggml")]

use clumsy_compute::encoding::Q8_0;
use clumsy_nn::{
    capture,
    *,
};
use clumsy_tensor::capture::shapes::InputAxis;

async fn weight() -> Result<Tensor> {
    clumsy_tensor::quantized::quantize::<Q8_0>(&Tensor::from_slice(
        &(0..96).map(|i| (i % 13) as f32 / 8. - 0.75).collect::<Vec<_>>(),
        &[3, 32],
    )?)
    .await
}

fn input(rows: usize) -> Result<Tensor> {
    Tensor::from_slice(
        &(0..rows * 32).map(|i| (i % 7) as f32 / 4. - 0.5).collect::<Vec<_>>(),
        &[rows, 32],
    )
}

#[clumsy_compute_macros::test]
async fn encoded_linear_retains_named_state_and_infers_input_rows() -> Result<()> {
    let store = VarStore::new();
    store.insert_quantized_parameter("projection.weight", weight().await?)?;
    let profile = tuning::ModelProfile::new();
    let layer = linear_b(
        32,
        3,
        false,
        VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu)
            .with_tuning_profile(&profile)
            .pp("projection"),
    )
    .await?;
    let sample = input(2)?;
    let captured = capture::with_capture(layer.forward_single(&sample)).await?;
    let matmul = captured
        .trace
        .nodes
        .iter()
        .find(|node| node.operation.kind == "clumsy.nn.matmul")
        .unwrap();
    assert_eq!(
        matmul.profile_site,
        layer.tuning_context().map(|context| context.site())
    );
    assert!(matmul.profile_site.is_some());
    let inferred = captured.trace.infer_shapes(&[InputAxis {
        input: "input".into(),
        axis: 0,
        name: "tokens".into(),
    }])?;
    let output = captured.trace.outputs[0].value;
    for rows in [1, 4, 17] {
        let expected = inferred.specialize(&[("tokens", rows)])?;
        let actual = layer.forward_single(&input(rows)?).await?;
        assert_eq!(
            expected.value(output)?.shape,
            actual.layout().dims().collect::<Vec<_>>()
        );
    }
    let features = captured.trace.infer_shapes(&[InputAxis {
        input: "input".into(),
        axis: 1,
        name: "features".into(),
    }])?;
    assert!(features.specialize(&[("features", 33)]).is_err());
    let expected = captured.output.as_slice::<f32>()?.to_vec();
    let replay = captured
        .into_model(store, Device::Cpu, &ModuleRegistry::with_builtins()?, Rng::new(0))
        .await?;
    assert_eq!(replay.forward(&[sample]).await?[0].as_slice::<f32>()?, expected);
    Ok(())
}

struct Projection {
    weight: Tensor,
}
#[module]
impl ModuleImpl for Projection {
    async fn forward_impl_t(&self, [input]: &[Tensor; 1], _: bool) -> Result<Tensor> {
        input.matmul(&self.weight.permute(&[1, 0])?, None).await
    }
}

#[clumsy_compute_macros::test]
async fn anonymous_encoded_capture_snapshots_codec_and_replays_values() -> Result<()> {
    let layer = Projection {
        weight: weight().await?,
    };
    let format = layer.weight.quantization();
    let bytes = clumsy_tensor::quantized::encoded_bytes(&layer.weight).await?;
    let sample = input(2)?;
    let captured = capture::with_capture(layer.forward_single(&sample)).await?;
    assert_eq!(captured.unnamed_state().len(), 1);
    assert_eq!(captured.unnamed_state()[0].tensor.quantization(), format);
    assert_eq!(
        clumsy_tensor::quantized::encoded_bytes(&captured.unnamed_state()[0].tensor).await?,
        bytes
    );
    let expected = captured.output.as_slice::<f32>()?.to_vec();
    let replay = captured
        .into_model(
            VarStore::new(),
            Device::Cpu,
            &ModuleRegistry::with_builtins()?,
            Rng::new(0),
        )
        .await?;
    assert_eq!(replay.forward(&[sample]).await?[0].as_slice::<f32>()?, expected);
    Ok(())
}
