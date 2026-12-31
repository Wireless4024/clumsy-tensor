use clumsy_nn::{
    BF16,
    DType,
    Device,
    Init,
    Result,
    Rng,
    VarBuilder,
    VarStore,
    layer_norm,
    rms_norm,
};

#[clumsy_compute_macros::test]
async fn fresh_normalization_parameters_have_exact_declared_dtype_and_values() -> Result<()> {
    for dtype in [DType::BF16, DType::F32, DType::F64] {
        let rng = Rng::new(42);
        let store = VarStore::new();
        let variables = VarBuilder::from_store(store.clone(), dtype, Device::Cpu).with_rng(rng.clone());
        let rms = rms_norm(3, 1e-6, variables.pp("rms")).await?;
        let weight = rms.weight().as_tensor()?;
        assert_eq!(weight.dtype(), dtype);
        match dtype {
            DType::BF16 => assert_eq!(weight.as_slice::<BF16>()?, [BF16::ONE; 3]),
            DType::F32 => assert_eq!(weight.as_slice::<f32>()?, [1.; 3]),
            DType::F64 => assert_eq!(weight.as_slice::<f64>()?, [1.; 3]),
            _ => unreachable!(),
        }
        {
            let layer = layer_norm(3, 1e-6, variables.pp("layer")).await?;
            assert_eq!(
                store.named_parameter("layer.bias")?.policy().decay,
                clumsy_nn::ParameterDecay::Disabled
            );
            assert_eq!(
                store.named_parameter("layer.weight")?.policy().decay,
                clumsy_nn::ParameterDecay::Inherit
            );
            let weight = layer.weight().as_tensor()?;
            let bias = layer.bias().as_tensor()?;
            assert_eq!(weight.dtype(), dtype);
            assert_eq!(bias.dtype(), dtype);
            match dtype {
                DType::BF16 => {
                    assert_eq!(weight.as_slice::<BF16>()?, [BF16::ONE; 3]);
                    assert_eq!(bias.as_slice::<BF16>()?, [BF16::ZERO; 3]);
                }
                DType::F32 => {
                    assert_eq!(weight.as_slice::<f32>()?, [1.; 3]);
                    assert_eq!(bias.as_slice::<f32>()?, [0.; 3]);
                }
                DType::F64 => {
                    assert_eq!(weight.as_slice::<f64>()?, [1.; 3]);
                    assert_eq!(bias.as_slice::<f64>()?, [0.; 3]);
                }
                _ => unreachable!(),
            }
        }
        assert_eq!(
            rng.position(),
            0,
            "constant normalization parameters consume no random stream"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn explicit_constant_initializer_still_requires_the_requested_dtype() -> Result<()> {
    for dtype in [DType::BF16, DType::F64] {
        let variables = VarBuilder::from_store(VarStore::new(), dtype, Device::Cpu).with_init(Init::Const(1f32.into()));
        let error = rms_norm(3, 1e-6, variables.pp("rms")).await.unwrap_err();
        assert!(format!("{error:#}").contains("initializer dtype differs"), "{error:#}");
        {
            let error = layer_norm(3, 1e-6, variables.pp("layer")).await.unwrap_err();
            assert!(format!("{error:#}").contains("initializer dtype differs"), "{error:#}");
        }
    }
    Ok(())
}
