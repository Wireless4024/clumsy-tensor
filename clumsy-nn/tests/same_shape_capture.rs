use clumsy_nn::*;

#[clumsy_compute_macros::test]
async fn captured_same_shape_contract_survives_relaxed_input_boundaries() -> Result<()> {
    for name in ["add", "sub", "mul", "div"] {
        let operation = async |lhs: &Tensor, rhs: &Tensor| match name {
            "add" => lhs.add_same_shape(rhs).await,
            "sub" => lhs.sub_same_shape(rhs).await,
            "mul" => lhs.mul_same_shape(rhs).await,
            _ => lhs.div_same_shape(rhs).await,
        };
        let lhs = Tensor::from_slice(&[2f32; 6], &[2, 3])?;
        let rhs = Tensor::from_slice(&[1f32; 6], &[2, 3])?;
        let captured = capture::with_capture(async {
            capture::input("lhs", &lhs)?;
            capture::input("rhs", &rhs)?;
            operation(&lhs, &rhs).await
        })
        .await?;
        let mut graph: GraphConfig = serde_json::from_value(captured.spec.root.config)?;
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(graph.nodes[0].module.kind, format!("clumsy.math.{name}_same_shape"));
        // Otherwise fixed boundary shapes could conceal a dropped operation guard.
        for input in &mut graph.inputs {
            input.shape = None;
            input.strides = None;
            input.offset = None;
        }
        let replay = Model::build(
            ModelSpec::new(ModuleSpec::typed::<Graph>(graph)?, DType::F32),
            VarStore::new(),
            Device::Cpu,
            &ModuleRegistry::with_builtins()?,
            clumsy_nn::Rng::new(0),
        )
        .await?;
        let expected = operation(&lhs, &rhs).await?;
        assert_eq!(
            replay.forward(&[lhs.clone(), rhs]).await?[0].as_slice::<f32>()?,
            expected.as_slice::<f32>()?
        );
        let error = replay
            .forward(&[lhs, Tensor::from_slice(&[1f32; 3], &[3])?])
            .await
            .unwrap_err();
        assert_eq!(
            error.downcast_ref::<clumsy_tensor::TensorError>(),
            Some(&clumsy_tensor::TensorError::ShapeMismatch)
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn caught_shape_and_matmul_failures_poison_capture_but_unpolled_work_does_not() -> Result<()> {
    let lhs = Tensor::from_slice(&[2f32; 6], &[2, 3])?;
    let rhs = Tensor::from_slice(&[1f32; 3], &[3])?;
    for same_shape in [true, false] {
        let operation = async |lhs: &Tensor, rhs: &Tensor| {
            if same_shape {
                lhs.add_same_shape(rhs).await
            } else {
                lhs.matmul(rhs, None).await
            }
        };
        assert!(
            capture::with_capture(async {
                capture::input("lhs", &lhs)?;
                capture::input("rhs", &rhs)?;
                assert!(operation(&lhs, &rhs).await.is_err());
                Ok(lhs.clone())
            })
            .await
            .is_err()
        );
    }
    assert!(
        capture::with_capture(async {
            capture::input("lhs", &lhs)?;
            capture::input("rhs", &rhs)?;
            capture::if_capture(|| {
                drop(lhs.add_same_shape(&rhs));
                Ok(())
            })?;
            Ok(lhs.clone())
        })
        .await
        .is_ok(),
        "unpolled execution inside a descriptor must not poison capture"
    );
    Ok(())
}
