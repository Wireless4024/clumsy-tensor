use clumsy_nn::*;
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    Gemm,
    GradStore,
};

async fn f32s(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu).await?.as_slice::<f32>()?.to_vec())
}

#[clumsy_compute_macros::test]
async fn bf16_autocast_projections_accumulate_on_original_parameters() -> Result<()> {
    // PyTorch CUDA: autocast(bfloat16), F.linear or x @ w.T, y.float().sum(),
    // then backward outside the scope without zeroing the FP32 leaf gradients.
    let d = Device::from_env()?;
    for biased in [false, true] {
        let store = VarStore::for_training()?;
        store.insert_parameter(
            "weight",
            TensorMut::from_slice_on(&[1.013f32, -0.66, 0.32, -0.91, 0.41, 1.51], &[2, 3], &d).await?,
        )?;
        if biased {
            store.insert_parameter("bias", TensorMut::from_slice_on(&[0.117f32, -0.29], &[2], &d).await?)?;
        }
        let layer = linear_b(
            3,
            2,
            biased,
            VarBuilder::from_store(store.clone(), DType::F32, d.clone()),
        )
        .await?;
        let w = store.get("weight")?;
        let wt = w.transpose(0, 1)?;
        let mut grads = GradStore::new();
        for (i, data) in [[0.81f32, -1.12, 1.57], [-1.21, 0.43, 0.61]].into_iter().enumerate() {
            let x = Tensor::from_slice_on(&data, &[1, 3], &d).await?.with_grad()?;
            let (y, loss) = amp::autocast_bf16(async {
                let y = layer.forward_t(std::slice::from_ref(&x), true).await?;
                let raw = if biased {
                    x.matmul(&wt, Some(&store.get("bias")?)).await?
                } else {
                    x.matmul(&wt, None).await?
                };
                assert_eq!(y.dtype(), DType::BF16);
                assert_eq!(to_le_bytes(&y).await?, to_le_bytes(&raw).await?);
                let wide = y.to_dtype(DType::F32).await?;
                Ok::<_, Error>((wide.clone(), wide.sum(.., false).await?))
            })
            .await?;
            let outputs = if biased {
                [[2.171875, 0.8828125], [-1.203125, 1.90625]]
            } else {
                [[2.0625, 1.171875], [-1.3203125, 2.203125]]
            };
            assert_eq!(f32s(&y).await?, outputs[i]);
            grads.accumulate(&loss, None).await?;
            assert_eq!(f32s(grads.get(&x)?.unwrap()).await?, [0.10546875, -0.25, 1.828125]);
            let dw = [[0.80859375, -1.1171875, 1.5703125], [-0.40234375, -0.6875, 2.1796875]][i];
            assert_eq!(f32s(grads.get(&w)?.unwrap()).await?, dw.repeat(2));
            if biased {
                assert_eq!(
                    f32s(grads.get(&store.get("bias")?)?.unwrap()).await?,
                    [(i + 1) as f32; 2]
                );
            }
            assert_eq!(layer.forward_single(&x).await?.dtype(), DType::F32);
            assert_eq!(w.dtype(), DType::F32);
        }
        let x = Tensor::from_slice_on(&[1f32; 3], &[3], &d).await?;
        let narrow = x.to_dtype(DType::BF16).await?;
        assert!(layer.forward_single(&narrow).await.is_err());
        amp::autocast_bf16(async {
            layer.placement_group(std::slice::from_ref(&narrow))?;
            let row = layer.forward_single(&narrow).await?;
            assert_eq!(row.dtype(), DType::BF16);
            assert!(row.layout().dims().eq([2]));
            assert_eq!(
                clumsy_tensor::operation::linalg::gemm(&x.reshape(&[1, 3])?, &wt, Gemm::default())
                    .await?
                    .dtype(),
                DType::F32
            );
            Ok::<_, Error>(())
        })
        .await?;
    }
    Ok(())
}
