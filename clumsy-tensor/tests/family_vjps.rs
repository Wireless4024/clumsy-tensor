use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::normalization::{
    layer_norm,
    rms_norm,
};
use clumsy_tensor::operation::reduction;
use clumsy_tensor::operation::sorting;
use clumsy_tensor::operation::spatial;
use clumsy_tensor::operation::{
    self,
    BackwardContext,
    Contribution,
    Forward,
    ForwardContext,
    Operation,
    TensorOperation,
    Vjp,
};
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    GradientSpec,
    OutputSpec,
    Result,
    Rng,
    Tensor,
    ValueSpec,
};

#[clumsy_compute_macros::test]
async fn operation_signatures_reject_before_forward_or_rng_reservation() -> Result<()> {
    let input = Tensor::from_slice(&[1f32, 2., 3.], &[1, 3])?.with_grad_dtype(DType::F64)?;
    let rng = Rng::new(19);
    let rejected = [
        input.softmax(-1).await.is_err(),
        reduction::min_to_shape(&input, &[1, 1]).await.is_err(),
        reduction::max_to_shape(&input, &[1, 1]).await.is_err(),
        rng.dropout(&input, 0.3).await.is_err(),
    ];
    let (_, after) = rng.dropout(&input.detach(), 0.3).await?;
    let (_, fresh) = Rng::new(19).dropout(&input.detach(), 0.3).await?;
    println!(
        "SIGNATURE_PREFLIGHT rejected={rejected:?} next_stream={} fresh_stream={}",
        after.stream(),
        fresh.stream()
    );
    assert_eq!(
        rejected, [true; 4],
        "these reference operations do not implement F32 primals with F64 input cotangents"
    );
    assert_eq!(
        after.stream(),
        fresh.stream(),
        "rejected dropout must not reserve an RNG stream"
    );
    let (identity, _) = rng.dropout(&input, 0.).await?;
    assert_eq!(identity.id(), input.id());
    assert_eq!(identity.gradient_spec().unwrap().dtype(), DType::F64);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Family {
    Matmul,
    Cast,
    Select,
    Min,
    Max,
    IndexSelect,
    Gather,
    Scatter,
    ScatterAdd,
    IndexAdd,
    Sort,
    Softmax,
    LayerNorm,
    RmsNorm,
    Loss,
    Dropout,
    Conv1d,
    Conv2d,
    Transpose1d,
    Transpose2d,
    AvgPool,
    MaxPool,
    Nearest,
    Bilinear,
    BilinearCorners,
    Unfold1d,
    Unfold2d,
    Fold1d,
    Fold2d,
}
const FAMILIES: &[Family] = &[
    Family::Matmul,
    Family::Cast,
    Family::Select,
    Family::Min,
    Family::Max,
    Family::IndexSelect,
    Family::Gather,
    Family::Scatter,
    Family::ScatterAdd,
    Family::IndexAdd,
    Family::Sort,
    Family::Softmax,
    Family::LayerNorm,
    Family::RmsNorm,
    Family::Loss,
    Family::Dropout,
    Family::Conv1d,
    Family::Conv2d,
    Family::Transpose1d,
    Family::Transpose2d,
    Family::AvgPool,
    Family::MaxPool,
    Family::Nearest,
    Family::Bilinear,
    Family::BilinearCorners,
    Family::Unfold1d,
    Family::Unfold2d,
    Family::Fold1d,
    Family::Fold2d,
];
async fn execute(family: Family, [x, w, b, ids]: &[Tensor; 4]) -> Result<Tensor> {
    use clumsy_tensor::{
        DropoutReplay,
        Patch1dConfig,
        Patch2dConfig,
        Pool2dConfig,
        Sort,
    };
    let rows = x.reshape(&[2, 3])?;
    match family {
        Family::Matmul => rows.matmul(&w.reshape(&[3, 1])?, None).await,
        Family::Cast => {
            rows.to_dtype(if x.dtype() == DType::F32 {
                DType::F64
            } else {
                DType::F32
            })
            .await
        }
        Family::Select => ids.where_cond(&rows, b).await,
        Family::Min => reduction::min_to_shape(&rows, &[2, 1]).await,
        Family::Max => reduction::max_to_shape(&rows, &[2, 1]).await,
        Family::IndexSelect => rows.index_select(ids, 1).await,
        Family::Gather => rows.gather(&ids.broadcast_as(&[2, 3])?, 1).await,
        Family::Scatter => {
            rows.scatter(&ids.broadcast_as(&[2, 3])?, &w.broadcast_as(&[2, 3])?, 1)
                .await
        }
        Family::ScatterAdd => {
            rows.scatter_add(&ids.broadcast_as(&[2, 3])?, &w.broadcast_as(&[2, 3])?, 1)
                .await
        }
        Family::IndexAdd => rows.index_add(ids, &w.broadcast_as(&[2, 3])?, 1).await,
        Family::Sort => sorting::sort_values(&rows, -1, Sort::default()).await,
        Family::Softmax => rows.softmax(-1).await,
        Family::LayerNorm => layer_norm(&rows, w, b, 1e-5).await,
        Family::RmsNorm => rms_norm(&rows, w, 1e-5).await,
        Family::Loss => cross_entropy(&rows, &ids.view(DynLayout::contiguous(&[2])?, 0)?, -1, Reduction::None).await,
        Family::Dropout => DropoutReplay::new(31, 7, rows.numel(), 0.3)?.apply(&rows).await,
        Family::Conv1d => spatial::conv1d(&x.reshape(&[1, 1, 6])?, &w.reshape(&[1, 1, 3])?, Default::default()).await,
        Family::Conv2d => spatial::conv2d(x, &w.reshape(&[1, 1, 1, 3])?, Default::default()).await,
        Family::Transpose1d => {
            spatial::conv_transpose1d(&x.reshape(&[1, 1, 6])?, &w.reshape(&[1, 1, 3])?, Default::default()).await
        }
        Family::Transpose2d => spatial::conv_transpose2d(x, &w.reshape(&[1, 1, 1, 3])?, Default::default()).await,
        Family::AvgPool => {
            spatial::avg_pool2d(
                x,
                Pool2dConfig {
                    kernel: [1, 2],
                    stride: [1, 1],
                },
            )
            .await
        }
        Family::MaxPool => {
            spatial::max_pool2d(
                x,
                Pool2dConfig {
                    kernel: [1, 2],
                    stride: [1, 1],
                },
            )
            .await
        }
        Family::Nearest => spatial::upsample_nearest2d(x, [3, 2]).await,
        Family::Bilinear => spatial::upsample_bilinear2d(x, [3, 2], false).await,
        Family::BilinearCorners => spatial::upsample_bilinear2d(x, [3, 2], true).await,
        Family::Unfold1d => spatial::unfold1d(&x.reshape(&[1, 1, 6])?, Patch1dConfig::new(2)).await,
        Family::Unfold2d => spatial::unfold2d(x, Patch2dConfig::new([1, 2])).await,
        Family::Fold1d => spatial::fold1d(&x.reshape(&[1, 2, 3])?, 4, Patch1dConfig::new(2)).await,
        Family::Fold2d => spatial::fold2d(&x.reshape(&[1, 2, 3])?, [1, 4], Patch2dConfig::new([1, 2])).await,
    }
}
struct StructuralZero;
impl Operation for StructuralZero {
    const KEY: &'static str = "test.family.structural-zero";
    const INPUTS: &'static [&'static str] = &["input"];
}
impl TensorOperation<1, 1> for StructuralZero {
    type Output = Tensor;
    type Backward = Self;
    fn resolve(&self, [x]: &[ValueSpec; 1], [g]: &[Option<GradientSpec>; 1]) -> Result<[OutputSpec; 1]> {
        Ok([OutputSpec {
            value: x.clone(),
            cotangent: g.clone(),
        }])
    }
    async fn forward(self, [x]: &[Tensor; 1], cx: ForwardContext<'_>) -> Result<Forward<Tensor, Self>> {
        cx.finish(x.clone(), |_| Ok(self))
    }
}
impl Vjp<1, 1> for StructuralZero {
    async fn gradients(
        &self,
        _: &BackwardContext<'_>,
        _: &[Option<&Tensor>; 1],
        [needed]: [bool; 1],
    ) -> Result<[Contribution; 1]> {
        Ok([if needed {
            Contribution::Zero
        } else {
            Contribution::Unrequested
        }])
    }
}
async fn tensor(values: &[f64], shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
    if dtype == DType::F64 {
        Tensor::from_slice_on(values, shape, device).await
    } else {
        Tensor::from_slice_on(&values.iter().map(|v| *v as f32).collect::<Vec<_>>(), shape, device).await
    }
}
async fn family_cases(device: &Device, families: &[Family], dtypes: &[DType]) -> Result<()> {
    for &dtype in dtypes {
        let x = tensor(&[99., 0.3, -0.5, 0.8, 0.2, 0.7, -0.4, 88.], &[8], dtype, device)
            .await?
            .view(DynLayout::contiguous(&[1, 1, 2, 3])?, 1)?
            .with_grad()?;
        let inputs = [
            x,
            tensor(&[0.2, -0.4, 0.8], &[3], dtype, device).await?,
            tensor(&[-0.1, 0.3, 0.15], &[3], dtype, device).await?,
            Tensor::from_slice_on(&[1u32, 0, 1], &[3], device).await?,
        ];
        let mut before = Vec::new();
        for input in &inputs {
            before.push(input.to_le_bytes().await?);
        }
        for &family in families {
            let ordinary = execute(family, &inputs).await?;
            let spec = OutputSpec {
                value: ValueSpec::of(&ordinary),
                cotangent: ordinary.gradient_spec(),
            };
            let replay =
                operation::checkpoint::region(&inputs, [spec], async move |x| Ok([execute(family, x).await?])).await;
            let replayed = {
                let [value] = replay?;
                Some(value)
            };
            let shape = ordinary.layout().dims().collect::<Vec<_>>();
            let values = (0..ordinary.numel())
                .map(|i| (i as f64 % 7. - 3.) * 0.25)
                .collect::<Vec<_>>();
            let seed = tensor(&values, &shape, ordinary.dtype(), device).await?;
            let mut expected = backward(&ordinary, Some(&seed), BackwardMode::Detached).await?;
            let gradient = expected.get(&inputs[0])?.expect("original input gradient");
            let want = gradient.to_le_bytes().await?;
            let want_after_zero = tensor(&[0.], &[], gradient.dtype(), device)
                .await?
                .add(gradient)
                .await?
                .to_le_bytes()
                .await?;
            if let Some(replayed) = replayed {
                assert_eq!(
                    ordinary.to_le_bytes().await?,
                    replayed.to_le_bytes().await?,
                    "{family:?} forward"
                );
                let actual = backward(&replayed, Some(&seed), BackwardMode::Detached).await?;
                assert_eq!(
                    actual
                        .get(&inputs[0])?
                        .expect("checkpoint boundary gradient")
                        .to_le_bytes()
                        .await?,
                    want,
                    "{family:?} replay VJP"
                );
                for input in &inputs[1..] {
                    assert!(actual.get(input)?.is_none());
                }
            }
            for input in &inputs[1..] {
                assert!(expected.get(input)?.is_none());
            }
            let zero = operation::invoke(StructuralZero, std::array::from_ref(&ordinary)).await?;
            expected.accumulate(&zero, None).await?;
            assert_eq!(
                expected.get(&inputs[0])?.unwrap().to_le_bytes().await?,
                want,
                "{family:?} zero erased earlier contributions"
            );
            expected.reset();
            expected.accumulate(&zero, None).await?;
            assert!(
                expected
                    .get(&inputs[0])?
                    .unwrap()
                    .to_le_bytes()
                    .await?
                    .iter()
                    .all(|b| *b == 0),
                "{family:?} zero was not finalized"
            );
            expected.accumulate(&ordinary, Some(&seed)).await?;
            assert_eq!(
                expected.get(&inputs[0])?.unwrap().to_le_bytes().await?,
                want_after_zero,
                "{family:?} accumulation after zero"
            );
        }
        for (input, before) in inputs.iter().zip(before) {
            assert_eq!(input.to_le_bytes().await?, before);
        }
    }
    println!(
        "FAMILY_VJP_PASS owner={device:?} operations={} dtypes={} checkpoint=true zero_windows=true",
        families.len(),
        dtypes.len()
    );
    Ok(())
}
async fn families(device: Device) -> Result<()> {
    family_cases(&device, FAMILIES, &[DType::F32, DType::F64]).await?;
    // Dropout already has narrow primal/F32 cotangents; the reference-family
    // same-dtype adapter must not become a global dtype gate during migration.
    let source = Tensor::from_slice_on(&[1f32, 2., 3.], &[3], &device).await?;
    let seed = Tensor::from_slice_on(&[0.25f32, -0.5, 0.75], &[3], &device).await?;
    for dtype in [DType::F16, DType::BF16] {
        let narrow = source.to_dtype(dtype).await?.with_grad()?;
        let (output, replay) = Rng::new(19).dropout(&narrow, 0.3).await?;
        let gradients = backward(&output, Some(&seed), BackwardMode::Detached).await?;
        let dx = gradients.get(&narrow)?.unwrap();
        assert_eq!(output.dtype(), dtype);
        assert_eq!(dx.dtype(), DType::F32);
        assert_eq!(dx.to_le_bytes().await?, replay.apply(&seed).await?.to_le_bytes().await?);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn cpu_family_producers_compose_with_checkpoint_and_zero_windows() -> Result<()> {
    families(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA reference images"]
async fn cuda_family_producers_compose_with_checkpoint_and_zero_windows() -> Result<()> {
    families(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP reference images"]
async fn hip_family_producers_compose_with_checkpoint_and_zero_windows() -> Result<()> {
    families(Device::hip(0)?).await
}
