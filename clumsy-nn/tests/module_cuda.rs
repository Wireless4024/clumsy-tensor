#![cfg(feature = "cuda")]
use clumsy_nn::*;

struct Pair;
#[module(outputs("sum", "difference"))]
impl ModuleImpl for Pair {
    async fn forward_impl(&self, [xs, arg]: &[Tensor; 2]) -> Result<[Tensor; 2]> {
        Ok([xs.add(arg).await?, xs.sub(arg).await?])
    }
}
#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn typed_array_and_erased_outputs_use_the_existing_cuda_kernels() -> Result<()> {
    let device = Device::cuda(0)?;
    let mut comparisons = 0;
    for n in [0, 1, 17, 257, 4099] {
        let input: Vec<_> = (0..n).map(|i| (i % 13) as f32).collect();
        let inputs = [
            Tensor::from_slice_on(&input, &[n], &device).await?,
            Tensor::from_slice_on(&[3f32], &[], &device).await?,
        ];
        let typed = Pair.forward(&inputs).await?;
        let erased = DynModule::new(Pair).forward(&inputs, false).await?;
        for (index, sign) in [1f32, -1.].into_iter().enumerate() {
            let expected: Vec<_> = input.iter().map(|x| x + sign * 3.).collect();
            assert_eq!(
                typed[index].to_device(&Device::Cpu).await?.as_slice::<f32>()?.as_ref(),
                expected
            );
            assert_eq!(
                erased[index].to_device(&Device::Cpu).await?.as_slice::<f32>()?.as_ref(),
                expected
            );
            comparisons += 2 * n;
        }
    }
    device.synchronize().await?;
    println!("MODULE_CUDA_PASS comparisons={comparisons} typed_array=true erased=true");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires a CUDA device"]
async fn module_macro_captures_cuda_state_without_manual_registration() -> Result<()> {
    struct Scale {
        gain: Tensor,
    }
    impl Scale {
        async fn new(vb: VarBuilder) -> Result<Self> {
            Ok(Self {
                gain: vb.get_with_hints(&[], "gain", Init::Const(3f32.into())).await?,
            })
        }
    }
    #[module(outputs("scaled"))]
    impl ModuleImpl for Scale {
        async fn forward_impl_t(&self, [features]: &[Tensor; 1], _train: bool) -> Result<Tensor> {
            features.mul(&self.gain).await
        }
    }
    let device = Device::cuda(0)?;
    let store = VarStore::new();
    let module = Scale::new(VarBuilder::from_store(store.clone(), DType::F32, device.clone())).await?;
    let inputs = [Tensor::from_slice_on(&[2f32; 257], &[257], &device).await?];
    let captured = module.capture(&inputs).await?;
    assert_eq!(
        captured.output.to_device(&Device::Cpu).await?.as_slice::<f32>()?,
        [6.; 257]
    );
    store.get_mutable("gain")?.fill(4f32).await?;
    let replay = Model::build(
        captured.spec,
        store,
        device.clone(),
        &ModuleRegistry::with_builtins()?,
        clumsy_nn::Rng::new(0),
    )
    .await?;
    assert_eq!(
        replay.forward(&inputs).await?[0]
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<f32>()?,
        [8.; 257]
    );
    assert_eq!(&replay.signature().inputs[0], "features");
    assert_eq!(&replay.signature().outputs[0], "scaled");
    device.synchronize().await?;
    println!("MODULE_CAPTURE_CUDA_PASS comparisons=514 later_weights=true");
    Ok(())
}
