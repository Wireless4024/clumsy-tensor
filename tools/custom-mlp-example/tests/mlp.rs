use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::{
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    operation,
};
use custom_mlp_example::{
    Mlp,
    reference,
};

async fn tensor(dtype: DType, shape: &[usize], salt: usize, device: &Device, strided: bool) -> Result<Tensor> {
    let layout = if !strided {
        DynLayout::contiguous(shape)?
    } else if shape.len() == 2 {
        DynLayout::strided(shape, &[1, shape[0]])?
    } else {
        DynLayout::strided(shape, &[2])?
    };
    let offset = usize::from(strided);
    let len = layout.span_elements() + 2 * offset;
    let values = (0..len)
        .map(|i| (((i * 7 + salt) % 17) as f64 - 8.) * 0.07)
        .collect::<Vec<_>>();
    let flat = match dtype {
        DType::F64 => Tensor::from_slice_on(&values, &[len], device).await?,
        DType::F32 => {
            Tensor::from_slice_on(
                &values.into_iter().map(|v| v as f32).collect::<Vec<_>>(),
                &[len],
                device,
            )
            .await?
        }
        _ => unreachable!(),
    };
    flat.view(layout, offset)
}
async fn fixture(dtype: DType, [n, i, h, o]: [usize; 4], device: &Device, strided: bool) -> Result<[Tensor; 5]> {
    Ok([
        tensor(dtype, &[n, i], 0, device, strided).await?,
        tensor(dtype, &[h, i], 3, device, strided).await?,
        tensor(dtype, &[h], 5, device, strided).await?,
        tensor(dtype, &[o, h], 7, device, strided).await?,
        tensor(dtype, &[o], 11, device, strided).await?,
    ])
}
async fn values(t: &Tensor) -> Result<Vec<f64>> {
    let t = t.detach().to_device(&Device::Cpu).await?.contiguous().await?;
    Ok(match t.dtype() {
        DType::F64 => t.as_slice::<f64>()?.to_vec(),
        DType::F32 => t.as_slice::<f32>()?.iter().map(|v| f64::from(*v)).collect(),
        _ => unreachable!(),
    })
}
async fn close(a: &Tensor, b: &Tensor) -> Result<()> {
    assert_eq!(a.dtype(), b.dtype());
    assert!(a.layout().dims().eq(b.layout().dims()));
    let tolerance = if a.dtype() == DType::F32 { 2e-5 } else { 2e-11 };
    for (i, (a, b)) in values(a).await?.into_iter().zip(values(b).await?).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * (1. + b.abs()),
            "gradient element {i}: {a} != {b}"
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn inference_runs_the_same_forward_without_backward_state() -> Result<()> {
    for dtype in [DType::F32, DType::F64] {
        let x = fixture(dtype, [3, 2, 4, 2], &Device::Cpu, true).await?;
        let op = Mlp::default();
        let calls = op.calls.clone();
        let y = operation::invoke(op, &x).await?;
        close(&y, &reference(&x).await?).await?;
        assert!(!y.requires_grad());
        assert_eq!(calls.forward.get(), 1);
        assert_eq!(calls.saved.get(), 0);
        assert_eq!(calls.backward.get(), 0);
        assert_eq!(
            std::rc::Rc::strong_count(&calls),
            1,
            "inference retained the VJP context"
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn malformed_metadata_fails_before_forward() -> Result<()> {
    for case in 0..3 {
        let mut x = fixture(DType::F64, [3, 2, 4, 2], &Device::Cpu, false).await?;
        match case {
            0 => x[1] = x[1].reshape(&[8])?,
            1 => x[2] = tensor(DType::F64, &[3], 0, &Device::Cpu, false).await?,
            _ => x[4] = x[4].to_dtype(DType::F32).await?,
        }
        let op = Mlp::default();
        let calls = op.calls.clone();
        let error = operation::invoke(op, &x).await.unwrap_err();
        assert!(format!("{error:#}").contains("example.mlp.tanh"));
        assert_eq!(calls.forward.get(), 0);
        assert_eq!(calls.saved.get(), 0);
    }
    {
        let mut x = fixture(DType::F32, [3, 2, 4, 2], &Device::Cpu, false).await?;
        x[0] = x[0].with_grad_dtype(DType::F64)?;
        let op = Mlp::default();
        let calls = op.calls.clone();
        assert!(operation::invoke(op, &x).await.is_err());
        assert_eq!(calls.forward.get(), 0);
    }
    Ok(())
}

async fn captured_mlp(device: &Device) -> Result<()> {
    use clumsy_tensor::operation::Operation;
    let inputs = fixture(DType::F64, [3, 2, 4, 2], device, false).await?;
    let inputs: [Tensor; 5] = inputs
        .map(|t| t.with_grad())
        .into_iter()
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("five inputs"))?;
    let op = Mlp::default();
    let calls = op.calls.clone();
    let captured = clumsy_tensor::capture::with_capture(async {
        for (name, input) in Mlp::INPUTS.iter().zip(&inputs) {
            clumsy_tensor::capture::input(name, input)?;
        }
        operation::invoke(op, &inputs).await
    })
    .await?;
    assert_eq!(captured.trace.nodes.len(), 1);
    assert_eq!(captured.trace.nodes[0].operation.kind, Mlp::KEY);
    assert_eq!(calls.forward.get(), 1);
    {
        let gradients = backward(&captured.output, None, BackwardMode::Detached).await?;
        let expected = backward(&reference(&inputs).await?, None, BackwardMode::Detached).await?;
        for input in &inputs {
            close(gradients.get(input)?.unwrap(), expected.get(input)?.unwrap()).await?;
        }
        assert_eq!(calls.saved.get(), 1);
        assert_eq!(calls.backward.get(), 1);
    }
    Ok(())
}
#[clumsy_compute_macros::test]
async fn capture_records_one_mlp_and_no_inner_operations() -> Result<()> {
    captured_mlp(&Device::Cpu).await
}

mod backward {
    use super::*;
    use clumsy_tensor::{
        GradStore,
        operation::gradcheck,
    };

    async fn checkpointed(device: &Device) -> Result<()> {
        use custom_mlp_example::{
            Calls,
            checkpoint,
        };
        for dtype in [DType::F32, DType::F64] {
            for (dims, mask) in (1..32)
                .map(|mask| ([2, 2, 3, 2], mask))
                .chain([[0, 2, 3, 2], [2, 0, 3, 2], [2, 2, 0, 2], [2, 2, 3, 0]].map(|dims| (dims, 31)))
            {
                let needed = core::array::from_fn(|i| mask & (1 << i) != 0);
                let inputs = tracked(&fixture(dtype, dims, device, true).await?, needed)?;
                let mut prepared = inputs.clone();
                prepared[0] = inputs[0].sqr().await?;
                let calls = std::rc::Rc::new(Calls::default());
                let y = checkpoint::mlp(&prepared, calls.clone()).await?;
                let reference = reference(&prepared).await?;
                assert_eq!(to_le_bytes(&y).await?, to_le_bytes(&reference).await?);
                assert_eq!(calls.forward.get(), 1);
                assert_eq!(calls.saved.get(), 0);
                assert_eq!(calls.backward.get(), 0);
                let seed = tensor(dtype, &[dims[0], dims[3]], 13, device, true).await?;
                let expected = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
                let mut actual = backward(&y, Some(&seed), BackwardMode::Detached).await?;
                gradients(&actual, &expected, &inputs, needed).await?;
                assert_eq!(calls.forward.get(), 2);
                assert_eq!(calls.backward.get(), 1);
                assert_eq!(calls.needed.get(), needed);
                actual.reset();
                actual.accumulate(&y, Some(&seed)).await?;
                gradients(&actual, &expected, &inputs, needed).await?;
            }
            let mut inputs = tracked(&fixture(dtype, [2, 2, 2, 2], device, false).await?, [true; 5])?;
            inputs[3] = inputs[1].clone();
            inputs[4] = inputs[2].clone();
            let calls = std::rc::Rc::new(Calls::default());
            let a = checkpoint::mlp(&inputs, calls.clone()).await?;
            let b = checkpoint::mlp(&inputs, calls.clone()).await?;
            let actual = backward(&a.add(&a).await?.add(&b).await?, None, BackwardMode::Detached).await?;
            let y = reference(&inputs).await?;
            let expected = backward(
                &y.add(&y).await?.add(&reference(&inputs).await?).await?,
                None,
                BackwardMode::Detached,
            )
            .await?;
            gradients(&actual, &expected, &inputs, [true; 5]).await?;
            assert_eq!(calls.backward.get(), 2);
        }
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn cpu_checkpoint_reuses_all_mlp_vjp_roles() -> Result<()> {
        checkpointed(&Device::Cpu).await
    }
    #[cfg(feature = "cuda")]
    #[clumsy_compute_macros::test]
    #[ignore = "requires existing CUDA images"]
    async fn cuda_checkpoint_reuses_all_mlp_vjp_roles() -> Result<()> {
        checkpointed(&Device::cuda(0)?).await
    }
    #[cfg(feature = "hip")]
    #[clumsy_compute_macros::test]
    #[ignore = "requires existing HIP images"]
    async fn hip_checkpoint_reuses_all_mlp_vjp_roles() -> Result<()> {
        checkpointed(&Device::hip(0)?).await
    }

    fn tracked(x: &[Tensor; 5], needed: [bool; 5]) -> Result<[Tensor; 5]> {
        x.iter()
            .zip(needed)
            .map(|(t, yes)| if yes { t.with_grad() } else { Ok(t.clone()) })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("five inputs"))
    }
    async fn gradients(
        actual: &GradStore,
        expected: &GradStore,
        inputs: &[Tensor; 5],
        needed: [bool; 5],
    ) -> Result<()> {
        for (input, needed) in inputs.iter().zip(needed) {
            let a = actual.get(input)?;
            let b = expected.get(input)?;
            if !needed {
                assert!(a.is_none() && b.is_none());
                continue;
            }
            let a = a.expect("original leaf");
            let b = b.expect("reference leaf");
            assert!(a.device().same_device(&input.device()));
            assert!(a.layout().is_contiguous());
            assert_eq!(a.start_offset(), 0);
            close(a, b).await?;
        }
        Ok(())
    }
    async fn case(dtype: DType, device: &Device, dims: [usize; 4], needed: [bool; 5], strided: bool) -> Result<()> {
        let raw = fixture(dtype, dims, device, strided).await?;
        let mut before = Vec::with_capacity(raw.len());
        for value in &raw {
            before.push(to_le_bytes(value).await?);
        }
        let inputs = tracked(&raw, needed)?;
        let mut prepared = inputs.clone();
        prepared[0] = inputs[0].sqr().await?;
        let op = Mlp::default();
        let calls = op.calls.clone();
        let y = operation::invoke(op, &prepared).await?;
        let expected = reference(&prepared).await?;
        assert_eq!(to_le_bytes(&y).await?, to_le_bytes(&expected).await?);
        let seed = tensor(dtype, &[dims[0], dims[3]], 13, device, true).await?;
        let loss = y.mul(&seed).await?.sum(.., false).await?;
        let reference_loss = expected.mul(&seed).await?.sum(.., false).await?;
        let mut actual = backward(&loss, None, BackwardMode::Detached).await?;
        let reference = backward(&reference_loss, None, BackwardMode::Detached).await?;
        assert_eq!(calls.forward.get(), 1);
        assert_eq!(calls.saved.get(), 1);
        assert_eq!(calls.backward.get(), 1);
        assert_eq!(calls.needed.get(), needed);
        gradients(&actual, &reference, &inputs, needed).await?;
        // Repeated backward builds a fresh request and retains no scheduling counters.
        if needed == [true; 5] {
            let held = inputs
                .iter()
                .map(|v| actual.get(v).map(|t| t.unwrap().clone()))
                .collect::<Result<Vec<_>>>()?;
            actual.reset();
            assert!(actual.is_empty()?);
            actual.accumulate(&loss, None).await?;
            gradients(&actual, &reference, &inputs, needed).await?;
            for (input, held) in inputs.iter().zip(&held) {
                assert!(held.shares_storage(actual.get(input)?.unwrap()));
            }
            actual.accumulate(&loss, None).await?;
            for input in &inputs {
                let v = reference.get(input)?.unwrap();
                close(actual.get(input)?.unwrap(), &v.add(v).await?).await?;
            }
            assert_eq!(calls.backward.get(), 3);
        }
        for (value, before) in raw.iter().zip(before) {
            assert_eq!(to_le_bytes(value).await?, before);
        }
        drop(loss);
        drop(y);
        assert_eq!(
            std::rc::Rc::strong_count(&calls),
            1,
            "finished graph retained the custom context"
        );
        Ok(())
    }
    async fn shared(device: &Device, dtype: DType) -> Result<()> {
        let raw = fixture(dtype, [2, 2, 2, 2], device, true).await?;
        let x = raw[0].with_grad()?;
        let w = raw[1].with_grad()?;
        let b = raw[2].with_grad()?;
        let inputs = [x, w.clone(), b.clone(), w, b];
        let a = Mlp::default();
        let ac = a.calls.clone();
        let c = Mlp::default();
        let cc = c.calls.clone();
        let y = operation::invoke(a, &inputs).await?;
        let z = operation::invoke(c, &inputs).await?;
        let yr = reference(&inputs).await?;
        let zr = reference(&inputs).await?;
        let seed = tensor(dtype, &[2, 2], 8, device, false).await?;
        let actual = backward(
            &y.mul(&seed)
                .await?
                .add(&y.sqr().await?)
                .await?
                .add(&z)
                .await?
                .sum(.., false)
                .await?,
            None,
            BackwardMode::Detached,
        )
        .await?;
        let expected = backward(
            &yr.mul(&seed)
                .await?
                .add(&yr.sqr().await?)
                .await?
                .add(&zr)
                .await?
                .sum(.., false)
                .await?,
            None,
            BackwardMode::Detached,
        )
        .await?;
        assert_eq!(actual.len()?, 3);
        gradients(&actual, &expected, &inputs, [true; 5]).await?;
        assert_eq!(ac.backward.get(), 1);
        assert_eq!(cc.backward.get(), 1);
        Ok(())
    }
    async fn saturated(device: &Device, dtype: DType) -> Result<()> {
        let x = match dtype {
            DType::F32 => Tensor::from_slice_on(&[-12f32, 12.], &[2, 1], device).await?,
            _ => Tensor::from_slice_on(&[-22f64, 22.], &[2, 1], device).await?,
        }
        .with_grad()?;
        let one = Tensor::from_slice_on(&[1f64], &[1, 1], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let zero = Tensor::from_slice_on(&[0f64], &[1], device)
            .await?
            .to_dtype(dtype)
            .await?;
        let inputs = [x, one.clone(), zero.clone(), one, zero];
        let y = operation::invoke(Mlp::default(), &inputs).await?;
        let actual = backward(&y, None, BackwardMode::Detached).await?;
        let expected = backward(&reference(&inputs).await?, None, BackwardMode::Detached).await?;
        let a = values(actual.get(&inputs[0])?.unwrap()).await?;
        let b = values(expected.get(&inputs[0])?.unwrap()).await?;
        for (a, b) in a.into_iter().zip(b) {
            assert!(a > 0. && b > 0.);
            assert!((a - b).abs() / b <= if dtype == DType::F32 { 2e-5 } else { 2e-11 });
        }
        Ok(())
    }
    async fn contract(device: &Device) -> Result<()> {
        for dtype in [DType::F32, DType::F64] {
            // Every nonempty requested-role subset, including each frozen-weight case.
            for mask in 1..32 {
                case(
                    dtype,
                    device,
                    [3, 2, 4, 2],
                    core::array::from_fn(|i| mask & (1 << i) != 0),
                    true,
                )
                .await?;
            }
            for dims in [[0, 2, 4, 2], [2, 0, 4, 2], [2, 2, 0, 2], [2, 2, 4, 0]] {
                case(dtype, device, dims, [true; 5], false).await?;
            }
            shared(device, dtype).await?;
            saturated(device, dtype).await?;
        }
        captured_mlp(device).await?;
        device.synchronize().await
    }
    #[clumsy_compute_macros::test]
    async fn cpu_all_roles_shared_values_and_empty_domains() -> Result<()> {
        contract(&Device::Cpu).await
    }
    #[cfg(feature = "cuda")]
    #[clumsy_compute_macros::test]
    #[ignore = "requires CUDA built-in images"]
    async fn cuda_all_roles_shared_values_and_empty_domains() -> Result<()> {
        contract(&Device::cuda(0)?).await
    }
    #[cfg(feature = "hip")]
    #[clumsy_compute_macros::test]
    #[ignore = "requires matching HIP built-in images"]
    async fn hip_all_roles_shared_values_and_empty_domains() -> Result<()> {
        contract(&Device::hip(0)?).await
    }
    #[clumsy_compute_macros::test]
    async fn finite_differences_check_all_five_ports_and_first_order_boundary() -> Result<()> {
        let inputs = fixture(DType::F64, [2, 2, 3, 2], &Device::Cpu, false).await?;
        let seed = tensor(DType::F64, &[2, 2], 6, &Device::Cpu, false).await?;
        let report = gradcheck::check(
            Mlp::default,
            &inputs,
            &[seed],
            gradcheck::Options {
                absolute_tolerance: 1e-9,
                relative_tolerance: 1e-6,
                ..Default::default()
            },
        )
        .await?;
        assert_eq!(report.checked_elements, 21);
        println!(
            "MLP_FINITE_DIFFERENCES elements={} max_absolute_error={:.3e}",
            report.checked_elements, report.max_absolute_error
        );
        let inputs = tracked(&inputs, [true; 5])?;
        let op = Mlp::default();
        let calls = op.calls.clone();
        let y = operation::invoke(op, &inputs).await?;
        assert!(backward(&y, None, BackwardMode::Recorded).await.is_err());
        assert_eq!(calls.backward.get(), 0);
        assert!(
            backward(&y, None, BackwardMode::Detached)
                .await?
                .get(&inputs[0])?
                .is_some()
        );
        assert_eq!(calls.backward.get(), 1);
        Ok(())
    }
    #[cfg(all(feature = "cuda", feature = "hip"))]
    #[clumsy_compute_macros::test]
    #[ignore = "requires both native backends"]
    async fn prepared_mlp_returns_gradients_to_original_mixed_owners() -> Result<()> {
        let cuda = Device::cuda(0)?;
        let hip = Device::hip(0)?;
        for target in [&cuda, &hip] {
            let owners = [Device::Cpu, cuda.clone(), hip.clone(), Device::Cpu, cuda.clone()];
            let raw = fixture(DType::F64, [3, 2, 4, 2], &Device::Cpu, true).await?;
            let mut inputs = Vec::with_capacity(raw.len());
            for (value, owner) in raw.into_iter().zip(&owners) {
                inputs.push(value.to_device(owner).await?.with_grad()?);
            }
            let inputs: [Tensor; 5] = inputs.try_into().map_err(|_| anyhow::anyhow!("five inputs"))?;
            let bad = Mlp::default();
            let rejected = bad.calls.clone();
            assert!(operation::invoke(bad, &inputs).await.is_err());
            assert_eq!(rejected.forward.get(), 0);
            let prepared = clumsy_tensor::transfer::prepare_inputs(&inputs, target).await?;
            let prepared = <&[Tensor; 5]>::try_from(prepared.as_ref())
                .cloned()
                .map_err(|_| anyhow::anyhow!("five inputs"))?;
            let op = Mlp::default();
            let calls = op.calls.clone();
            let y = operation::invoke(op, &prepared).await?;
            let expected = reference(&prepared).await?;
            let seed = tensor(DType::F64, &[3, 2], 2, target, false).await?;
            let actual = backward(&y.mul(&seed).await?.sum(.., false).await?, None, BackwardMode::Detached).await?;
            let expected = backward(
                &expected.mul(&seed).await?.sum(.., false).await?,
                None,
                BackwardMode::Detached,
            )
            .await?;
            gradients(&actual, &expected, &inputs, [true; 5]).await?;
            assert_eq!(calls.backward.get(), 1);
        }
        Ok(())
    }
}
