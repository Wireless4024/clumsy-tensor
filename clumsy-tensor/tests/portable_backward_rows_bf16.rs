#![cfg(any(feature = "cuda", feature = "hip"))]

use clumsy_compute::{
    TypedKernel,
    launch::{
        LaunchContext,
        LaunchDecision,
        PlanResult,
    },
    memory::Global,
};
use clumsy_kernels::{
    REDUCE,
    reduce::{
        PreparedReduce,
        backward::bf16::{
            rows::{
                SoftmaxArgs,
                clumsy_softmax_backward_bf16,
                softmax_plan,
            },
            softmax_output::{
                Args as SoftmaxOutputArgs,
                clumsy_softmax_backward_bf16_f32_output,
                plan as softmax_output_plan,
            },
        },
    },
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    DType,
    Device,
    DynLayout,
    Result,
    Tensor,
    TensorMut,
    operation::kernel::Kernel,
};

async fn same(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(
        actual.layout().dims().collect::<Vec<_>>(),
        expected.layout().dims().collect::<Vec<_>>()
    );
    assert_eq!(actual.numel(), expected.numel());
    let a = actual
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    let e = expected
        .detach()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?;
    for (index, (&a, &e)) in a.as_slice::<f32>()?.iter().zip(e.as_slice::<f32>()?.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{index}: {a} != NaN");
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "{index}: {a} != {e}");
        }
    }
    Ok(())
}

async fn make(values: &[f32], shape: &[usize], narrow: bool, strided: bool, device: &Device) -> Result<Tensor> {
    let data = if strided {
        let mut v = vec![99.];
        for &x in values {
            v.extend([x, 99.]);
        }
        v
    } else {
        values.to_vec()
    };
    let value = if narrow {
        Tensor::from_slice_on(
            &data.iter().copied().map(BF16::from_f32).collect::<Vec<_>>(),
            &[data.len()],
            device,
        )
        .await?
    } else {
        Tensor::from_slice_on(&data, &[data.len()], device).await?
    };
    if strided {
        let strides = (0..shape.len())
            .map(|i| 2 * shape[i + 1..].iter().product::<usize>())
            .collect::<Vec<_>>();
        value.view(DynLayout::strided(shape, &strides)?, 1)
    } else {
        value.reshape(shape)
    }
}

async fn dense_offset(values: &[f32], shape: &[usize], narrow: bool, origin: usize, device: &Device) -> Result<Tensor> {
    let mut data = vec![37.; origin];
    data.extend_from_slice(values);
    data.push(37.);
    make(&data, &[data.len()], narrow, false, device)
        .await?
        .view(DynLayout::contiguous(shape)?, origin)
}

async fn softmax_reference(p: &Tensor, g: &Tensor) -> Result<Tensor> {
    let p = p.detach().to_dtype(g.dtype()).await?;
    let terms = p.mul(g).await?.to_dtype(DType::F32).await?;
    let dot = terms.sum(clumsy_tensor::D::Minus1, true).await?;
    terms
        .sub(&p.to_dtype(DType::F32).await?.mul(&dot).await?)
        .await?
        .to_dtype(g.dtype())
        .await
}

fn limited_softmax(a: &SoftmaxArgs, w: &(), context: &LaunchContext<'_>) -> PlanResult {
    let mut decision = softmax_plan(a, w, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        plan.config.workgroup_count[0] = 1;
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

async fn raw_softmax(p: &Tensor, g: &Tensor, device: &Device) -> Result<Tensor> {
    let p = p.detach().contiguous().await?;
    let g = g.detach().contiguous().await?;
    let cols = p.layout().dim(p.layout().rank() - 1);
    let rows = p.numel() / cols;
    let mut out = TensorMut::full(BF16::from_f32(37.), &[p.numel() + 2], device).await?;
    let original = clumsy_softmax_backward_bf16::TYPED;
    // Preserve complete waves and block width; require multiple grid-stride rows.
    let entry = unsafe { TypedKernel::from_raw(original.code(), Some(limited_softmax)) };
    let kernel = Kernel::new(device, &REDUCE, &entry);
    let mut outputs = [&mut out];
    let mut call = unsafe {
        kernel
            .prepare_into(&[&p, &g], &mut outputs, &[], &(), |p, o, _| {
                Ok(SoftmaxArgs {
                    values: Global::new(p[0].dense::<BF16>()?),
                    grad: Global::new(p[1].dense::<BF16>()?),
                    output: Global::new_mut(o[0].dense::<BF16>()?.add(1)),
                    rows: rows as u64,
                    cols: cols as u64,
                })
            })
            .await?
    };
    call.run()?;
    assert!(call.time(2)?.elapsed_ms > 0.);
    drop(call);
    let host = out
        .as_tensor()
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?;
    let a = host.as_slice::<f32>()?;
    assert_eq!((a[0], a[p.numel() + 1]), (37., 37.));
    out.into_tensor().view(p.layout().clone(), 1)
}

fn limited_output(a: &SoftmaxOutputArgs, w: &(), context: &LaunchContext<'_>) -> PlanResult {
    let mut decision = softmax_output_plan(a, w, context)?;
    if let LaunchDecision::Run(plan) = &mut decision {
        plan.config.workgroup_count[0] = 1;
        context.validate(&plan.config)?;
    }
    Ok(decision)
}

async fn check_output_finalizer(device: &Device) -> Result<()> {
    let (rows, cols) = (33, 129);
    let n = rows * cols;
    let mut p = (0..n).map(|i| (i % 9) as f32 / 16.).collect::<Vec<_>>();
    let mut t = (0..n).map(|i| ((i * 7 % 31) as f32 - 15.) / 13.7).collect::<Vec<_>>();
    let mut d = (0..rows).map(|i| (i as f32 - 11.) / 7.3).collect::<Vec<_>>();
    p[0] = 129. / 256.;
    t[0] = p[0] + f32::from_bits(0x3380_0000);
    d[0] = f32::from_bits(0x3f80_0001);
    p[1] = 0.;
    t[1] = -0.;
    p[2] = f32::NAN;
    p[3] = f32::INFINITY;
    d[1] = f32::INFINITY;
    d[2] = f32::NAN;
    let p = dense_offset(&p, &[rows, cols], false, 1, device).await?;
    let t = dense_offset(&t, &[rows, cols], false, 2, device).await?;
    let d = dense_offset(&d, &[rows, 1], false, 3, device).await?;
    let expected = t.sub(&p.mul(&d).await?).await?;
    let mut out = TensorMut::full(37f32, &[n + 4], device).await?;
    let original = clumsy_softmax_backward_bf16_f32_output::TYPED;
    // SAFETY: retain the legal block width and require linear grid-stride reuse.
    let entry = unsafe { TypedKernel::from_raw(original.code(), Some(limited_output)) };
    let kernel = Kernel::new(device, &REDUCE, &entry);
    let mut outputs = [&mut out];
    // SAFETY: the independently offset inputs span each dense extent; output is
    // disjoint and its two-element prefix/suffix guards remain outside the packet.
    unsafe {
        kernel
            .write_into(&[&p, &t, &d], &mut outputs, &[], &(), |p, o, _| {
                Ok(SoftmaxOutputArgs {
                    values: Global::new(p[0].dense::<f32>()?),
                    terms: Global::new(p[1].dense::<f32>()?),
                    dot: Global::new(p[2].dense::<f32>()?),
                    output: Global::new_mut(o[0].dense::<f32>()?.add(2)),
                    rows: rows as u64,
                    cols: cols as u64,
                })
            })
            .await?;
    }
    let host = out.as_tensor().to_device(&Device::Cpu).await?;
    let values = host.as_slice::<f32>()?;
    assert_eq!(&values[..2], &[37.; 2]);
    assert_eq!(&values[n + 2..], &[37.; 2]);
    // A contracted FMA would give -2^-31, rather than this positive zero.
    assert_eq!(values[2].to_bits(), 0);
    same(&out.into_tensor().view(p.layout().clone(), 2)?, &expected).await
}

async fn check(device: &Device) -> Result<()> {
    check_output_finalizer(device).await?;
    let gpu = match device {
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => d.gpu(),
        #[cfg(feature = "hip")]
        Device::Hip(d) => d.gpu(),
        _ => unreachable!("native BF16 row qualification"),
    };
    for (shape, admitted) in [
        (vec![16, 128], true),
        (vec![17, 129], true),
        (vec![17, 130], true),
        (vec![17, 131], true),
        (vec![15, 128], false),
        (vec![16, 127], false),
        (vec![16, 8160], true),
        (vec![16, 8161], false),
        (vec![1, 129], false),
        (vec![17, 1], false),
        (vec![2, 21, 129], false),
        (vec![1, 17, 129], true),
    ] {
        let n = shape.iter().product::<usize>();
        let mut target = shape.clone();
        *target.last_mut().unwrap() = 1;
        let plan = PreparedReduce::new(&DynLayout::contiguous(&shape)?, &target)?.column_sum_plan::<f32>(gpu);
        assert_eq!(plan.is_some_and(|p| p.is_subgroup_input()), admitted, "{shape:?}");
        let data = (0..n).map(|i| ((i % 23) as f32 - 11.) / 8.).collect::<Vec<_>>();
        let seeds = (0..n).map(|i| ((i % 17) as f32 - 8.) / 4.).collect::<Vec<_>>();
        for dtype in [DType::BF16, DType::F32] {
            let x = make(&data, &shape, true, true, device).await?.with_grad_dtype(dtype)?;
            let g = make(&seeds, &shape, dtype == DType::BF16, true, device).await?;
            let y = x.softmax(-1).await?;
            let expected = softmax_reference(&y, &g).await?;
            let grads = backward(&y, Some(&g), BackwardMode::Detached).await?;
            same(grads.get(&x)?.unwrap(), &expected).await?;
            if admitted && dtype == DType::BF16 {
                let raw = raw_softmax(&y, &g, device).await?;
                same(&raw, &expected).await?;
            }
        }
    }
    let shape = [17, 129];
    let data = (0..17 * 129).map(|i| ((i % 23) as f32 - 11.) / 8.).collect::<Vec<_>>();
    let seeds = (0..17 * 129).map(|i| ((i % 17) as f32 - 8.) / 4.).collect::<Vec<_>>();
    // Contiguous views retain independent pointer origins instead of packing.
    for dtype in [DType::BF16, DType::F32] {
        let g = dense_offset(&seeds, &shape, dtype == DType::BF16, 2, device).await?;
        let p = dense_offset(&vec![1. / 129.; 17 * 129], &shape, true, 1, device).await?;
        if dtype == DType::BF16 {
            let actual = raw_softmax(&p, &g, device).await?;
            same(&actual, &softmax_reference(&p, &g).await?).await?;
        }
    }
    // Preserve exceptional classifications and tiny products on the native path.
    let mut special = vec![0.; 17 * 129];
    special[0] = f32::NAN;
    special[129] = f32::INFINITY;
    special[258] = f32::NEG_INFINITY;
    special[387] = f32::INFINITY;
    special[388] = f32::NEG_INFINITY;
    special[516] = -0.;
    special[645] = 1e-38;
    for dtype in [DType::BF16, DType::F32] {
        let x = make(&data, &shape, true, false, device).await?.with_grad_dtype(dtype)?;
        let g = make(&special, &shape, dtype == DType::BF16, false, device).await?;
        let p = x.softmax(-1).await?;
        let grads = backward(&p, Some(&g), BackwardMode::Detached).await?;
        same(grads.get(&x)?.unwrap(), &softmax_reference(&p, &g).await?).await?;
    }
    for shape in [[0, 129], [3, 0]] {
        for dtype in [DType::BF16, DType::F32] {
            let x = make(&[], &shape, true, false, device).await?.with_grad_dtype(dtype)?;
            let g = make(&[], &shape, dtype == DType::BF16, false, device).await?;
            let softmax = backward(&x.softmax(-1).await?, Some(&g), BackwardMode::Detached).await?;
            same(softmax.get(&x)?.unwrap(), &g).await?;
        }
    }
    let x = make(&data, &shape, true, false, device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let g = make(&[0.37], &[1], false, false, device)
        .await?
        .view(DynLayout::strided(&shape, &[0, 0])?, 0)?;
    let y = x.softmax(-1).await?;
    let grads = backward(&y, Some(&g), BackwardMode::Detached).await?;
    same(grads.get(&x)?.unwrap(), &softmax_reference(&y, &g).await?).await?;

    // Exact schedule witness: logical32 vector-four accumulation preserves +1.
    let shape = [17, 256];
    let logits = vec![0.; 17 * 256];
    let mut seeds = vec![0.; 17 * 256];
    seeds[0] = 4294967296.;
    seeds[32] = 256.;
    seeds[128] = -4294967296.;
    for dtype in [DType::BF16, DType::F32] {
        let x = make(&logits, &shape, true, false, device)
            .await?
            .with_grad_dtype(dtype)?;
        let g = make(&seeds, &shape, dtype == DType::BF16, false, device).await?;
        let y = x.softmax(-1).await?;
        let grads = backward(&y, Some(&g), BackwardMode::Detached).await?;
        same(grads.get(&x)?.unwrap(), &softmax_reference(&y, &g).await?).await?;
        let dx = grads
            .get(&x)?
            .unwrap()
            .to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?;
        assert_eq!(dx.as_slice::<f32>()?[1], -1. / 256.);
        assert!(backward(&y, Some(&g), BackwardMode::Recorded).await.is_err());
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA reduce/data/binary images"]
async fn cuda_bf16_rows_preserve_materialized_contracts() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Cuda(_)));
    check(&device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP reduce/data/binary images"]
async fn hip_bf16_rows_preserve_materialized_contracts() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Hip(_)));
    check(&device).await
}
