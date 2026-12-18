// Reference values are exact BF16 dyadic fractions written in full; truncating digits would hide that.
#![allow(clippy::excessive_precision)]
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::loss::{
    Reduction,
    cross_entropy,
};
use clumsy_tensor::operation::shape;
use clumsy_tensor::{
    BF16,
    Clamp,
    DType,
    Device,
    Result,
    Tensor,
    operation::normalization::rms_norm,
};

async fn close(value: &Tensor, expected: &[f32]) -> Result<()> {
    let value = value.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    assert_eq!(value.numel(), expected.len());
    for (index, (&actual, &expected)) in value.as_slice::<f32>()?.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
            "{index}: {actual} != {expected}"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_sigmoid_and_neg_use_stored_output_and_declared_cotangents() -> Result<()> {
    use clumsy_compute::ops::{
        Sigmoid,
        SigmoidVariant,
        UnaryBackward,
    };
    let device = Device::from_env()?;
    let inputs = [-4., -1., 0., 1., 4.];
    let seeds = [1.003f32, -2.007, 0., 0.503, 8.031];
    for variant in [SigmoidVariant::Native, SigmoidVariant::Accurate] {
        let op = Sigmoid::new(variant);
        for dtype in [DType::BF16, DType::F32] {
            let x = Tensor::from_slice_on(&inputs.map(BF16::from_f32).repeat(2), &[2, 5], &device)
                .await?
                .permute(&[1, 0])?
                .with_grad_dtype(dtype)?;
            let y = x.apply(op).await?;
            let output = y.detach().to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
            let y = y.neg().await?;
            let seed = Tensor::from_slice_on(&seeds.repeat(2), &[2, 5], &device)
                .await?
                .to_dtype(dtype)
                .await?
                .permute(&[1, 0])?;
            let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
            let gradient = gradients.get(&x)?.unwrap();
            assert_eq!(gradient.dtype(), dtype);
            assert!(gradient.device().same_device(&x.device()));
            let expected = inputs
                .iter()
                .flat_map(|x| [x; 2])
                .zip(output.as_slice::<f32>()?.iter())
                .zip(seeds.into_iter().flat_map(|g| [g; 2]))
                .map(|((&x, &y), g)| {
                    let g = if dtype == DType::BF16 {
                        BF16::from_f32(g).to_f32()
                    } else {
                        g
                    };
                    let value = <Sigmoid as UnaryBackward<f32>>::backward(&op, x, y, -g);
                    if dtype == DType::BF16 {
                        BF16::from_f32(value).to_f32()
                    } else {
                        value
                    }
                })
                .collect::<Vec<_>>();
            close(gradient, &expected).await?;
            assert!(backward(&y, Some(&seed), BackwardMode::Recorded).await.is_err());
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_scalar_chain_keeps_forward_bits_and_declared_gradient() -> Result<()> {
    let device = Device::from_env()?;
    let data = Tensor::from_slice_on(&[-2., -1., 0., 1., 2.].map(BF16::from_f32), &[5], &device).await?;
    async fn forward(x: &Tensor) -> Result<Tensor> {
        let half = BF16::from_f32(0.5);
        x.mul_scalar(half)
            .await?
            .add_scalar(half)
            .await?
            .apply(Clamp::new(BF16::ZERO, BF16::ONE)?)
            .await
    }
    let plain = forward(&data).await?.to_device(&Device::Cpu).await?;
    for dtype in [DType::BF16, DType::F32] {
        let x = data.with_grad_dtype(dtype)?;
        let y = forward(&x).await?;
        assert_eq!(
            y.to_device(&Device::Cpu).await?.as_slice::<BF16>()?,
            plain.as_slice::<BF16>()?
        );
        let seed = Tensor::from_slice_on(&[1.003f32; 5], &[5], &device)
            .await?
            .to_dtype(dtype)
            .await?;
        let grads = backward(&y, Some(&seed), BackwardMode::Detached).await?;
        let dx = grads.get(&x)?.unwrap();
        assert_eq!(dx.dtype(), dtype);
        let g = if dtype == DType::BF16 { 1.0 } else { 1.003 };
        close(dx, &[0., g / 2., g / 2., g / 2., 0.]).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_mixed_binary_and_cat_return_each_parents_dtype() -> Result<()> {
    let device = Device::from_env()?;
    let data = Tensor::from_slice_on(&[1., 2., 4.].map(BF16::from_f32), &[3], &device).await?;
    let scalar = Tensor::from_slice_on(&[BF16::from_f32(2.)], &[1], &device).await?;
    for (a, b) in [(DType::BF16, DType::F32), (DType::F32, DType::BF16)] {
        let x = data.with_grad_dtype(a)?;
        let r = scalar.with_grad_dtype(b)?;
        for (y, dx, dr) in [
            (x.div(&r).await?, [0.5, 0.5, 0.5], -1.75),
            (x.maximum(&r).await?, [0., 0.5, 1.], 1.5),
            (x.minimum(&r).await?, [1., 0.5, 0.], 1.5),
        ] {
            let grads = backward(
                &y,
                Some(&Tensor::from_slice_on(&[1f32; 3], &[3], &device).await?),
                BackwardMode::Detached,
            )
            .await?;
            let gx = grads.get(&x)?.unwrap();
            let gr = grads.get(&r)?.unwrap();
            assert_eq!((gx.dtype(), gr.dtype()), (a, b));
            close(gx, &dx).await?;
            close(gr, &[dr]).await?;
        }
        let y = shape::cat(&[&x, &r, &r], 0).await?;
        let grad = Tensor::from_slice_on(&[1., 2., 3., 4., 5.003f32], &[5], &device).await?;
        let grads = backward(&y, Some(&grad), BackwardMode::Detached).await?;
        let gx = grads.get(&x)?.unwrap();
        let gr = grads.get(&r)?.unwrap();
        assert_eq!((gx.dtype(), gr.dtype()), (a, b));
        close(gx, &[1., 2., 3.]).await?;
        close(gr, &[if b == DType::BF16 { 9. } else { 9.003 }]).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn mixed_add_matches_cast_chain_cotangents_after_broadcast() -> Result<()> {
    let device = Device::from_env()?;
    let base = Tensor::from_slice_on(&[1., -2.].map(BF16::from_f32), &[2, 1], &device).await?;
    let update = Tensor::from_slice_on(&[0.00392f32, 2.1], &[1, 2], &device)
        .await?
        .with_grad_dtype(DType::F32)?;
    let seed = Tensor::from_slice_on(&[1., 0.00390625, -0.25, 3.].map(BF16::from_f32), &[2, 2], &device).await?;
    for dtype in [DType::BF16, DType::F32, DType::F64] {
        let base = base.with_grad_dtype(dtype)?;
        let sum = base.add(&update).await?;
        assert_eq!(sum.gradient_spec().unwrap().dtype(), DType::BF16);
        let reference = base
            .to_dtype(DType::F32)
            .await?
            .add(&update)
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let actual = backward(&sum, Some(&seed), BackwardMode::Detached).await?;
        let expected = backward(&reference, Some(&seed), BackwardMode::Detached).await?;
        for parent in [&base, &update] {
            let got = actual.get(parent)?.unwrap();
            let want = expected.get(parent)?.unwrap();
            assert_eq!(got.dtype(), want.dtype());
            assert_eq!(to_le_bytes(got).await?, to_le_bytes(want).await?);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_where_routes_broadcast_gradients_to_each_branch() -> Result<()> {
    let device = Device::from_env()?;
    let mask = Tensor::from_slice_on(&[1u8, 0, 2], &[3, 1], &device).await?;
    let scalar = Tensor::from_slice_on(&[BF16::ONE], &[], &device).await?;
    let row = Tensor::from_slice_on(&[2., 3.].map(BF16::from_f32), &[1, 2], &device).await?;
    let seed = Tensor::from_slice_on(&[256f32, 1., 1.003, -2.003, -256., 1.], &[3, 2], &device).await?;
    for (da, db) in [
        (DType::BF16, DType::BF16),
        (DType::F32, DType::BF16),
        (DType::BF16, DType::F32),
    ] {
        let a = scalar.with_grad_dtype(da)?;
        let b = row.with_grad_dtype(db)?;
        let y = mask.where_cond(&a, &b).await?;
        close(&y, &[1., 1., 2., 3., 1., 1.]).await?;
        let g = if da == db {
            seed.to_dtype(da).await?
        } else {
            seed.clone()
        };
        let grads = backward(&y, Some(&g), BackwardMode::Detached).await?;
        let ga = grads.get(&a)?.unwrap();
        let gb = grads.get(&b)?.unwrap();
        assert_eq!((ga.dtype(), gb.dtype()), (da, db));
        close(ga, &[2.]).await?;
        close(gb, if db == DType::F32 { &[1.003, -2.003] } else { &[1., -2.] }).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_index_gradients_accumulate_before_rounding() -> Result<()> {
    let device = Device::from_env()?;
    let ids = Tensor::from_slice_on(&[2u32, 0, 2, 2, u32::MAX], &[1, 5], &device).await?;
    let round = |x: f32, dtype| {
        if dtype == DType::BF16 {
            BF16::from_f32(x).to_f32()
        } else {
            x
        }
    };
    for dtype in [DType::BF16, DType::F32] {
        let x = Tensor::from_slice_on(&[BF16::from_f32(1.); 6], &[2, 3], &device)
            .await?
            .with_grad_dtype(dtype)?;
        let seed = Tensor::from_slice_on(
            &[256f32, 0.113, 1., -256., f32::NAN].map(|x| [x, 0.]).concat(),
            &[5, 2],
            &device,
        )
        .await?
        .to_dtype(dtype)
        .await?
        .permute(&[1, 0])?
        .narrow(0, 0, 1)?;
        let gradients = backward(&x.gather(&ids, 1).await?, Some(&seed), BackwardMode::Detached).await?;
        let dx = gradients.get(&x)?.unwrap();
        assert_eq!(dx.dtype(), dtype);
        close(dx, &[round(0.113, dtype), 0., 1., 0., 0., 0.]).await?;
    }
    for (source_dtype, base_dtype) in [
        (DType::BF16, DType::BF16),
        (DType::F32, DType::F32),
        (DType::BF16, DType::F32),
        (DType::F32, DType::BF16),
    ] {
        let x = Tensor::from_slice_on(&[BF16::from_f32(1.); 5], &[1, 5], &device)
            .await?
            .with_grad_dtype(source_dtype)?;
        let base = Tensor::from_slice_on(&[BF16::from_f32(1.); 3], &[1, 3], &device)
            .await?
            .with_grad_dtype(base_dtype)?;
        for overwrite in [false, true] {
            let y = if overwrite {
                base.scatter(&ids, &x, 1).await?
            } else {
                base.scatter_add(&ids, &x, 1).await?
            };
            let dtype = y.gradient_spec().unwrap().dtype();
            // 3.141 is an arbitrary seed near pi, not an approximation of the constant.
            #[allow(clippy::approx_constant)]
            let seed = [1.003f32, -2.007, 3.141].map(|x| round(x, dtype));
            let g = Tensor::from_slice_on(&seed, &[1, 3], &device)
                .await?
                .to_dtype(dtype)
                .await?;
            let gradients = backward(&y, Some(&g), BackwardMode::Detached).await?;
            let dx = gradients.get(&x)?.unwrap();
            let db = gradients.get(&base)?.unwrap();
            assert_eq!(dx.dtype(), source_dtype);
            assert_eq!(db.dtype(), base_dtype);
            let dx_expected = if overwrite {
                [0., seed[0], 0., seed[2], 0.]
            } else {
                [seed[2], seed[0], seed[2], seed[2], 0.]
            };
            let db_expected = if overwrite { [0., seed[1], 0.] } else { seed };
            close(dx, &dx_expected.map(|x| round(x, source_dtype))).await?;
            close(db, &db_expected.map(|x| round(x, base_dtype))).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_rms_gradients_keep_f32_stages_and_mixed_contracts() -> Result<()> {
    use clumsy_compute::ops::{
        Policy,
        Rsqrt,
        UnaryOp,
    };
    let device = Device::from_env()?;
    let values = [
        -0.7f32, 0.11, 0.3, -0.25, 0.53, 0.77, -0.19, 0.27, 0.91, -0.31, 0.43, 0.67,
    ]
    .map(BF16::from_f32);
    let weights = [0.3f32, 0.6, -0.9, 0.14].map(BF16::from_f32);
    let seeds = [
        1.003f32, -0.113, 0.777, 0.503, -2.007, 0.333, 0.117, -1.031, 0.931, 0.611, 0.713, -0.917,
    ];
    let round = |x: f32, dtype| {
        if dtype == DType::BF16 {
            BF16::from_f32(x).to_f32()
        } else {
            x
        }
    };
    for (input_dtype, weight_dtype) in [
        (DType::BF16, DType::BF16),
        (DType::F32, DType::F32),
        (DType::BF16, DType::F32),
        (DType::F32, DType::BF16),
    ] {
        let x = Tensor::from_slice_on(&values, &[4, 3], &device)
            .await?
            .permute(&[1, 0])?
            .with_grad_dtype(input_dtype)?;
        let w = Tensor::from_slice_on(&weights, &[4], &device)
            .await?
            .with_grad_dtype(weight_dtype)?;
        let y = rms_norm(&x, &w, 1e-6).await?;
        let dtype = y.gradient_spec().unwrap().dtype();
        let g = Tensor::from_slice_on(&seeds, &[4, 3], &device)
            .await?
            .to_dtype(dtype)
            .await?
            .permute(&[1, 0])?;
        let gradients = backward(&y, Some(&g), BackwardMode::Detached).await?;
        let mut dx = [0f32; 12];
        let mut dw = [0f32; 4];
        for row in 0..3 {
            let x = core::array::from_fn::<_, 4, _>(|col| values[col * 3 + row].to_f32());
            let g = core::array::from_fn::<_, 4, _>(|col| round(seeds[col * 3 + row], dtype));
            let inverse = Rsqrt(Policy::Full).scalar(x.iter().map(|x| x * x).sum::<f32>() / 4. + 1e-6);
            let scaled = core::array::from_fn::<_, 4, _>(|col| round(g[col] * weights[col].to_f32(), dtype));
            let projection = (0..4).map(|col| scaled[col] * x[col]).sum::<f32>();
            let variance = ((inverse * inverse) * inverse) * -0.5f32 * projection;
            for col in 0..4 {
                dw[col] += round(g[col] * BF16::from_f32(x[col] * inverse).to_f32(), dtype);
                dx[row * 4 + col] = round(scaled[col] * inverse + (variance / 4.) * (x[col] * 2.), input_dtype);
            }
        }
        let actual_dx = gradients.get(&x)?.unwrap();
        let actual_dw = gradients.get(&w)?.unwrap();
        assert_eq!(actual_dx.dtype(), input_dtype);
        assert_eq!(actual_dw.dtype(), weight_dtype);
        close(actual_dx, &dx).await?;
        close(actual_dw, &dw.map(|x| round(x, weight_dtype))).await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_arithmetic_rounds_before_broadcast_reduction() -> Result<()> {
    let device = Device::from_env()?;
    let values = [-0.7f32, 0.11, 0.3, -0.25, 0.53, 0.77].map(BF16::from_f32);
    let weights = [0.3f32, -0.9, 0.14].map(BF16::from_f32);
    let seeds = [1.003f32, -0.113, 0.777, 0.503, -2.007, 0.333];
    let round = |x: f32, dtype| {
        if dtype == DType::BF16 {
            BF16::from_f32(x).to_f32()
        } else {
            x
        }
    };
    for (lhs_dtype, rhs_dtype) in [
        (DType::BF16, DType::BF16),
        (DType::F32, DType::F32),
        (DType::BF16, DType::F32),
        (DType::F32, DType::BF16),
    ] {
        let x = Tensor::from_slice_on(&values, &[3, 2], &device)
            .await?
            .permute(&[1, 0])?
            .with_grad_dtype(lhs_dtype)?;
        let w = Tensor::from_slice_on(&weights, &[3], &device)
            .await?
            .with_grad_dtype(rhs_dtype)?;
        for kind in 0..3 {
            let y = match kind {
                0 => x.add(&w).await?,
                1 => x.sub(&w).await?,
                _ => x.mul(&w).await?,
            };
            let dtype = y.gradient_spec().unwrap().dtype();
            let g = Tensor::from_slice_on(&seeds, &[3, 2], &device)
                .await?
                .to_dtype(dtype)
                .await?
                .permute(&[1, 0])?;
            let gradients = backward(&y, Some(&g), BackwardMode::Detached).await?;
            let mut dx = [0f32; 6];
            let mut dw = [0f32; 3];
            for row in 0..2 {
                for col in 0..3 {
                    let seed = round(seeds[col * 2 + row], dtype);
                    dx[row * 3 + col] = round(
                        round(if kind == 2 { seed * weights[col].to_f32() } else { seed }, dtype),
                        lhs_dtype,
                    );
                    dw[col] += round(
                        match kind {
                            0 => seed,
                            1 => -seed,
                            _ => seed * values[col * 2 + row].to_f32(),
                        },
                        dtype,
                    );
                }
            }
            close(gradients.get(&x)?.unwrap(), &dx).await?;
            close(gradients.get(&w)?.unwrap(), &dw.map(|x| round(x, rhs_dtype))).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bf16_embedding_norm_gating_projection_and_masked_loss() -> Result<()> {
    let device = Device::from_env()?;
    // PyTorch 2.13.0+cu130 (cf30153c4c131c8164ee7798e5022d810682e2cb).
    // Identical BF16 input bits give these outputs on CPU and CUDA:
    // x=p[[0,2,0]]; n=w*(x.float()*rsqrt(mean(x.float()**2)+1e-6)).bfloat16();
    // logits=(x+silu(n)*n)@m.T; loss=cross_entropy(logits.float(),[1,-100,2]).
    let p = (0..16)
        .map(|i| BF16::from_f32((i % 7 - 3) as f32 / 7.))
        .collect::<Vec<_>>();
    let m = (0..16)
        .map(|i| BF16::from_f32((i % 11 - 5) as f32 / 11.))
        .collect::<Vec<_>>();
    let p = Tensor::from_slice_on(&p, &[4, 4], &device)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let m = Tensor::from_slice_on(&m, &[4, 4], &device)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let w = Tensor::from_slice_on(&[0.3f32, 0.6, -0.9, 0.14].map(BF16::from_f32), &[4], &device)
        .await?
        .with_grad_dtype(DType::BF16)?;
    let ids = Tensor::from_slice_on(&[0u32, 2, 0], &[3], &device).await?;
    let x = p.index_select(&ids, 0).await?;
    let n = rms_norm(&x, &w, 1e-6).await?;
    close(
        &n,
        &[
            -0.482421875,
            -0.64453125,
            0.48046875,
            0.,
            -0.490234375,
            -0.490234375,
            0.,
            0.11376953125,
            -0.482421875,
            -0.64453125,
            0.48046875,
            0.,
        ],
    )
    .await?;
    let h = x.add(&n.silu().await?.mul(&n).await?).await?;
    let logits = h.matmul(&m.permute(&[1, 0])?, None).await?;
    assert_eq!(logits.gradient_spec().unwrap().dtype(), DType::BF16);
    close(
        &logits,
        &[
            0.2060546875,
            0.0308837890625,
            -0.14453125,
            0.162109375,
            0.07958984375,
            0.044677734375,
            -0.1396484375,
            0.07080078125,
            0.2060546875,
            0.0308837890625,
            -0.14453125,
            0.162109375,
        ],
    )
    .await?;
    let loss = cross_entropy(
        &logits.to_dtype(DType::F32).await?,
        &Tensor::from_slice_on(&[1u32, u32::MAX, 2], &[3], &device).await?,
        -1,
        Reduction::Mean,
    )
    .await?;
    close(&loss, &[1.5158114433288574]).await?;
    let grads = backward(&loss, None, BackwardMode::Detached).await?;
    for parameter in [&p, &w, &m] {
        assert_eq!(grads.get(parameter)?.unwrap().dtype(), DType::BF16);
    }
    close(
        grads.get(&p)?.unwrap(),
        &[
            -0.482421875,
            -0.2578125,
            0.2421875,
            0.01171875,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
        ],
    )
    .await?;
    close(grads.get(&w)?.unwrap(), &[-0.14453125, -0.107421875, 0.099609375, 0.]).await?;
    close(
        grads.get(&m)?.unwrap(),
        &[
            -0.0966796875,
            -0.040771484375,
            0.,
            0.,
            0.08837890625,
            0.037109375,
            0.,
            0.,
            0.10107421875,
            0.04248046875,
            0.,
            0.,
            -0.0927734375,
            -0.0390625,
            0.,
            0.,
        ],
    )
    .await?;
    assert!(backward(&loss, None, BackwardMode::Recorded).await.is_err());
    let wide = Tensor::from_slice_on(&[0.37f32, -0.41], &[2], &device)
        .await?
        .with_grad()?;
    let narrow = wide.to_dtype(DType::BF16).await?;
    assert_eq!(narrow.gradient_spec().unwrap().dtype(), DType::BF16);
    close(
        backward(&narrow.to_dtype(DType::F32).await?, None, BackwardMode::Detached)
            .await?
            .get(&wide)?
            .unwrap(),
        &[1., 1.],
    )
    .await?;
    Ok(())
}
