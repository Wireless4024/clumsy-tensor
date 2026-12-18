use super::super::split_qkv;
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::{
    BF16,
    Device,
    Result,
    Tensor,
};

async fn check_qkv(device: &Device) -> Result<()> {
    // Both head orders, including unequal key/value widths, offset views,
    // a partial workgroup, no expansion and a grid-stride revisit.
    for (n, kh, copies, kd, vd) in [
        (1, 16, 3, 128, 128),
        (5, 3, 2, 7, 11),
        (2, 4, 1, 5, 3),
        (17, 16, 3, 128, 128),
    ] {
        let vh = kh * copies;
        let k = kh * kd;
        let width = 2 * k + vh * vd;
        let mut seed = 127u32;
        let data: Box<[_]> = (0..=n * width)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                BF16::from_f32((seed as i32) as f32 / 268435456.)
            })
            .collect();
        let input = Tensor::from_slice_on(&data, &[data.len()], device)
            .await?
            .narrow(0, 1, n * width)?
            .reshape(&[1, n, width])?;
        let mixed = input.silu().await?;
        for ([a, b], [ar, br]) in [([kh, 1], [kh, copies]), ([1, kh], [copies, kh])] {
            let (q, key, v) = split_qkv(&input, [a, b, kd], [vh, vd], Some(Default::default())).await?;
            for (start, actual) in [(0, q), (k, key), (2 * k, v)] {
                let dim = if start == 2 * k { vd } else { kd };
                let shape = [1, n, vh, dim];
                let expected = if start == 2 * k {
                    mixed.narrow(2, start, vh * vd)?.contiguous().await?
                } else {
                    mixed
                        .narrow(2, start, k)?
                        .contiguous()
                        .await?
                        .reshape(&[n, a, b, kd])?
                        .broadcast_as(&[n, ar, br, kd])?
                        .contiguous()
                        .await?
                };
                assert!(actual.layout().dims().eq(shape) && actual.layout().is_contiguous());
                let expected = expected.reshape(&shape)?.to_device(&Device::Cpu).await?;
                let actual = actual.to_device(&Device::Cpu).await?;
                let expected = expected.as_slice::<BF16>()?;
                let actual = actual.as_slice::<BF16>()?;
                assert_eq!(actual.len(), expected.len());
                for (i, (x, y)) in actual.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{shape:?} heads [{a},{b}] start {start}, element {i}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn cpu_delta_silu_qkv() -> Result<()> {
    check_qkv(&Device::Cpu).await?;
    let x = Tensor::from_slice(&[BF16::from_f32(0.); 18], &[1, 3, 6])?;
    let silu = Some(Default::default());
    let tracked = x.with_grad()?;
    let (q, _, _) = split_qkv(&tracked, [1, 1, 2], [1, 2], silu).await?;
    assert!(
        backward(&q, None, BackwardMode::Detached)
            .await?
            .get(&tracked)?
            .is_some()
    );
    let strided = x.transpose(1, 2)?;
    assert_eq!(
        split_qkv(&strided, [1, 1, 1], [1, 1], silu).await?.0.shape(),
        [1, 6, 1, 1]
    );
    assert!(split_qkv(&x, [2, 1, 1], [1, 2], silu).await.is_err());
    assert!(split_qkv(&x, [1, 1, 2], [1, 3], silu).await.is_err());
    let packed = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6., 7., 8.], &[1, 1, 8])?;
    for (heads, expected) in [([1, 2, 1], [1., 2., 1., 2.]), ([2, 1, 1], [1., 1., 2., 2.])] {
        let (q, _, v) = split_qkv(&packed, heads, [4, 1], None).await?;
        assert_eq!(q.as_slice::<f32>()?, &expected);
        assert_eq!(v.as_slice::<f32>()?, &[5., 6., 7., 8.]);
    }
    let captured = clumsy_tensor::capture::with_capture(async {
        clumsy_tensor::capture::input("packed", &x)?;
        Ok(split_qkv(&x, [1, 1, 2], [1, 2], silu).await?.0)
    })
    .await;
    assert!(captured.is_err(), "narrow rejects capture");
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_DEVICE and supply transformer, data and unary images"]
async fn native_delta_silu_qkv() -> Result<()> {
    let device = Device::from_env()?;
    assert!(!matches!(device, Device::Cpu));
    check_qkv(&device).await
}
