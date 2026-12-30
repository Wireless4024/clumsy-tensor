use clumsy_tensor::{
    Complex,
    DType,
    Device,
    DynLayout,
    Result,
    StorageFormat,
    Tensor,
    bytes,
    spectral::{
        self,
        PadMode,
        RfftPlan,
        StftConfig,
    },
};

#[clumsy_tensor::test]
async fn complex_views_preserve_storage_offsets_strides_and_component_bytes() -> Result<()> {
    let pairs = Tensor::from_slice(&[9., 9., 1., -2., 3., 4., 5., 6., 7., 8.], &[5, 2])?;
    let view = pairs.narrow(0, 1, 4)?.reshape(&[2, 2, 2])?.transpose(0, 1)?;
    let z = view.view_as_complex()?;
    assert_eq!(z.dtype(), DType::C128);
    assert_eq!(z.shape(), [2, 2]);
    assert!(z.shares_storage(&pairs));
    assert_eq!(z.get::<Complex<f64>>(&[0, 1])?, Complex::new(5., 6.));
    let real = z.real()?;
    let imag = z.imag()?;
    assert!(real.shares_storage(&pairs) && imag.shares_storage(&pairs));
    assert_eq!(real.get::<f64>(&[1, 0])?, 3.);
    assert_eq!(imag.get::<f64>(&[0, 0])?, -2.);
    let sum = z.sum(0, true).await?;
    assert_eq!(sum.shape(), [1, 2]);
    assert_eq!(
        sum.as_slice::<Complex<f64>>()?,
        [Complex::new(4., 2.), Complex::new(12., 14.)]
    );
    let back = z.view_as_real()?;
    assert_eq!(back.shape(), view.shape());
    assert_eq!(back.get::<f64>(&[0, 1, 1])?, 6.);
    let encoded = bytes::to_le_bytes(&z).await?;
    let expected = [1f64, -2., 5., 6., 3., 4., 7., 8.];
    assert_eq!(
        encoded,
        expected.into_iter().flat_map(f64::to_le_bytes).collect::<Vec<_>>()
    );
    let copy = bytes::from_le_bytes(&encoded, DType::C128, &[2, 2], &Device::Cpu).await?;
    assert_eq!(
        copy.as_slice::<Complex<f64>>()?,
        z.contiguous().await?.as_slice::<Complex<f64>>()?
    );

    let scalar = Tensor::from_slice(&[Complex::new(1f32, -0.)], &[])?;
    assert_eq!(scalar.dtype(), DType::C64);
    let components = scalar.view_as_real()?;
    assert_eq!(components.shape(), [2]);
    assert_eq!(components.get::<f32>(&[1])?.to_bits(), (-0f32).to_bits());
    assert!(components.view_as_complex()?.shares_storage(&scalar));
    let empty = Tensor::from_slice::<f32>(&[], &[0, 3, 2])?.view_as_complex()?;
    assert_eq!(empty.imag()?.shape(), [0, 3]);
    assert_eq!(
        empty.sum(.., false).await?.get::<Complex<f32>>(&[])?,
        Complex::new(0., 0.)
    );
    assert!(pairs.view(DynLayout::contiguous(&[2])?, 1)?.view_as_complex().is_err());
    assert!(
        pairs
            .view(DynLayout::strided(&[2, 2], &[3, 1])?, 0)?
            .view_as_complex()
            .is_err()
    );
    assert!(
        pairs
            .view(DynLayout::strided(&[2, 2], &[1, 2])?, 0)?
            .view_as_complex()
            .is_err()
    );
    assert!(pairs.transpose(0, 1)?.view_as_complex().is_err());
    assert!(pairs.with_grad()?.view_as_complex().is_err());
    assert!(z.with_grad().is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn spectra_share_their_bins_and_keep_the_rounded_power_contract() -> Result<()> {
    let plan = RfftPlan::new(4, &Device::Cpu).await?;
    let input = Tensor::from_slice(&[1f32, 1., 0., 0.], &[4])?;
    let window = Tensor::from_slice(&[1f32; 4], &[4])?;
    let framing = StftConfig {
        hop_length: 4,
        center: false,
        pad_mode: PadMode::Constant,
    };
    for spectrum in [plan.rfft(&input).await?, plan.stft(&input, &window, framing).await?] {
        let bins = spectrum.view_as_complex()?;
        assert!(bins.shares_storage(&spectrum));
        assert_eq!(bins.dtype(), DType::C64);
        // At frequency one the DFT is 1 - i. Its power via rounded F32
        // sqrt(2) differs from directly adding the two component squares.
        assert_eq!(bins.as_slice::<Complex<f32>>()?[1], Complex::new(1., -1.));
        let rounded = bins.abs().await?.sqr().await?;
        let power = spectral::power(&spectrum).await?;
        assert_eq!(rounded.shape(), power.shape());
        assert_eq!(rounded.as_slice::<f32>()?, power.as_slice::<f32>()?);
        assert_ne!(rounded.as_slice::<f32>()?[1], 2.);
        assert_eq!(bins.abs_squared().await?.as_slice::<f32>()?[1], 2.);
    }
    Ok(())
}

async fn check<T: clumsy_tensor::TensorElement + PartialEq + std::fmt::Debug>(
    device: &Device,
    result: Tensor,
    expected: &[T],
) -> Result<()> {
    assert!(result.device().same_device(&device.as_ref()));
    assert_eq!(result.dtype(), T::DTYPE);
    assert_eq!(result.to_device(&Device::Cpu).await?.as_slice::<T>()?, expected);
    Ok(())
}

#[clumsy_tensor::test]
async fn c128_operations_on_component_aligned_region() -> Result<()> {
    let d = Device::from_env()?;
    let data = Tensor::from_slice_on(&[0f64, 3., 4., 5., 12., 8., 15.], &[7], &d).await?;
    // SAFETY: the upload initializes the entire F64 range on the owning stream.
    let pairs = unsafe { data.storage_region(8..56, StorageFormat::Dense(DType::F64), &[3, 2])? };
    let z = pairs.view_as_complex()?;
    assert_eq!(z.storage().alignment(), 8);
    check(&d, z.abs().await?, &[5f64, 13., 17.]).await?;
    let stride = z.view(DynLayout::strided(&[2], &[2])?, 0)?;
    let c = Complex::<f64>::new;
    check(&d, stride.conj().await?, &[c(3., -4.), c(8., -15.)]).await?;
    check(&d, stride.mul(&stride).await?, &[c(-7., 24.), c(-161., 240.)]).await?;
    Ok(())
}

macro_rules! arithmetic {
    ($test:ident, $t:ty) => {
        #[clumsy_tensor::test]
        async fn $test() -> Result<()> {
            let d = Device::from_env()?;
            let c = Complex::<$t>::new;
            let i = Tensor::from_slice_on(&[c(0., 1.)], &[], &d).await?;
            let x = Tensor::from_slice_on(&[2. as $t], &[], &d).await?;
            check(&d, i.mul(&i).await?, &[c(-1., 0.)]).await?;
            check(&d, x.div(&i).await?, &[c(0., -2.)]).await?;

            let values = [c(3., 4.), c(1., -2.)];
            let dense = Tensor::from_slice_on(&values, &[2], &d).await?;
            let padded = Tensor::from_slice_on(&[c(9., 9.), values[0], c(8., 8.), values[1]], &[4], &d).await?;
            let strided = padded.view(DynLayout::strided(&[2], &[2])?, 1)?;
            for z in [&dense, &strided] {
                check(&d, z.add(&i).await?, &[c(3., 5.), c(1., -1.)]).await?;
                check(&d, z.sub(&i).await?, &[c(3., 3.), c(1., -3.)]).await?;
                check(&d, z.mul(&i).await?, &[c(-4., 3.), c(2., 1.)]).await?;
                check(&d, z.div(&i).await?, &[c(4., -3.), c(-2., -1.)]).await?;
                check(&d, z.conj().await?, &[c(3., -4.), c(1., 2.)]).await?;
                check(&d, z.neg().await?, &[c(-3., -4.), c(-1., 2.)]).await?;
                check(&d, z.abs().await?, &[5. as $t, (5. as $t).sqrt()]).await?;
                check(&d, z.abs_squared().await?, &[25. as $t, 5.]).await?;
                check(&d, z.sum(.., false).await?, &[c(4., 2.)]).await?;
                check(&d, z.add(&x).await?, &[c(5., 4.), c(3., -2.)]).await?;
                check(&d, x.add(z).await?, &[c(5., 4.), c(3., -2.)]).await?;
                check(&d, z.sub(&x).await?, &[c(1., 4.), c(-1., -2.)]).await?;
                check(&d, x.sub(z).await?, &[c(-1., -4.), c(1., 2.)]).await?;
                check(&d, z.mul(&x).await?, &[c(6., 8.), c(2., -4.)]).await?;
                check(&d, x.mul(z).await?, &[c(6., 8.), c(2., -4.)]).await?;
                check(&d, z.div(&x).await?, &[c(1.5, 2.), c(0.5, -1.)]).await?;
                check(&d, z.eq(&dense).await?, &[1u8, 1]).await?;
                check(&d, z.ne(&i).await?, &[1u8, 1]).await?;
            }
            assert!(dense.maximum(&dense).await.is_err());
            assert!(dense.mul(&x.with_grad()?).await.is_err());
            assert!(
                dense
                    .add(&Tensor::from_slice_on(&[1i32], &[], &d).await?)
                    .await
                    .is_err()
            );

            // 2a overflows before cancellation in the real or imaginary component.
            let a = 2. / <$t>::MIN_POSITIVE;
            let lhs = Tensor::from_slice_on(&[c(a, a / 2.)], &[], &d).await?;
            let rhs = Tensor::from_slice_on(&[c(2., 0.5), c(-0.5, 2.), c(2., 4.)], &[3], &d).await?;
            check(
                &d,
                lhs.mul(&rhs).await?,
                &[c(1.75 * a, 1.5 * a), c(-1.5 * a, 1.75 * a), c(0., <$t>::INFINITY)],
            )
            .await?;

            // Both scales break the naive sum-of-squares denominator.
            for s in [0.5 / <$t>::MIN_POSITIVE, <$t>::MIN_POSITIVE] {
                let w = Tensor::from_slice_on(&[c(3. * s, 4. * s)], &[], &d).await?;
                check(&d, w.abs().await?, &[(3. * s).hypot(4. * s)]).await?;
                let v = Tensor::from_slice_on(&[c(s, s)], &[], &d).await?;
                check(&d, w.div(&v).await?, &[c(3.5, 0.5)]).await?;
            }
            let extremes = c(<$t>::MAX, <$t>::from_bits(1));
            assert_eq!(extremes / extremes, c(1., 0.));
            assert_eq!(extremes / c(1., 0.), extremes);
            Ok(())
        }
    };
}
arithmetic!(c64_operations, f32);
arithmetic!(c128_operations, f64);

#[clumsy_tensor::test]
async fn c128_operations_at_overflow_boundary() -> Result<()> {
    let device = Device::from_env()?;
    let c = Complex::<f64>::new;
    let max = f64::MAX;
    let inf = f64::INFINITY;

    // The products 3h and 5h overflow, but their difference is exactly MAX.
    let h = max / 2.;
    let lhs = Tensor::from_slice_on(&[c(-h, h), c(h, h)], &[2], &device).await?;
    let rhs = Tensor::from_slice_on(&[c(3., -5.)], &[], &device).await?;
    check(&device, lhs.mul(&rhs).await?, &[c(max, inf), c(inf, -max)]).await?;

    // The first real quotient is 2^1024 * (2+e+3e²)/(2+2e+5e²), just
    // below MAX. The second is exactly 2^1024 and really does overflow.
    let a = 2f64.powi(1023);
    let e = f64::EPSILON;
    let lhs = Tensor::from_slice_on(&[c(a * (1. + e), a * (1. - e)), c(a, 0.)], &[2], &device).await?;
    let rhs = Tensor::from_slice_on(&[c(0.5 + e, (1. - e) / 2.), c(0.5, 0.)], &[2], &device).await?;
    check(
        &device,
        lhs.div(&rhs).await?,
        &[c(max, a * e * (1. - 2. * e)), c(inf, 0.)],
    )
    .await?;
    Ok(())
}

#[clumsy_tensor::test]
async fn c128_division_preserves_cancellation_and_range() -> Result<()> {
    let device = Device::from_env()?;
    let c = Complex::<f64>::new;
    // Before scaling, the imaginary numerators are exactly -1 and +1.
    // Rounding the products separately loses both; rounding the ratio can flip the sign.
    let n = 2f64.powi(52);
    let a = n * n;
    let e = f64::EPSILON;
    // A common power of two leaves the quotient unchanged, even when the
    // individual products would overflow or underflow.
    for k in [0, 119, 120, -225, 900, -1000] {
        let s = 2f64.powi(k);
        let lhs = Tensor::from_slice_on(&[c(a * s, (a + n) * s); 2], &[2], &device).await?;
        let rhs = [c((1. - e) * s, s), c((1. + e) * s, (1. + 2. * e) * s)];
        let rhs = Tensor::from_slice_on(&rhs, &[2], &device).await?;
        check(
            &device,
            lhs.div(&rhs).await?,
            &[c(a + n, -0.5 - e / 2.), c(a - n, 0.5 - 1.5 * e)],
        )
        .await?;
    }

    // Multiplying by a rounded reciprocal alone gives 49 * (1/49) != 1.
    let tiny = f64::from_bits(1);
    let z = Tensor::from_slice_on(&[c(7., 0.), c(f64::MAX, f64::MAX), c(tiny, tiny)], &[3], &device).await?;
    check(&device, z.div(&z).await?, &[c(1., 0.); 3]).await?;
    Ok(())
}

#[clumsy_tensor::test]
async fn c64_division_preserves_cancellation_and_range() -> Result<()> {
    let device = Device::from_env()?;
    let c = Complex::<f32>::new;
    // The exact cross product is -1, although both rounded products are 2^46.
    // Reverse the terms to exercise both signs and scale without changing the quotient.
    let a = (1u64 << 46) as f32;
    let b = a + (1 << 23) as f32;
    let r = 1. - f32::EPSILON;
    let im = 0.5 + f32::EPSILON / 2.;
    for s in [2f32.powi(-23), 2f32.powi(80), 2f32.powi(-100)] {
        let lhs = Tensor::from_slice_on(&[c(a * s, b * s), c(b * s, a * s)], &[2], &device).await?;
        let rhs = Tensor::from_slice_on(&[c(r * s, s), c(s, r * s)], &[2], &device).await?;
        check(&device, lhs.div(&rhs).await?, &[c(b, -im), c(b, im)]).await?;
    }
    let tiny = f32::from_bits(1);
    let z = Tensor::from_slice_on(&[c(f32::MAX, f32::MAX), c(tiny, tiny)], &[2], &device).await?;
    check(&device, z.div(&z).await?, &[c(1., 0.); 2]).await?;

    // The first norm rounds to 0.25 in F32, turning a finite quotient into infinity.
    // At the other end of the range, the small term breaks a tie with zero.
    let large = 2f32.powi(127);
    let lhs = Tensor::from_slice_on(&[c(large, 0.), c(large, 0.), c(tiny, tiny)], &[3], &device).await?;
    let rhs = Tensor::from_slice_on(
        &[c(0.5, 2f32.powi(-13)), c(0.5, 0.), c(2., 2f32.powi(-40))],
        &[3],
        &device,
    )
    .await?;
    check(
        &device,
        lhs.div(&rhs).await?,
        &[c(f32::MAX, -f32::MAX / 4096.), c(f32::INFINITY, 0.), c(tiny, 0.)],
    )
    .await?;
    Ok(())
}
