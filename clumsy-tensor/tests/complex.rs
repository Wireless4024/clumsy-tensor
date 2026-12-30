use clumsy_tensor::{
    Complex,
    DType,
    Device,
    DynLayout,
    Result,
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

macro_rules! arithmetic {
    ($test:ident, $t:ty) => {
        #[clumsy_tensor::test]
        async fn $test() -> Result<()> {
            let c = Complex::<$t>::new;
            let i = Tensor::from_slice(&[c(0., 1.)], &[])?;
            let z = Tensor::from_slice(&[c(3., 4.), c(1., -2.)], &[2])?;
            assert_eq!(i.mul(&i).await?.get::<Complex<$t>>(&[])?, c(-1., 0.));
            assert_eq!(
                z.add(&i).await?.as_slice::<Complex<$t>>()?,
                [c(3., 5.), c(1., -1.)]
            );
            assert_eq!(
                z.sub(&i).await?.as_slice::<Complex<$t>>()?,
                [c(3., 3.), c(1., -3.)]
            );
            assert_eq!(
                z.mul(&i).await?.as_slice::<Complex<$t>>()?,
                [c(-4., 3.), c(2., 1.)]
            );
            assert_eq!(
                z.div(&i).await?.as_slice::<Complex<$t>>()?,
                [c(4., -3.), c(-2., -1.)]
            );
            assert_eq!(
                z.conj().await?.as_slice::<Complex<$t>>()?,
                [c(3., -4.), c(1., 2.)]
            );
            assert_eq!(z.abs().await?.get::<$t>(&[0])?, 5.);
            assert_eq!(z.abs_squared().await?.as_slice::<$t>()?, [25., 5.]);
            assert_eq!(z.sum(.., false).await?.get::<Complex<$t>>(&[])?, c(4., 2.));
            let x = Tensor::from_slice(&[2. as $t], &[])?;
            assert_eq!(
                z.add(&x).await?.as_slice::<Complex<$t>>()?,
                [c(5., 4.), c(3., -2.)]
            );
            assert_eq!(
                x.sub(&z).await?.as_slice::<Complex<$t>>()?,
                [c(-1., -4.), c(1., 2.)]
            );
            assert_eq!(
                x.mul(&z).await?.as_slice::<Complex<$t>>()?,
                [c(6., 8.), c(2., -4.)]
            );
            assert_eq!(
                z.div(&x).await?.as_slice::<Complex<$t>>()?,
                [c(1.5, 2.), c(0.5, -1.)]
            );
            assert_eq!(x.div(&i).await?.get::<Complex<$t>>(&[])?, c(0., -2.));
            assert_eq!(z.eq(&z).await?.as_slice::<u8>()?, [1, 1]);
            assert!(z.maximum(&z).await.is_err());
            assert!(z.mul(&x.with_grad()?).await.is_err());
            assert!(z.add(&Tensor::from_slice(&[1i32], &[])?).await.is_err());

            // 2a overflows before cancellation in the real or imaginary component.
            let a = 2. / <$t>::MIN_POSITIVE;
            let lhs = Tensor::from_slice(&[c(a, a / 2.)], &[])?;
            let rhs = Tensor::from_slice(&[c(2., 0.5), c(-0.5, 2.), c(2., 4.)], &[3])?;
            assert_eq!(
                lhs.mul(&rhs).await?.as_slice::<Complex<$t>>()?,
                [c(1.75 * a, 1.5 * a), c(-1.5 * a, 1.75 * a), c(0., <$t>::INFINITY)]
            );

            // Both scales break the naive sum-of-squares denominator.
            for s in [0.5 / <$t>::MIN_POSITIVE, <$t>::MIN_POSITIVE] {
                let w = Tensor::from_slice(&[c(3. * s, 4. * s)], &[])?;
                assert_eq!(w.abs().await?.get::<$t>(&[])?, (3. * s).hypot(4. * s));
                let v = Tensor::from_slice(&[c(s, s)], &[])?;
                assert_eq!(w.div(&v).await?.get::<Complex<$t>>(&[])?, c(3.5, 0.5));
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
