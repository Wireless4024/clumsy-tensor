#![cfg(feature = "alloc")]
use clumsy_compute::memory::Global;
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    DynLayout,
    ops::*,
};
use clumsy_kernels_unary::backward::{
    BackwardArgs,
    BackwardKernel,
    PrepareError,
    Prepared,
    WriteMode,
};

#[test]
fn shader_backward_packets_validate_modes_and_bounded_flat_views() {
    use clumsy_compute::{
        element::packet::Axes,
        shader_arg::ShaderArg,
    };

    macro_rules! dtype {
        ($input:ty, $gradient:ty) => {{
            type Packet = BackwardArgs<$input, (), $gradient>;
            let entry = <Relu as BackwardKernel<$input, $gradient>>::BACKWARD;
            let form = entry.shader_form().expect("backward shader packet form");
            let admit = entry.admission().expect("backward shader admission");
            assert_eq!(form.views(), 4);
            for len in [0, 17, u32::MAX as u64] {
                for mode in [WriteMode::Overwrite, WriteMode::Add] {
                    let packet = Packet {
                        input: Global::new(core::ptr::without_provenance(16)),
                        output: Global::new(core::ptr::without_provenance(32)),
                        gradient: Global::new(core::ptr::without_provenance(48)),
                        destination: Global::new_mut(core::ptr::without_provenance_mut(64)),
                        axes: Axes::flat(),
                        len,
                        parameter: (),
                        mode,
                    };
                    assert_eq!(admit(&packet).unwrap(), len);
                    let mut bytes = vec![0xa5; size_of::<Packet>().next_multiple_of(4)];
                    packet.encode(bytes.as_mut_slice(), 0);
                    assert!(form.decodes(&bytes), "len={len} mode={mode:?}");
                    let mode_offset = core::mem::offset_of!(Packet, mode);
                    assert_eq!(&bytes[mode_offset..mode_offset + 4], &(mode as u32).to_le_bytes());
                    for invalid in [2u32, 1 << 8, 1 << 16, 1 << 24, u32::MAX] {
                        let mut invalid_bytes = bytes.clone();
                        invalid_bytes[mode_offset..mode_offset + 4].copy_from_slice(&invalid.to_le_bytes());
                        assert!(!form.decodes(&invalid_bytes), "invalid full-word mode {invalid:#x}");
                    }
                    let len_offset = core::mem::offset_of!(Packet, len);
                    let mut invalid_bytes = bytes.clone();
                    invalid_bytes[len_offset..len_offset + 8].copy_from_slice(&(1u64 << 32).to_le_bytes());
                    assert!(!form.decodes(&invalid_bytes), "length retains its bounded shader form");
                    for field in [
                        core::mem::offset_of!(Packet, input),
                        core::mem::offset_of!(Packet, output),
                        core::mem::offset_of!(Packet, gradient),
                        core::mem::offset_of!(Packet, destination),
                    ] {
                        for invalid in [1u64, 1 << 31, 1 << 32] {
                            let mut invalid_bytes = bytes.clone();
                            invalid_bytes[field..field + 8].copy_from_slice(&invalid.to_le_bytes());
                            assert!(
                                !form.decodes(&invalid_bytes),
                                "misaligned or out-of-range view {invalid:#x}"
                            );
                        }
                    }
                    let external = Packet {
                        axes: Axes::external(Global::new(core::ptr::without_provenance(80)), 2),
                        ..packet
                    };
                    assert!(admit(&external).is_err());
                    external.encode(bytes.as_mut_slice(), 0);
                    assert!(!form.decodes(&bytes), "external axes have no shader metadata binding");
                }
            }
        }};
    }
    dtype!(f32, f32);
    dtype!(BF16, BF16);
    dtype!(BF16, f32);
}

#[test]
fn saved_outputs_independent_strides_and_destination_guards() {
    let x: Vec<_> = (0..40).map(|i| 1. + i as f64 * 0.125).collect();
    // Deliberately supplied outputs distinguish transport from recomputation.
    let y: Vec<_> = (0..40).map(|i| 2. + i as f64 * 0.25).collect();
    let g: Vec<_> = (0..40).map(|i| i as f64 * 0.5 - 4.).collect();
    let prepared = Prepared::new(
        &DynLayout::strided(&[2, 3], &[13, 2]).unwrap(),
        &DynLayout::strided(&[2, 3], &[1, 9]).unwrap(),
        &DynLayout::strided(&[2, 3], &[0, 3]).unwrap(),
    )
    .unwrap();
    assert_eq!(prepared.metadata(), [2, 3, 13, 2, 1, 9, 0, 3]);
    fn check<O: BackwardKernel<f64>>(
        op: O,
        prepared: &Prepared,
        x: &[f64],
        y: &[f64],
        g: &[f64],
        expected: impl Fn(f64, f64, f64) -> f64,
    ) {
        let mut out = [f64::NAN; 16];
        out[2] = 91.;
        out[9] = 93.;
        for (mode, round) in [(WriteMode::Overwrite, 1.), (WriteMode::Add, 2.)] {
            let args = prepared.bind(
                x.as_ptr().wrapping_add(2),
                y.as_ptr().wrapping_add(1),
                g.as_ptr().wrapping_add(4),
                out.as_mut_ptr().wrapping_add(3),
                op.parameter(),
                mode,
            );
            unsafe {
                O::BACKWARD.dispatch(args);
            }
            for i in 0..6 {
                assert_eq!(
                    out[3 + i],
                    round
                        * expected(
                            x[2 + i / 3 * 13 + i % 3 * 2],
                            y[1 + i / 3 + i % 3 * 9],
                            g[4 + i % 3 * 3]
                        ),
                    "{} {i}",
                    O::BACKWARD.name()
                );
            }
            assert!(out[..2].iter().chain(&out[10..]).all(|v| v.is_nan()));
            assert_eq!(out[2], 91.);
            assert_eq!(out[9], 93.);
        }
    }
    check(Exp, &prepared, &x, &y, &g, |_, y, g| g * y);
    for policy in [Policy::Full, Policy::Approx] {
        check(Sqrt(policy), &prepared, &x, &y, &g, |_, y, g| g / (2. * y));
    }
    for policy in [Policy::Full, Policy::Approx] {
        check(Rsqrt(policy), &prepared, &x, &y, &g, |x, y, g| ((-0.5 * g) * y) / x);
    }
    check(Recip::default(), &prepared, &x, &y, &g, |_, y, g| -(g * y) * y);
}

#[cfg(feature = "bigdecimal")]
#[test]
fn decimal_entries_carry_the_operation_and_its_full_parameter() {
    use clumsy_compute::BigDecimal;
    use clumsy_kernels_unary::UnaryArgs;

    fn check<T, O>(op: O, x: [T; 4])
    where
        T: Copy + PartialEq + core::fmt::Debug,
        O: BackwardKernel<T> + UnaryBackward<T, Output = T, InputGrad = T, OutputGrad = T>,
    {
        let mut y = x;
        let mut dx = x;
        let seed = [x[2]; 4];
        let layout = DynLayout::contiguous(&[4]).unwrap();
        let prepared = Prepared::new(&layout, &layout, &layout).unwrap();
        // SAFETY: four disjoint dense arrays remain live across both host calls.
        unsafe {
            O::CONTIGUOUS.dispatch(UnaryArgs::new(x.as_ptr(), y.as_mut_ptr(), 4, op.parameter()));
            O::BACKWARD.dispatch(prepared.bind(
                x.as_ptr(),
                y.as_ptr(),
                seed.as_ptr(),
                dx.as_mut_ptr(),
                op.parameter(),
                WriteMode::Overwrite,
            ));
        }
        assert_eq!(y, x.map(|v| op.scalar(v)));
        assert_eq!(dx, core::array::from_fn(|i| op.backward(x[i], y[i], seed[i])));
    }
    macro_rules! width {
        ($n:literal, $($_rest:tt)*) => {{
            type D = BigDecimal<$n>;
            let lo = "1.00000000000000000000001".parse::<D>().unwrap();
            let hi = "1.00000000000000000000002".parse::<D>().unwrap();
            let x = [-D::ONE, lo, hi, "2.5".parse().unwrap()];
            check(Sign, x);
            check(Ceil, x);
            check(Floor, x);
            check(Round(RoundMode::NearestAway), x);
            check(Relu, x);
            check(Sigmoid::new(SigmoidVariant::Accurate), x);
            check(Silu::new(SiluVariant::Accurate), x);
            check(Gelu::new(GeluVariant::Quick), x);
            check(Elu(hi), x);
            check(Erf, x);
            check(NormCdf, x);
            check(Clamp::new(lo, hi).unwrap(), x);
            check(clumsy_compute::ops::Affine { mul: lo, add: hi }, x);
            check(UPowf(hi), [D::ONE, D::TWO, lo, hi]);
            check(UPowi(5), x);
            let mut angles = [D::ZERO; 4];
            let input = [D::NEG_ONE, D::ZERO, D::ONE, hi - lo];
            // SAFETY: input and output are disjoint live arrays of four values.
            unsafe {
                <Asin as clumsy_kernels_unary::UnaryKernel<D>>::CONTIGUOUS.dispatch(UnaryArgs::new(
                    input.as_ptr(),
                    angles.as_mut_ptr(),
                    4,
                    (),
                ));
            }
            assert_eq!(angles, input.map(|x| Asin.scalar(x)));
        }};
    }
    clumsy_compute::registered_decimal_widths!(width);
}

/// BF16 primals with the gradient stored as BF16 or as F32. Whichever mapper an export's table
/// row selects, it yields the scalar BF16 rule's F32 gradient, rounded once at the gradient
/// storage, from the saved values at their own strides. A formula, where one is given, is exact
/// in F32 for these inputs in any evaluation order, so it checks the rule's value as well.
#[test]
fn bf16_exports_round_the_scalar_rule_once_at_the_gradient_storage() {
    fn check<O, G>(op: O, formula: Option<fn(f32, f32, f32) -> f32>)
    where
        O: BackwardKernel<BF16, G> + UnaryBackward<BF16, Output = BF16, InputGrad = f32, OutputGrad = f32>,
        G: Copy + core::ops::Add<Output = G> + CastImpl<f32>,
        f32: CastImpl<G>,
    {
        let x: Vec<_> = (0..40).map(|i| BF16::from_f32(0.5 + i as f32 * 0.0625)).collect();
        // Supplied outputs differ from the operation's own, so a rule that reads the saved
        // output shows whether it arrived.
        let y: Vec<_> = (0..40).map(|i| BF16::from_f32(0.125 + i as f32 * 0.015625)).collect();
        let g: Vec<G> = (0..40).map(|i| (i as f32 * 0.375 - 4.).conv()).collect();
        let prepared = Prepared::new(
            &DynLayout::strided(&[2, 3], &[13, 2]).unwrap(),
            &DynLayout::strided(&[2, 3], &[1, 9]).unwrap(),
            &DynLayout::strided(&[2, 3], &[0, 3]).unwrap(),
        )
        .unwrap();
        let bits = |value: G| value.conv::<f32>().to_bits();
        let mut out = [f32::NAN.conv::<G>(); 16];
        out[2] = 91f32.conv();
        out[9] = 93f32.conv();
        for mode in [WriteMode::Overwrite, WriteMode::Add] {
            let args = prepared.bind(
                x.as_ptr().wrapping_add(2),
                y.as_ptr().wrapping_add(1),
                g.as_ptr().wrapping_add(4),
                out.as_mut_ptr().wrapping_add(3),
                op.parameter(),
                mode,
            );
            unsafe {
                O::BACKWARD.dispatch(args);
            }
            for i in 0..6 {
                let (x, y) = (x[2 + i / 3 * 13 + i % 3 * 2], y[1 + i / 3 + i % 3 * 9]);
                let g = g[4 + i % 3 * 3].conv::<f32>();
                let once: G = op.backward(x, y, g).conv();
                if let Some(formula) = formula {
                    let value: G = formula(x.to_f32(), y.to_f32(), g).conv();
                    assert_eq!(bits(once), bits(value), "{} {i} formula", O::BACKWARD.name());
                }
                // Doubling is exact, so the second pass shows that Add reads the destination.
                let expected = if mode == WriteMode::Add { once + once } else { once };
                assert_eq!(bits(out[3 + i]), bits(expected), "{} {i} {mode:?}", O::BACKWARD.name());
            }
            assert!(
                out[..2]
                    .iter()
                    .chain(&out[10..])
                    .all(|&value| value.conv::<f32>().is_nan())
            );
            assert_eq!([bits(out[2]), bits(out[9])], [91f32.to_bits(), 93f32.to_bits()]);
        }
    }
    macro_rules! both_gradient_storages {
        ($(($op:expr, $formula:expr)),+ $(,)?) => {$(
            check::<_, BF16>($op, $formula);
            check::<_, f32>($op, $formula);
        )+};
    }
    both_gradient_storages!(
        (Neg, Some(|_, _, g| -g)),
        // Native sigmoid differentiates through the saved output, not the input.
        (Sigmoid::new(SigmoidVariant::Native), Some(|_, y, g| g * y * (1. - y))),
        (Sigmoid::new(SigmoidVariant::Accurate), None),
        (Silu::new(SiluVariant::Native), None),
        (Silu::new(SiluVariant::Accurate), None),
        (Tanh::default(), None),
        (Gelu::default(), None),
        (Exp, None),
        (Sqr, Some(|x, _, g| 2. * x * g)),
        (Sqrt(Policy::Full), None),
        (Rsqrt(Policy::Full), None),
        (Recip::default(), None),
    );
}

#[test]
fn dense_scalar_empty_and_shape_contracts() {
    for shape in [&[][..], &[1usize], &[2, 3]] {
        let layout = DynLayout::contiguous(shape).unwrap();
        let prepared = Prepared::new(&layout, &layout, &layout).unwrap();
        assert!(prepared.metadata().is_empty());
        let x = [1f32; 6];
        let y = [2f32; 6];
        let g = [3f32; 6];
        let mut out = [f32::NAN; 6];
        let args = prepared.bind(
            x.as_ptr(),
            y.as_ptr(),
            g.as_ptr(),
            out.as_mut_ptr(),
            (),
            WriteMode::Overwrite,
        );
        unsafe {
            <Exp as BackwardKernel<f32>>::BACKWARD.dispatch(args);
        }
        assert_eq!(&out[..layout.numel()], vec![6.; layout.numel()]);
    }
    let a = DynLayout::contiguous(&[2, 3]).unwrap();
    let b = DynLayout::contiguous(&[6]).unwrap();
    assert!(matches!(Prepared::new(&a, &b, &a), Err(PrepareError::Shape)));
    let args = BackwardArgs::<f32> {
        input: Global::new(core::ptr::null()),
        output: Global::new(core::ptr::null()),
        gradient: Global::new(core::ptr::null()),
        destination: Global::new_mut(core::ptr::null_mut()),
        axes: clumsy_compute::element::packet::Axes::external(Global::new(core::ptr::null()), 999),
        len: 0,

        parameter: (),
        mode: WriteMode::Add,
    };
    unsafe {
        <Exp as BackwardKernel<f32>>::BACKWARD.dispatch(args);
    }
}

#[test]
fn backward_metadata_preserves_nonflat_singleton_axes() {
    let input = DynLayout::strided(&[2, 1, 3], &[13, usize::MAX, 2]).unwrap();
    let output = DynLayout::strided(&[2, 1, 3], &[1, 0, 9]).unwrap();
    let gradient = DynLayout::strided(&[2, 1, 3], &[0, 100, 3]).unwrap();
    let prepared = Prepared::new(&input, &output, &gradient).unwrap();
    assert_eq!(
        prepared.metadata(),
        [2, 1, 3, 13, usize::MAX as u64, 2, 1, 0, 9, 0, 100, 3]
    );
}
