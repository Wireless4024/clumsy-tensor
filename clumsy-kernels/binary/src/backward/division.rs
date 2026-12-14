//! Ordered right-hand division contributions written into a dense gradient slot.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchError,
    PlanResult,
};
use clumsy_compute::{
    BF16,
    Contiguous,
    Division,
    RawTensor,
    TypedKernel,
    element::packet::Axes,
    memory::{
        Global,
        Memory,
        MemoryValue,
        ReadWrite,
    },
    raw_tensor::{
        InlineSchedule,
        MapWork,
    },
    work::LazyWork,
};

/// The three inputs have identical logical shapes and independent origins and
/// strides. Axes planes are dimensions, seed strides, lhs strides and rhs
/// strides. Output is dense and disjoint from all inputs and metadata.
#[repr(C)]
#[derive(clumsy_compute::KernelArg, clumsy_compute::ShaderArg)]
pub struct Args<S, G, D> {
    pub seed: Global<G>,
    pub lhs: Global<S>,
    pub rhs: Global<S>,
    pub output: Global<D, ReadWrite>,
    pub len: u64,
    pub axes: Axes<6>,
    /// Zero overwrites; one adds to initialized destination storage.
    pub mode: u32,
}
impl<S, G, D> Copy for Args<S, G, D> {}
impl<S, G, D> Clone for Args<S, G, D> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<S, G, D> Args<S, G, D> {
    pub fn entry(&self) -> crate::BinaryEntry {
        if self.axes.is_contiguous() {
            crate::BinaryEntry::Contiguous
        } else if self.axes.has_narrow_dividers() {
            crate::BinaryEntry::InlineStrided
        } else {
            crate::BinaryEntry::Strided
        }
    }
}

/// Saved operands S and seed G are decoded to their working precision. The
/// complete RHS contribution rounds to Self before destination addition.
pub trait DivBackwardKernel<S: MemoryValue, G: MemoryValue>: MemoryValue {
    const KERNELS: [TypedKernel<Args<S, G, Self>, MapWork>; 3];
    fn contribution(seed: G, lhs: S, rhs: S) -> Self;
    fn add(old: Self, contribution: Self) -> Self;
}

#[clumsy_compute::kernel(plan)]
fn validate<S, G, D>(args: &Args<S, G, D>, work: &MapWork) -> Result<(), LaunchError> {
    if args.len != work.elements() {
        return Err(LaunchError::InvalidWork(
            "division backward work count differs from arguments",
        ));
    }
    if args.mode > 1 {
        return Err(LaunchError::InvalidWork("division backward write mode must be 0 or 1"));
    }
    // Relaxed Full permits quotient reassociation after materialization is
    // removed. Its composed caller retains those rounding boundaries instead.
    if clumsy_compute::math::ALGEBRAIC_ON_ACCURATE {
        return Err(LaunchError::InvalidWork(
            "division backward requires ordered Full division",
        ));
    }
    Ok(())
}

#[clumsy_compute::kernel(plan)]
pub fn admit_contiguous<S, G, D>(args: &Args<S, G, D>) -> Result<u64, LaunchError> {
    validate(args, &MapWork::scalar(args.len))?;
    if args.len != 0 && !args.axes.is_contiguous() {
        return Err(LaunchError::InvalidWork("contiguous entry requires contiguous inputs"));
    }
    Ok(args.len)
}

#[clumsy_compute::kernel(plan)]
pub fn admit_inline_strided<S, G, D>(args: &Args<S, G, D>) -> Result<u64, LaunchError> {
    validate(args, &MapWork::scalar(args.len))?;
    if args.len != 0 && !args.axes.has_narrow_dividers() {
        return Err(LaunchError::InvalidWork(
            "inline-strided entry requires prepared bounded axes",
        ));
    }
    Ok(args.len)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_contiguous<S, G, D>(args: &Args<S, G, D>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    validate(args, work)?;
    context.linear(admit_contiguous(args)?, 256, 4)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_inline_strided<S, G, D>(args: &Args<S, G, D>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    validate(args, work)?;
    clumsy_compute::raw_tensor::plan_inline_strided(admit_inline_strided(args)?, InlineSchedule::Tiles2, 4, context)
}

#[clumsy_compute::kernel(plan)]
pub fn plan_strided<S, G, D>(args: &Args<S, G, D>, work: &MapWork, context: &LaunchContext<'_>) -> PlanResult {
    validate(args, work)?;
    clumsy_compute::raw_tensor::plan_strided(args.len, args.axes.rank(), context)
}

/// Evaluate `-(seed * ((lhs / rhs) / rhs))` with two ordered Full quotients
/// and a rounded product, then publish one destination-typed contribution.
///
/// # Safety
/// The three input views and metadata are readable for the whole logical domain.
/// Their pointers include independent origins. Output covers len exclusively
/// writable D values and aliases neither inputs nor metadata; input views may
/// overlap each other. Add requires initialized output, while Overwrite never
/// reads it. Mode is zero or one, address arithmetic fits the processor, and
/// ALGEBRAIC_ON_ACCURATE is disabled. The selected native role uses its declared
/// geometry, or a CPU caller owns one launch share. Empty work touches nothing.
#[inline(always)]
pub unsafe fn map<S: MemoryValue, G: MemoryValue, D: DivBackwardKernel<S, G>>(args: &Args<S, G, D>) {
    match args.entry() {
        crate::BinaryEntry::Contiguous => unsafe { map_role::<S, G, D, 0>(args) },
        crate::BinaryEntry::InlineStrided => unsafe { map_role::<S, G, D, 1>(args) },
        crate::BinaryEntry::Strided => unsafe { map_role::<S, G, D, 2>(args) },
    }
}

#[inline(always)]
unsafe fn map_role<S: MemoryValue, G: MemoryValue, D: DivBackwardKernel<S, G>, const ROLE: u8>(args: &Args<S, G, D>) {
    if args.len == 0 {
        return;
    }
    clumsy_compute::device_assert!(args.mode <= 1, "div_backward_mode");
    clumsy_compute::device_assert!(
        !clumsy_compute::math::ALGEBRAIC_ON_ACCURATE,
        "div_backward_ordered_full"
    );
    if args.mode == 0 {
        unsafe { traverse::<S, G, D, ROLE, false>(args) };
    } else {
        unsafe { traverse::<S, G, D, ROLE, true>(args) };
    }
}

#[inline(always)]
unsafe fn traverse<S: MemoryValue, G: MemoryValue, D: DivBackwardKernel<S, G>, const ROLE: u8, const ADD: bool>(
    args: &Args<S, G, D>,
) {
    let output = RawTensor::new(args.output, Contiguous::new(args.len as usize));
    if ROLE == 0 {
        output.generate_into(
            #[inline(always)]
            |index, destination| publish::<S, G, D, ADD>(args, [index; 3], destination),
        );
    } else if ROLE == 1 {
        let rank = args.axes.rank();
        let axes = args.axes.inline_planes();
        output
            .generate_inline_strided_into::<3, 0, u32>(
                (args.len as usize, (rank, &axes[0]), (rank, &axes[1])),
                #[inline(always)]
                |axis| [axes[1][axis], axes[2][axis], axes[3][axis]],
                [&axes[4], &axes[5]],
                InlineSchedule::Tiles2,
                #[inline(always)]
                |offsets, destination| {
                    publish::<S, G, D, ADD>(args, offsets.map(|offset| offset as usize), destination)
                },
            )
            .execute();
    } else {
        output.generate_into(
            #[inline(always)]
            |index, destination| {
                publish::<S, G, D, ADD>(args, args.axes.offsets::<3>(index, args.len as usize), destination)
            },
        );
    }
}

#[inline(always)]
unsafe fn publish<S: MemoryValue, G: MemoryValue, D: DivBackwardKernel<S, G>, const ADD: bool>(
    args: &Args<S, G, D>,
    [seed_offset, lhs_offset, rhs_offset]: [usize; 3],
    destination: Global<D, ReadWrite>,
) {
    let contribution = D::contribution(
        args.seed.get(seed_offset),
        args.lhs.get(lhs_offset),
        args.rhs.get(rhs_offset),
    );
    let value = if ADD {
        D::add(destination.get(0), contribution)
    } else {
        contribution
    };
    destination.store(value);
}

#[inline(always)]
fn ordered<W: Division + core::ops::Mul<Output = W>>(seed: W, lhs: W, rhs: W, minus_one: W) -> W {
    let quotient = lhs.div_full(rhs);
    let partial = quotient.div_full(rhs);
    let product = core::ops::Mul::mul(seed, partial);
    core::ops::Mul::mul(product, minus_one)
}

macro_rules! entries {
    ($saved:ty, $grad:ty, $destination:ty, $name:ident, $selection:ident, $g:ident, $a:ident, $b:ident => $value:expr) => {paste::paste! {
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_contiguous,admit=admit_contiguous,work=MapWork,selection=$selection)]
        /// # Safety
        /// Division RHS backward's storage, ordered-Full and contiguous mapping contract.
        pub unsafe fn [<$name _contiguous>](args: Args<$saved, $grad, $destination>) {
            unsafe { map_role::<$saved, $grad, $destination, 0>(&args); }
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_inline_strided,admit=admit_inline_strided,work=MapWork,selection=$selection,
            shader_exclude="Tiles2 requires an exact uncapped grid")]
        /// # Safety
        /// Division RHS backward's contract with prepared count and input-span proofs.
        pub unsafe fn [<$name _inline_strided>](args: Args<$saved, $grad, $destination>) {
            unsafe { map_role::<$saved, $grad, $destination, 1>(&args); }
        }
        #[allow(improper_ctypes_definitions)]
        #[clumsy_compute::kernel(launch=plan_strided,work=MapWork,selection=$selection)]
        /// # Safety
        /// Division RHS backward's contract with valid full-width axes.
        pub unsafe fn [<$name _strided>](args: Args<$saved, $grad, $destination>) {
            unsafe { map_role::<$saved, $grad, $destination, 2>(&args); }
        }
        impl DivBackwardKernel<$saved, $grad> for $destination {
            const KERNELS: [TypedKernel<Args<$saved, $grad, Self>, MapWork>; 3] = [
                [<$name _contiguous>]::TYPED, [<$name _inline_strided>]::TYPED, [<$name _strided>]::TYPED,
            ];
            #[inline(always)]
            fn contribution($g: $grad, $a: $saved, $b: $saved) -> Self { $value }
            #[inline(always)]
            fn add(old: Self, contribution: Self) -> Self {
                // The signed contribution has already rounded. Algebraic Add
                // can move its contraction flags through negation onto the
                // preceding product, deleting that materialization boundary.
                core::ops::Add::add(old, contribution)
            }
        }
    }};
}

entries!(f32, f32, f32, clumsy_div_rhs_backward_f32, clumsy_div_f32, g, a, b => ordered(g, a, b, -1.));
entries!(f64, f64, f64, clumsy_div_rhs_backward_f64, clumsy_div_f64, g, a, b => ordered(g, a, b, -1.));
entries!(BF16, BF16, BF16, clumsy_div_rhs_backward_bf16, clumsy_div_bf16, g, a, b => BF16::from_f32(ordered(g.to_f32(), a.to_f32(), b.to_f32(), -1.)));
entries!(BF16, f32, f32, clumsy_div_rhs_backward_bf16_f32, clumsy_div_bf16, g, a, b => ordered(g, a.to_f32(), b.to_f32(), -1.));
entries!(BF16, f32, BF16, clumsy_div_rhs_backward_bf16_f32_bf16, clumsy_div_bf16, g, a, b => BF16::from_f32(ordered(g, a.to_f32(), b.to_f32(), -1.)));

#[cfg(all(test, feature = "alloc", clumsy_host))]
mod tests {
    use super::*;
    use alloc::{
        vec,
        vec::Vec,
    };
    use clumsy_compute::element::packet::Dividers;

    trait TestFloat: MemoryValue + PartialEq + core::fmt::Debug {
        fn from_f64(value: f64) -> Self;
        fn to_f64(self) -> f64;
    }
    impl TestFloat for f32 {
        fn from_f64(value: f64) -> Self {
            value as Self
        }
        fn to_f64(self) -> f64 {
            self as f64
        }
    }
    impl TestFloat for f64 {
        fn from_f64(value: f64) -> Self {
            value
        }
        fn to_f64(self) -> f64 {
            self
        }
    }
    impl TestFloat for BF16 {
        fn from_f64(value: f64) -> Self {
            Self::from_f32(value as f32)
        }
        fn to_f64(self) -> f64 {
            self.to_f32() as f64
        }
    }

    fn offset(mut index: usize, dims: &[usize], strides: &[usize]) -> usize {
        let mut result = 0;
        for axis in (0..dims.len()).rev() {
            result += (index % dims[axis]) * strides[axis];
            index /= dims[axis];
        }
        result
    }

    fn layout<S: TestFloat, G: TestFloat, D: TestFloat + DivBackwardKernel<S, G>>(
        dims: &[usize],
        strides: [&[usize]; 3],
        flat: bool,
    ) {
        let len = dims.iter().product::<usize>();
        let span = |strides: &[usize]| {
            if len == 0 {
                0
            } else {
                1 + dims.iter().zip(strides).map(|(&d, &s)| (d - 1) * s).sum::<usize>()
            }
        };
        let seed = (0..span(strides[0]) + 2)
            .map(|i| G::from_f64(0.5 + (i % 7) as f64 / 16.))
            .collect::<Vec<_>>();
        let lhs = (0..span(strides[1]) + 4)
            .map(|i| S::from_f64(-0.75 + (i % 11) as f64 / 16.))
            .collect::<Vec<_>>();
        let rhs = (0..span(strides[2]) + 6)
            .map(|i| S::from_f64((1 << (i % 3)) as f64))
            .collect::<Vec<_>>();
        let words = dims
            .iter()
            .chain(strides[0])
            .chain(strides[1])
            .chain(strides[2])
            .map(|&x| x as u64)
            .collect::<Vec<_>>();
        let axes = if flat {
            Axes::flat()
        } else {
            Axes::try_prepared::<3>(&words, dims.len(), len)
                .unwrap_or_else(|| Axes::external(Global::new(words.as_ptr()), dims.len()))
        };
        if dims.len() > 6 {
            assert!(axes.is_indirect());
        }
        let guard = D::from_f64(-99.);
        for mode in [0, 1] {
            let mut output = vec![guard; len + 2];
            output[1..len + 1].fill(D::from_f64(if mode == 0 { f64::NAN } else { 0.5 }));
            let args = Args {
                seed: Global::new(unsafe { seed.as_ptr().add(1) }),
                lhs: Global::new(unsafe { lhs.as_ptr().add(3) }),
                rhs: Global::new(unsafe { rhs.as_ptr().add(5) }),
                output: Global::new_mut(unsafe { output.as_mut_ptr().add(1) }),
                len: len as u64,
                axes,
                mode,
            };
            unsafe {
                map(&args);
            }
            for i in 0..len {
                let g = seed[1 + offset(i, dims, strides[0])].to_f64();
                let a = lhs[3 + offset(i, dims, strides[1])].to_f64();
                let b = rhs[5 + offset(i, dims, strides[2])].to_f64();
                // These small dyadic inputs and power-of-two denominators make
                // every working operation exact; only D's boundary can round.
                let value = D::from_f64(-g * a / (b * b));
                let expected = if mode == 0 {
                    value
                } else {
                    D::from_f64(0.5 + value.to_f64())
                };
                assert_eq!(output[i + 1], expected, "mode {mode}, index {i}, dims {dims:?}");
            }
            assert_eq!([output[0], output[len + 1]], [guard; 2]);
        }
    }

    fn dtype<S: TestFloat, G: TestFloat, D: TestFloat + DivBackwardKernel<S, G>>() {
        for len in [0, 1, 17, 257] {
            layout::<S, G, D>(&[len], [&[1]; 3], true);
        }
        layout::<S, G, D>(&[3, 5], [&[5, 1], &[1, 4], &[0, 2]], false);
        layout::<S, G, D>(&[3, 5], [&[0, 2], &[2, 0], &[1, 4]], false);
        layout::<S, G, D>(
            &[2; 7],
            [
                &[64, 32, 16, 8, 4, 2, 1],
                &[1, 3, 9, 27, 81, 243, 729],
                &[2, 4, 8, 16, 32, 64, 128],
            ],
            false,
        );
    }

    #[test]
    fn storage_signatures_and_all_mapping_roles_preserve_origins_and_guards() {
        dtype::<f32, f32, f32>();
        dtype::<f64, f64, f64>();
        dtype::<BF16, BF16, BF16>();
        dtype::<BF16, f32, f32>();
        dtype::<BF16, f32, BF16>();
    }

    fn scalar<S: TestFloat, G: TestFloat, D: TestFloat + DivBackwardKernel<S, G>>(
        seed: G,
        lhs: S,
        rhs: S,
        old: D,
        mode: u32,
    ) -> D {
        let seed = [seed; 17];
        let lhs = [lhs; 17];
        let rhs = [rhs; 17];
        let mut output = [old; 17];
        let args = Args {
            seed: Global::new(seed.as_ptr()),
            lhs: Global::new(lhs.as_ptr()),
            rhs: Global::new(rhs.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr()),
            len: 17,
            axes: Axes::flat(),
            mode,
        };
        unsafe {
            map(&args);
        }
        assert!(
            output
                .iter()
                .all(|v| v.to_f64().to_bits() == output[0].to_f64().to_bits())
        );
        output[0]
    }

    fn p32(exponent: i32) -> f32 {
        f32::from_bits(((127 + exponent) as u32) << 23)
    }
    fn p64(exponent: i32) -> f64 {
        f64::from_bits(((1023 + exponent) as u64) << 52)
    }

    #[test]
    fn ordered_quotients_preserve_range_before_the_seed_product() {
        assert_eq!(scalar(1f32, p32(64), p32(64), f32::NAN, 0), -p32(-64));
        assert_eq!(scalar(1f64, p64(512), p64(512), f64::NAN, 0), -p64(-512));
        assert_eq!(
            scalar(p32(120), p32(-60), p32(60), f32::NAN, 0).to_bits(),
            (-0f32).to_bits()
        );
        assert_eq!(
            scalar(p64(1000), p64(-500), p64(500), f64::NAN, 0).to_bits(),
            (-0f64).to_bits()
        );
        assert_eq!(scalar(p32(-120), p32(120), p32(-20), f32::NAN, 0), f32::NEG_INFINITY);
        assert_eq!(scalar(p64(-1000), p64(1000), p64(-100), f64::NAN, 0), f64::NEG_INFINITY);
        assert_eq!(scalar(-0f32, 2f32, 1f32, f32::NAN, 0).to_bits(), 0f32.to_bits());
        assert!(scalar(f32::INFINITY, 0f32, 1f32, f32::NAN, 0).is_nan());
    }

    #[test]
    fn product_and_destination_round_before_add_and_bf16_quotients_stay_f32() {
        assert_eq!(scalar(4097f32, 4097f32, 1f32, 16785408f32, 1), 0.);
        assert_eq!(scalar(134217729f64, 134217729f64, 1f64, 18014398777917440f64, 1), 0.);
        assert_eq!(
            scalar(131073f32, BF16::from_f32(129.), BF16::from_f32(1.), 16908416f32, 1),
            0.
        );
        assert_eq!(
            scalar(
                131073f32,
                BF16::from_f32(129.),
                BF16::from_f32(1.),
                BF16::from_f32(16908288.),
                1
            ),
            BF16::from_f32(0.)
        );
        assert_eq!(
            scalar(
                BF16::from_f32(129.),
                BF16::from_f32(1.),
                BF16::from_f32(3.),
                BF16::from_f32(f32::NAN),
                0
            ),
            BF16::from_f32(-14.3125)
        );
    }

    #[test]
    fn admission_requires_valid_modes_counts_and_all_input_span_proofs() {
        let mut args = Args::<f32, f32, f32> {
            seed: Global::new(core::ptr::null()),
            lhs: Global::new(core::ptr::null()),
            rhs: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            len: 4,
            axes: Axes::flat(),
            mode: 0,
        };
        assert_eq!(
            admit_contiguous(&args).is_ok(),
            !clumsy_compute::math::ALGEBRAIC_ON_ACCURATE
        );
        args.mode = 2;
        assert!(admit_contiguous(&args).is_err());
        args.mode = 0;
        assert!(validate(&args, &MapWork::scalar(3)).is_err());
        args.axes = Axes::inline::<3>(&[2, 2], [&[2, 1], &[1, 2], &[u32::MAX, 1]], Dividers::Count);
        assert!(args.axes.has_dividers());
        assert!(!args.axes.has_narrow_dividers());
        assert!(admit_inline_strided(&args).is_err());
        assert!(matches!(args.entry(), crate::BinaryEntry::Strided));
        args.axes = Axes::inline::<3>(&[2, 2], [&[2, 1], &[1, 2], &[3, 1]], Dividers::CountAndSpans);
        assert_eq!(
            admit_inline_strided(&args).is_ok(),
            !clumsy_compute::math::ALGEBRAIC_ON_ACCURATE
        );
        assert!(admit_contiguous(&args).is_err());
    }
}
