//! The CPU entry over the shared product cases, and its launch admission.
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    TypedKernel,
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_nn::gemm::{
    GemmArgs,
    clumsy_gemv_shader_bf16,
    select_bf16,
    select_bf16_f32,
    select_f8e4m3fn,
    select_f8e5m2,
    select_f16,
    select_f16_f32,
    select_f32,
    select_f32_tiled,
    select_f64,
    vector::clumsy_gemv_f32,
};

#[path = "support/epilogue.rs"]
mod epilogue;
#[path = "support/gemm.rs"]
mod fixture;
#[path = "support/scaled.rs"]
mod scaled;
#[path = "support/weight.rs"]
mod weight;

#[repr(C, align(16))]
struct Aligned<T>(T);

#[test]
fn weight_only_fp8() {
    use clumsy_kernels_nn::gemm::{
        Fp8WeightArgs,
        Fp8WeightProduct,
    };
    struct Cpu;
    impl weight::Runner for Cpu {
        fn run<T: MemoryValue>(&mut self, case: &weight::Case<'_, T>, out: &mut [T])
        where
            Fp8WeightArgs<T>: Fp8WeightProduct,
        {
            let args = case.bind(
                case.lhs.as_ptr(),
                case.rhs.as_ptr(),
                case.axes.as_ptr(),
                out.as_mut_ptr(),
            );
            let kernel = args.select().unwrap();
            kernel.admission().unwrap()(&args).unwrap();
            // SAFETY: each batch addresses the backed views and disjoint guarded output.
            unsafe { kernel.dispatch(args) };
        }
    }
    weight::check(&mut Cpu);
}

#[test]
fn scaled_fp8() {
    use clumsy_kernels_nn::gemm::{
        ScaledFp8,
        ScaledFp8Args,
    };
    struct Cpu;
    impl scaled::Runner for Cpu {
        const LARGE_SIDE: usize = 128;

        fn run<T: MemoryValue, D: MemoryValue>(&mut self, case: &scaled::Case<T>, out: &mut [D])
        where
            ScaledFp8Args<T, D>: ScaledFp8,
        {
            let args = case.bind(
                case.a.as_ptr(),
                case.b.as_ptr(),
                case.scales.as_ptr(),
                case.axes.as_ptr(),
                out.as_mut_ptr(),
            );
            let entry = args.select(None).unwrap();
            eprintln!("{}: {}x{}x{}", entry.name(), args.gemm.m, args.gemm.n, args.gemm.k);
            entry.admission().unwrap()(&args).unwrap();
            // SAFETY: the fixture backs every addressed code, scale and batch axis
            // and supplies a guarded, disjoint dense output.
            unsafe { entry.dispatch(args) };
        }
    }
    scaled::check(&mut Cpu);
}

fn cpu_layouts<T: MemoryValue>(
    encode: impl Fn(f32) -> T,
    dense: Option<[usize; 3]>,
    select: impl Fn(&GemmArgs<T, T, f32>) -> TypedKernel<GemmArgs<T, T, f32>>,
) {
    fixture::every_layout(encode, dense, |case| {
        let mut output = case.output();
        let args = case.args(
            case.lhs.as_ptr(),
            case.rhs.as_ptr(),
            output.as_mut_ptr(),
            case.axes.as_ptr(),
        );
        // SAFETY: the case's operands cover every offset its strides and batch
        // planes address; the output is its guarded allocation.
        unsafe { select(&args).dispatch(args) };
        output
    });
}

#[test]
fn every_layout_matches_the_ordered_scalar_product() {
    cpu_layouts(core::convert::identity, None, |args| {
        select_f32(args, Default::default(), None)
    });
}

#[test]
fn f32_carries_the_fused_sum_across_panels() {
    let mut lhs = [0.0; 17];
    let mut rhs = [1.0; 17];
    lhs[15] = -1.0;
    lhs[16] = 1.0 + f32::EPSILON;
    rhs[16] = 1.0 - f32::EPSILON;
    let mut output = f32::NAN;
    let args = GemmArgs {
        lhs: Global::new(lhs.as_ptr()),
        rhs: Global::new(rhs.as_ptr()),
        output: Global::new_mut(&mut output),
        axes: Global::new(core::ptr::null()),
        len: 1,
        m: 1,
        n: 1,
        k: 17,
        batch_rank: 0,
        lhs_strides: [u32::MAX, 1],
        rhs_strides: [1, u32::MAX],
    };
    let entry = select_f32(&args, Default::default(), None);
    assert_eq!(entry.admission().unwrap()(&args), Ok(128));
    // SAFETY: only row and column zero exist; both inputs cover all 17 terms.
    unsafe { entry.dispatch(args) };
    // Multiplying separately or summing the second panel first rounds to zero.
    assert_eq!(output, -f32::EPSILON * f32::EPSILON);
}

#[test]
fn only_fast_may_lose_a_cancellation_residual_between_lanes() {
    use clumsy_compute::ops::NumericalPolicy;
    let mut lhs = [0.0; 129];
    let rhs = [1.0; 129];
    let residual = f32::EPSILON / 4.0;
    lhs[..3].copy_from_slice(&[1.0, -1.0, residual]);
    let mut output = f32::NAN;
    let args = GemmArgs {
        lhs: Global::new(lhs.as_ptr()),
        rhs: Global::new(rhs.as_ptr()),
        output: Global::new_mut(&mut output),
        axes: Global::new(core::ptr::null()),
        len: 1,
        m: 1,
        n: 1,
        k: 129,
        batch_rank: 0,
        lhs_strides: [129, 1],
        rhs_strides: [1, 1],
    };
    // SAFETY: each entry reads 129 terms and writes one exclusive value.
    unsafe { select_f32_tiled(&args).dispatch(args) };
    assert_eq!(output, residual);
    unsafe { clumsy_gemv_f32::TYPED.dispatch(args) };
    assert_eq!(output, 0.0);
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    unsafe { select_f32(&args, Default::default(), None).dispatch(args) };
    assert_eq!(output, if fast { 0.0 } else { residual });
}

#[test]
fn bf16_matrix_steps_match_the_exact_product() {
    cpu_layouts(clumsy_compute::BF16::from_f32, Some([2048, 1024, 96]), |args| {
        select_bf16_f32(args, None).direct
    });
}

#[test]
fn f16_matrix_steps_match_the_exact_product() {
    cpu_layouts(clumsy_compute::F16::from_f32, Some([2048, 1024, 96]), |args| {
        select_f16_f32(args, None)
    });
}

fn run<T: Copy>(
    case: &epilogue::Case<T>,
    output: &mut [T],
    select: impl FnOnce(&GemmArgs<T>) -> TypedKernel<GemmArgs<T>>,
) {
    let args = case.args(
        case.lhs.as_ptr(),
        case.rhs.as_ptr(),
        case.axes.as_ptr(),
        output.as_mut_ptr(),
    );
    // SAFETY: the fixture owns both strided views and the guarded result.
    unsafe { select(&args).dispatch(args) };
}

#[test]
fn dense_precision() {
    epilogue::check_f64(|case, out| run(case, out, |args| select_f64(args, None)));
    epilogue::check_acc16(|op, case, out| run(case, out, |args| select_f16(args, op, None)));
    epilogue::check_tf32(true, |op, case, out| run(case, out, |args| select_f32(args, op, None)));
}

#[test]
fn raw_fp8_respects_the_accumulator_before_saturating() {
    let largest = Some([256, 128, 128]);
    epilogue::check_fp8(
        1,
        largest,
        F8E4M3FN::from_f32_saturating,
        F8E4M3FN::to_bits,
        |op, case, out| run(case, out, |args| select_f8e4m3fn(args, op, None).unwrap()),
    );
    epilogue::check_fp8(
        1,
        largest,
        F8E5M2::from_f32_saturating,
        F8E5M2::to_bits,
        |op, case, out| run(case, out, |args| select_f8e5m2(args, op, None).unwrap()),
    );
}

#[test]
fn half_outputs_round_once_after_the_product_and_optional_bias() {
    let dense = [2048, 1024, 64];
    epilogue::check(dense, false, F16::from_f32, F16::to_bits, |case, output| {
        run(case, output, |args| select_f16(args, Default::default(), None));
    });
    epilogue::check(dense, true, BF16::from_f32, BF16::to_bits, |case, output| {
        let args = case.args(
            case.lhs.as_ptr(),
            case.rhs.as_ptr(),
            case.axes.as_ptr(),
            output.as_mut_ptr(),
        );
        let packet = case.packet(args, case.bias.as_ptr());
        // SAFETY: as above, including each addressed bias element.
        unsafe { select_bf16(&packet, None).direct.dispatch(packet) };
    });
}

#[test]
fn full_tile_with_adjacent_fragment_cells_accepts_either_output_alignment() {
    use clumsy_compute::{
        memory::CpuScratch,
        nn::tile::{
            Fma,
            Identity,
            Registers,
        },
    };
    use clumsy_kernels_nn::gemm::product;

    // The emulated MMA owns a column, not a row. Give each CPU lane a
    // horizontal pair, as in the CUDA fragment, and multiply by the identity.
    type Pair = Registers<Fma<BF16, 8, 4, 2>, 1, 1>;
    let lhs: Aligned<[BF16; 64]> = Aligned(core::array::from_fn(|i| {
        BF16::from_f32(if i % 9 == 0 { 1.0 } else { 0.0 })
    }));
    let rhs: Aligned<[BF16; 64]> = Aligned(core::array::from_fn(|i| BF16::from_f32(i as f32)));
    let mut a = CpuScratch::<BF16, 64>::uninit();
    let mut b = CpuScratch::<BF16, 64>::uninit();
    for start in [1, 2] {
        let mut output = Aligned([-1.0f32; 67]);
        let args = GemmArgs {
            lhs: Global::from(&lhs.0),
            rhs: Global::from(&rhs.0),
            output: Global::new_mut(output.0.as_mut_ptr().wrapping_add(start)),
            axes: Global::new(core::ptr::null()),
            len: 64,
            m: 8,
            n: 8,
            k: 8,
            batch_rank: 0,
            lhs_strides: [8, 1],
            rhs_strides: [8, 1],
        };
        let stage = Identity::default();
        // SAFETY: one complete 8×8 tile with aligned 16-byte input and panel
        // rows and an exclusive 64-element output inside the sentinels.
        unsafe {
            product::<Pair, _, _, _, _, _, 8, 8, 8, 32, 1, true, true>(
                args,
                1,
                a.view_mut(),
                b.view_mut(),
                (stage, stage),
                clumsy_compute::nn::tile::Accumulate,
                |[[pair]]: [[[BF16; 2]; 1]; 1], _| pair.map(BF16::to_f32),
            );
        }
        assert_eq!(&output.0[start..start + 64], &rhs.0.map(BF16::to_f32));
        assert_eq!(output.0[start - 1], -1.0);
        assert_eq!(output.0[start + 64], -1.0);
    }
}

#[test]
fn epilogue_receives_the_group_then_each_complete_fragment_before_store() {
    use clumsy_compute::{
        memory::{
            CpuScratch,
            Memory,
        },
        nn::tile::{
            Epilogue,
            Fma,
            Identity,
            Position,
            Registers,
            Stage,
        },
        ops::{
            Silu,
            UnaryOp,
        },
        subgroup::SubgroupValue,
        workgroup::Workgroup,
    };
    use clumsy_kernels_nn::gemm::product;

    // Two logical inputs per byte, low nibble first. The worker must not
    // advance a physical pointer by the logical K stride.
    #[derive(Clone, Copy)]
    struct Packed;
    // SAFETY: the default fill partitions and pads the whole logical panel.
    unsafe impl Stage for Packed {
        type Source = u8;
        type Staged = f32;
        const PAD: f32 = 0.0;
        unsafe fn load(self, source: impl Memory<u8>, origin: usize, offset: u32) -> f32 {
            let i = origin + offset as usize;
            // SAFETY: the byte containing logical element i is readable.
            let byte = unsafe { source.get(i / 2) };
            f32::from((byte >> (4 * (i % 2))) & 15) - 8.0
        }
    }

    struct Fuse;
    type Acc = [[[f32; 2]; 1]; 1];
    impl Epilogue<Acc> for Fuse {
        type Output = [f64; 2];

        fn prepare<const W: usize>(&self, group: &mut Workgroup<Acc, W>) {
            assert_eq!(W, 32);
            // SAFETY: one complete emulated warp, including the final tile's
            // padded lanes. Lane zero supplies the tile's first result.
            unsafe {
                group.subgroup(
                    |acc| acc[0][0][0],
                    |values| values.shuffle::<32>(SubgroupValue::full_mask(), SubgroupValue::splat(0)),
                    |acc, first| acc[0][0][1] += first,
                );
            }
        }

        fn apply(&self, [[pair]]: Acc, at: Position) -> Self::Output {
            assert_eq!(at.cols, 65u32.saturating_sub(at.col).min(2));
            pair.map(|x| f64::from(Silu::default().scalar(x)))
        }
    }

    // Two K panels and a one-column tail. Narrowing the fragment to one
    // scalar, applying it per panel or storing the padded cell all fail here.
    let lhs = [0x4bu8, 0xfa]; // 3, -4, 2; the high nibble is padding.
    let rhs: [f32; 3 * 65] = core::array::from_fn(|i| (i % 65) as f32 / 16.0 - 2.0);
    let mut output = [99.0f64; 66];
    let args = GemmArgs {
        lhs: Global::from(&lhs),
        rhs: Global::from(&rhs),
        output: Global::from(&mut output),
        axes: Global::new(core::ptr::null()),
        len: 65,
        m: 1,
        n: 65,
        k: 3,
        batch_rank: 0,
        lhs_strides: [3, 1],
        rhs_strides: [65, 1],
    };
    let mut a = CpuScratch::<f32, 2>::uninit();
    let mut b = CpuScratch::<f32, 128>::uninit();
    let stage = Identity::default();
    // SAFETY: the dense operands and output cover their extents; the two
    // private panels hold 1×2 and 2×64 values, with one 1×2 block per lane.
    unsafe {
        type Pair = Registers<Fma<f32, 1, 1, 2>, 1, 1>;
        product::<Pair, _, _, _, _, _, 1, 64, 2, 32, 1, false, false>(
            args,
            1,
            a.view_mut(),
            b.view_mut(),
            (Packed, stage),
            clumsy_compute::nn::tile::Accumulate,
            Fuse,
        );
    }
    for col in 0..65 {
        let x = rhs[col] + if col % 2 == 1 { rhs[0] } else { 0.0 };
        assert_eq!(output[col], f64::from(Silu::default().scalar(x)));
    }
    assert_eq!(output[65], 99.0);
}

#[test]
fn shader_vector_covers_partial_strips_and_only_writes_paired_columns() {
    const K: usize = 130;
    const N: usize = 6;
    let value = |i: usize| BF16::from_f32(((i * 7 % 29) as f32 - 14.0) / 16.0);
    let lhs = Aligned(core::array::from_fn::<_, K, _>(value));
    let rhs = Aligned(core::array::from_fn::<_, { N * K }, _>(|i| value(3 * i + 1)));
    let guard = BF16::from_f32(999.0);
    let mut out = Aligned([guard; N + 4]);
    let args = GemmArgs {
        lhs: Global::from(&lhs.0),
        rhs: Global::from(&rhs.0),
        output: Global::new_mut(out.0.as_mut_ptr().wrapping_add(2)),
        axes: Global::new(core::ptr::null()),
        len: N as u64,
        m: 1,
        n: N as u32,
        k: K as u32,
        batch_rank: 0,
        lhs_strides: [0, 1],
        rhs_strides: [1, K as u32],
    };
    let entry = clumsy_gemv_shader_bf16::TYPED;
    let admit = entry.admission().unwrap();
    assert_eq!(admit(&args), Ok(3 * 32));
    // SAFETY: aligned dense inputs and an exclusive N-element row inside the guards.
    unsafe { entry.dispatch(args) };
    for (col, row) in rhs.0.as_chunks::<K>().0.iter().enumerate() {
        // All dyadic products sum exactly in F32, independently of the reduction tree.
        let sum = lhs.0.iter().zip(row).map(|(a, b)| a.to_f32() * b.to_f32()).sum();
        assert_eq!(out.0[2 + col], BF16::from_f32(sum));
    }
    assert_eq!(&out.0[..2], &[guard; 2]);
    assert_eq!(&out.0[2 + N..], &[guard; 2]);

    let output = Global::new_mut(out.0.as_mut_ptr().wrapping_add(1));
    let rhs = Global::new(rhs.0.as_ptr().wrapping_add(1));
    let k = args.k - 1;
    for view in [
        GemmArgs { output, ..args },
        GemmArgs { rhs, ..args },
        GemmArgs {
            rhs_strides: [N as u32, 1],
            ..args
        },
        GemmArgs {
            n: args.n - 1,
            len: args.len - 1,
            ..args
        },
        GemmArgs {
            k,
            rhs_strides: [1, k],
            ..args
        },
    ] {
        assert!(admit(&view).is_err());
    }
}

#[test]
fn admission_counts_tiles_and_refuses_malformed_packets() {
    let admit = |args: &GemmArgs<f32>| select_f32_tiled(args).admission().unwrap()(args);
    let args = |len, m, n, lhs_strides| GemmArgs::<f32> {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        len,
        m,
        n,
        k: 9,
        batch_rank: 0,
        lhs_strides,
        rhs_strides: [1, 9],
    };
    assert_eq!(admit(&args(0, 65, 129, [9, 1])), Ok(0));
    assert_eq!(admit(&args(0, 0, 129, [9, 1])), Ok(0));
    let empty_k = GemmArgs {
        k: 0,
        rhs_strides: [1, u32::MAX],
        ..args(4, 2, 2, [u32::MAX, 1])
    };
    assert_eq!(admit(&empty_k), Ok(128));
    assert!(admit(&GemmArgs { k: 1, ..empty_k }).is_err());
    assert!(admit(&args(1, 0, 129, [9, 1])).is_err());
    // Three rows of five column tiles, for each of two matrices.
    assert_eq!(admit(&args(2 * 65 * 129, 65, 129, [9, 1])), Ok(2 * 15 * 128));
    assert!(admit(&args(65 * 129 + 1, 65, 129, [9, 1])).is_err());
    // Thirty-one rows of this stride leave a 32-bit staged panel.
    assert!(admit(&args(65 * 129, 65, 129, [u32::MAX / 31 + 1, 1])).is_err());
    assert!(admit(&args(1 << 31, 1 << 16, 1 << 15, [9, 1])).is_err());
}
