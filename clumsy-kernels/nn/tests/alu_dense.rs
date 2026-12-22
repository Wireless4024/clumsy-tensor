use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    DType,
    F8E4M3FN,
    F8E5M2,
    F16,
    FusedMulAdd,
    element::packet::Dividers,
    memory::Global,
    nn::Gemm,
};
use clumsy_kernels_nn::{
    arguments::{
        BatchAxes,
        InlineMatmulArgs,
        MatrixStrides,
        WideMatmulArgs,
    },
    matmul::alu::{
        AluMatmulKernel,
        InlineMatmulKernel,
        admit_gemv_inline,
        admit_inline,
        clumsy_gemv_bf16_f32_inline,
    },
};

fn check<S>(half: bool, bt: bool)
where
    S: AluMatmulKernel + CastImpl<f64>,
    f64: CastImpl<S>,
{
    let operation = Gemm {
        reduced_precision: false,
        reduced_accumulator_precision: half,
    };
    let ordinary = S::alu_kernel(operation).unwrap();
    // Full tiles, odd tails, packed tails, misaligned inputs and physical tile reuse.
    // The same input bits and shapes are used by tools/benchmark-alu-gemm.cpp.
    for (m, n, k, offset) in [
        (64, 128, 16, 0),
        (65, 131, 17, 0),
        (65, 132, 20, 0),
        (65, 132, 20, 1),
        (3, 132, 17, 0),
    ] {
        let mut a = vec![0f64.conv::<S>(); m * k + offset];
        let mut b = vec![0f64.conv::<S>(); k * n + offset];
        for i in 0..m * k {
            a[i + offset] = (((i * 17 + 3) % 23) as f64 / 8. - 11. / 8.).conv();
        }
        for i in 0..k * n {
            b[i + offset] = (((i * 13 + 5) % 19) as f64 / 8. - 9. / 8.).conv();
        }
        let guard: S = 31f64.conv();
        let mut c = vec![guard; m * n + 2];
        let args = WideMatmulArgs {
            lhs: Global::new(unsafe { a.as_ptr().add(offset) }),
            rhs: Global::new(unsafe { b.as_ptr().add(offset) }),
            output: Global::new_mut(unsafe { c.as_mut_ptr().add(1) }),
            len: (m * n) as u64,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            lhs_strides: [k as u64, 1],
            rhs_strides: if bt { [1, k as u64] } else { [n as u64, 1] },
            axes: Global::new(core::ptr::null()),
            batch_rank: 0,
        };
        let kernel = S::alu_transposed_kernel(&args, operation).unwrap_or(ordinary);
        if bt {
            assert_eq!(
                clumsy_compute::nn::gemm::alu::tiled::<true, _>(&args),
                m >= 64 && n >= 128
            );
        } else {
            assert!(clumsy_compute::nn::gemm::alu::tiled::<false, _>(&args));
        }
        unsafe {
            kernel.dispatch(args);
        }
        assert_eq!(c[0].conv::<f64>(), guard.conv::<f64>());
        assert_eq!(c[m * n + 1].conv::<f64>(), guard.conv::<f64>());
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0f64;
                for p in 0..k {
                    let av = a[offset + row * k + p].conv::<f64>();
                    let bv = b[offset + if bt { col * k + p } else { p * n + col }].conv::<f64>();
                    sum = if half {
                        F16::from_f64(av)
                            .mul_add(F16::from_f64(bv), F16::from_f64(sum))
                            .to_f64()
                    } else if S::DTYPE == DType::F64 {
                        av.mul_add(bv, sum)
                    } else {
                        f64::from((av as f32).mul_add(bv as f32, sum as f32))
                    };
                }
                let expected: S = sum.conv();
                assert_eq!(
                    c[1 + row * n + col].conv::<f64>(),
                    expected.conv::<f64>(),
                    "{} {m}x{n}x{k} offset={offset} ({row},{col})",
                    kernel.name()
                );
            }
        }
    }
}

#[test]
fn every_export_executes_dense_tiles_with_or_without_alloc() {
    check::<f64>(false, false);
    check::<f32>(false, false);
    check::<BF16>(false, false);
    check::<BF16>(false, true);
    check::<F16>(false, false);
    check::<F16>(false, true);
    check::<F16>(true, false);
    check::<F16>(true, true);
    check::<F8E4M3FN>(false, false);
    check::<F8E4M3FN>(true, false);
    check::<F8E4M3FN>(false, true);
    check::<F8E4M3FN>(true, true);
    check::<F8E5M2>(false, false);
    check::<F8E5M2>(true, false);
    check::<F8E5M2>(false, true);
    check::<F8E5M2>(true, true);
}

#[test]
fn half_transposed_tiles_keep_order_fusion_overflow_and_subnormals() {
    for (kernel, m, n) in [
        (F16::HALF_BT.unwrap(), 64usize, 128usize),
        (F16::HALF_BT_SMALL.unwrap(), 9, 65),
    ] {
        const K: usize = 36;
        for (pattern, expected_bits) in [0, 0x8010, 0x7c00, 36, 0x8000].into_iter().enumerate() {
            let terms = |p| match (pattern, p) {
                // The unit term must round away before cancellation in a later panel.
                (0, 0) => (F16::from_f32(2048.), F16::ONE),
                (0, 16) => (F16::ONE, F16::ONE),
                (0, 32) => (F16::from_f32(-2048.), F16::ONE),
                (1, 0) => (F16::from_f32(-1.), F16::ONE),
                (1, 17) => (F16::from_bits(0x3c01), F16::from_bits(0x3bfe)),
                (2, 0) => (F16::from_f32(448.), F16::from_f32(448.)),
                (2, 17) => (F16::from_f32(448.), F16::from_f32(-448.)),
                (3, _) => (F16::from_bits(1), F16::ONE),
                (4, 35) => (F16::from_bits(1), F16::from_bits(0x8001)),
                _ => (F16::ZERO, F16::ZERO),
            };
            let a: Vec<_> = (0..m * K).map(|i| terms(i % K).0).collect();
            let b: Vec<_> = (0..n * K).map(|i| terms(i % K).1).collect();
            let expected = (0..K).fold(F16::ZERO, |sum, p| terms(p).0.mul_add(terms(p).1, sum));
            assert_eq!(expected.to_bits(), expected_bits);
            let guard = F16::from_bits(0x5555);
            let mut c = vec![guard; m * n + 2];
            let args = WideMatmulArgs {
                lhs: Global::new(a.as_ptr()),
                rhs: Global::new(b.as_ptr()),
                output: Global::new_mut(c.as_mut_ptr().wrapping_add(1)),
                len: (m * n) as u64,
                m: m as u64,
                n: n as u64,
                k: K as u64,
                lhs_strides: [K as u64, 1],
                rhs_strides: [1, K as u64],
                axes: Global::new(core::ptr::null()),
                batch_rank: 0,
            };
            // Live disjoint dense buffers cover the selected cooperative worker.
            unsafe { kernel.dispatch(args) };
            assert_eq!(c[0].to_bits(), guard.to_bits());
            assert_eq!(c[m * n + 1].to_bits(), guard.to_bits());
            for value in &c[1..m * n + 1] {
                assert_eq!(value.to_bits(), expected_bits, "{} pattern={pattern}", kernel.name());
            }
        }
    }
}

fn inline<T>(m: u32, n: u32, k: u32, lhs: [u32; 2], rhs: [u32; 2]) -> InlineMatmulArgs<T> {
    InlineMatmulArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        m,
        n,
        k,
        lhs_strides: MatrixStrides {
            row: lhs[0],
            column: lhs[1],
        },
        rhs_strides: MatrixStrides {
            row: rhs[0],
            column: rhs[1],
        },
        batches: 1,
        batch_axes: BatchAxes::flat(),
    }
}

#[test]
fn inline_bf16_cooperative_covers_odd_tile_counts_and_refuses_partial_tiles() {
    use clumsy_kernels_nn::matmul::cooperative::{
        admit,
        clumsy_matmul_bf16_f32_coop_inline,
    };
    const M: usize = 48;
    const N: usize = 48;
    const K: usize = 32;
    let packet = inline::<BF16>(48, 48, 32, [32, 1], [1, 32]);
    for other in [
        InlineMatmulArgs { batches: 2, ..packet },
        InlineMatmulArgs { m: 1, ..packet },
        InlineMatmulArgs { n: 47, ..packet },
        inline(48, 48, 31, [31, 1], [1, 31]),
        inline(48, 48, 32, [32, 1], [48, 1]),
        inline(48, 48, 32, [33, 1], [1, 32]),
    ] {
        assert!(admit(&other).is_err());
    }
    #[repr(align(16))]
    struct Aligned<const LEN: usize>([BF16; LEN]);
    let a = Aligned::<{ M * K }>(std::array::from_fn(|i| BF16::from_f32((i % 13) as f32 - 6.)));
    let b = Aligned::<{ N * K }>(std::array::from_fn(|i| BF16::from_f32((i % 17) as f32 - 8.)));
    let guard = BF16::from_f32(-999.);
    let mut out = Aligned([guard; M * N + 4]);
    let args = InlineMatmulArgs {
        lhs: Global::new(a.0.as_ptr()),
        rhs: Global::new(b.0.as_ptr()),
        output: Global::new_mut(out.0[2..].as_mut_ptr()),
        ..packet
    };
    assert_eq!(admit(&args), Ok(5 * 64));
    assert!(
        admit(&InlineMatmulArgs {
            lhs: Global::new(a.0[1..].as_ptr()),
            ..args
        })
        .is_err()
    );
    assert!(
        admit(&InlineMatmulArgs {
            rhs: Global::new(b.0[2..].as_ptr()),
            ..args
        })
        .is_err()
    );
    assert!(
        admit(&InlineMatmulArgs {
            output: Global::new_mut(out.0[1..].as_mut_ptr()),
            ..args
        })
        .is_err()
    );
    // SAFETY: aligned dense operands and disjoint guarded output pass admission.
    unsafe { clumsy_matmul_bf16_f32_coop_inline::TYPED.dispatch(args) };
    assert_eq!(&out.0[..2], &[guard; 2]);
    assert_eq!(&out.0[2 + M * N..], &[guard; 2]);
    for (r, x) in a.0.as_chunks::<K>().0.iter().enumerate() {
        for (c, y) in b.0.as_chunks::<K>().0.iter().enumerate() {
            let sum = x.iter().zip(y).map(|(x, y)| x.to_f32() * y.to_f32()).sum();
            assert_eq!(out.0[2 + r * N + c], BF16::from_f32(sum));
        }
    }
}

#[test]
fn inline_bf16_gemv_requires_one_aligned_row_and_covers_the_packet_tail() {
    const K: usize = 1028;
    const N: usize = 3;
    let k = K as u32;
    let n = N as u32;
    let packet = inline::<BF16>(1, n, k, [k, 1], [1, k]);
    for other in [
        inline(2, n, k, [k, 1], [1, k]),
        inline(1, n, 1020, [1020, 1], [1, 1020]),
        inline(1, n, 1027, [1027, 1], [1, 1027]),
        inline(1, n, k, [k, 1], [n, 1]),
        InlineMatmulArgs { batches: 2, ..packet },
    ] {
        assert!(admit_gemv_inline(&other).is_err());
    }

    // One extra packet after a full workgroup. Every partial is exact.
    let x: Box<[_]> = (0..K + 4)
        .map(|i| BF16::from_f32((i % 13) as f32 / 8. - 0.75))
        .collect();
    let w: Box<[_]> = (0..N * K + 4)
        .map(|i| BF16::from_f32((i % 17) as f32 / 8. - 1.))
        .collect();
    let x = &x[x.as_ptr().align_offset(8)..];
    let w = &w[w.as_ptr().align_offset(8)..];
    let guard = BF16::from_f32(-999.);
    let mut y = [guard; N + 2];
    let mut args = InlineMatmulArgs {
        lhs: Global::new(x.as_ptr()),
        rhs: Global::new(w.as_ptr()),
        output: Global::new_mut(y.as_mut_ptr().wrapping_add(1)),
        ..packet
    };
    assert_eq!(admit_gemv_inline(&args), Ok(N as u64 * 256));
    // SAFETY: both aligned inputs cover every packet, and the output has N
    // disjoint writable elements between the guards.
    unsafe { clumsy_gemv_bf16_f32_inline::TYPED.dispatch(args) };
    assert_eq!((y[0], y[N + 1]), (guard, guard));
    for (col, weights) in w[..N * K].as_chunks::<K>().0.iter().enumerate() {
        let sum = x.iter().zip(weights).map(|(a, b)| a.to_f32() * b.to_f32()).sum();
        assert_eq!(y[col + 1], BF16::from_f32(sum));
    }
    args.lhs = Global::new(x[1..].as_ptr());
    assert!(admit_gemv_inline(&args).is_err());
    args.lhs = Global::new(x.as_ptr());
    args.rhs = Global::new(w[1..].as_ptr());
    assert!(admit_gemv_inline(&args).is_err());
}

#[test]
fn inline_packet_runs_the_tile_or_the_reference_worker() {
    check_inline::<BF16>();
    check_inline::<f32>();
    check_inline::<F16>();
    check_inline::<F8E4M3FN>();
    check_inline::<F8E5M2>();
}

fn check_inline<T: InlineMatmulKernel + CastImpl<f32>>()
where
    f32: CastImpl<T>,
{
    let value = |seed: usize| (((seed * 7 + 3) % 33) as f32 * 0.25 - 4.).conv::<T>();
    // m, n, k, whether the right operand is stored as [n, k], and elements
    // between the left operand's rows. Dense row-major operands take the tile:
    // one exact tile, edges in every direction, a fragment and several tiles.
    // So does a transposed right operand under an output of at least one
    // tile: an exact tile, edges with a contraction no group of four divides,
    // and several tiles. A transposed operand under a smaller output, padded
    // rows, with either right operand, and an empty contraction take the
    // reference worker.
    for (m, n, k, transposed, pad) in [
        (64usize, 128usize, 16usize, false, 0usize),
        (70, 131, 37, false, 0),
        (3, 5, 7, false, 0),
        (129, 257, 64, false, 0),
        (64, 128, 16, true, 0),
        (70, 131, 37, true, 0),
        (129, 257, 64, true, 0),
        (5, 9, 11, true, 0),
        (63, 128, 16, true, 0),
        (64, 127, 16, true, 0),
        (6, 10, 13, false, 3),
        (66, 130, 12, true, 4),
        (4, 6, 0, false, 0),
    ] {
        let row = k + pad;
        let a: Vec<T> = (0..m * row).map(|at| value(at * 3 + 1)).collect();
        let b: Vec<T> = (0..k * n).map(|at| value(at * 5 + 2)).collect();
        let guard = 31f32.conv::<T>();
        let mut c = vec![guard; m * n + 2];
        let mut packet = inline(
            m as u32,
            n as u32,
            k as u32,
            [row as u32, 1],
            if transposed { [1, k as u32] } else { [n as u32, 1] },
        );
        packet.lhs = Global::new(a.as_ptr());
        packet.rhs = Global::new(b.as_ptr());
        packet.output = Global::new_mut(unsafe { c.as_mut_ptr().add(1) });
        let tiled = pad == 0 && k != 0 && (!transposed || m >= 64 && n >= 128);
        assert_eq!(packet.tiled(), tiled, "{m}x{n}x{k}");
        assert_eq!(packet.transposed(), tiled && transposed, "{m}x{n}x{k}");
        // The packet's own predicate is the shared tile's for one matrix.
        assert_eq!(
            packet.transposed(),
            clumsy_compute::nn::gemm::alu::tiled::<true, _>(&packet),
            "{m}x{n}x{k}"
        );
        assert_eq!(
            admit_inline(&packet),
            Ok(if tiled {
                (m.div_ceil(64) * n.div_ceil(128) * 256) as u64
            } else {
                (m * n) as u64
            }),
            "{m}x{n}x{k}"
        );
        // SAFETY: the packet is admitted, the operands cover the extents
        // their strides reach and the output is `m * n` elements past a guard.
        unsafe { T::INLINE.dispatch(packet) };
        assert_eq!(c[0].conv::<f32>(), guard.conv::<f32>());
        assert_eq!(c[m * n + 1].conv::<f32>(), guard.conv::<f32>());
        for r in 0..m {
            for col in 0..n {
                let sum = (0..k).fold(0f32, |sum, p| {
                    let right = if transposed { b[col * k + p] } else { b[p * n + col] };
                    a[r * row + p].conv::<f32>().mul_add(right.conv::<f32>(), sum)
                });
                assert_eq!(
                    c[1 + r * n + col].conv::<f32>().to_bits(),
                    sum.conv::<T>().conv::<f32>().to_bits(),
                    "{m}x{n}x{k} ({r},{col})"
                );
            }
        }
    }
}

#[test]
fn inline_admission_refuses_what_a_32_bit_index_cannot_reach() {
    // BF16 elements below 2^31 bytes.
    let limit = i32::MAX as u32 / 2;
    assert!(admit_inline(&inline::<BF16>(1, limit, 1, [1, 1], [limit, 1])).is_ok());
    assert!(admit_inline(&inline::<f32>(1, limit, 1, [1, 1], [limit, 1])).is_err());
    for refused in [
        // An empty output launches nothing.
        inline(0, 4, 3, [3, 1], [4, 1]),
        inline(4, 0, 3, [3, 1], [0, 1]),
        // The output, then each operand's extent, past the addressable bytes.
        inline(1, limit + 1, 1, [1, 1], [1, 1]),
        inline(2, 1, 1, [limit, 1], [1, 1]),
        inline(1, 1, 2, [2, 1], [limit, 1]),
        // Strides whose extent passes 64 bits.
        inline(limit, 1, u32::MAX, [u32::MAX, u32::MAX], [1, 1]),
        // A batch count its axes do not hold, an axis of no matrices, a
        // batch whose output passes the addressable bytes and one for each
        // operand whose reach does.
        batched(2, 3, 4, &[2, 3], &[12, 4], &[0, 0], 5),
        batched(2, 3, 4, &[2, 0], &[12, 4], &[0, 0], 0),
        batched(1 << 10, 1 << 10, 1, &[1 << 10], &[1 << 10], &[0], 1 << 10),
        batched(2, 3, 4, &[2], &[limit], &[0], 2),
        batched(2, 3, 4, &[2], &[8], &[limit], 2),
        // Batch axes kept in a table, and a flat packet that claims a batch.
        InlineMatmulArgs {
            batch_axes: BatchAxes::external(Global::dangling(), 1),
            ..batched(2, 3, 4, &[2], &[12], &[0], 2)
        },
        InlineMatmulArgs {
            batches: 2,
            ..inline(2, 3, 4, [4, 1], [3, 1])
        },
    ] {
        assert!(
            admit_inline(&refused).is_err(),
            "{}x{}x{} {:?} {:?}",
            refused.m,
            refused.n,
            refused.k,
            refused.lhs_strides,
            refused.rhs_strides
        );
    }
}

fn batched(m: u32, n: u32, k: u32, dims: &[u32], lhs: &[u32], rhs: &[u32], batches: u32) -> InlineMatmulArgs<BF16> {
    let mut packet = inline(m, n, k, [k, 1], [n, 1]);
    packet.batches = batches;
    packet.batch_axes = BatchAxes::inline(dims, [lhs, rhs], Dividers::None);
    packet
}

#[test]
fn inline_packet_walks_its_batch_axes() {
    let value = |seed: usize| BF16::from_f32(((seed * 7 + 3) % 33) as f32 * 0.25 - 4.);
    let (m, n, k) = (3usize, 5usize, 4usize);
    // Batch dimensions with each operand's strides over them: a batch in
    // both operands, one that shares the right matrix, one that shares the
    // left, and two axes of which each operand follows one.
    for (dims, lhs, rhs) in [
        (&[4u32][..], &[12u32][..], &[20u32][..]),
        (&[2, 3][..], &[36, 12][..], &[0, 0][..]),
        (&[3][..], &[0][..], &[20][..]),
        (&[2, 3][..], &[12, 0][..], &[0, 20][..]),
    ] {
        let batches = dims.iter().product::<u32>() as usize;
        let reach = |strides: &[u32]| {
            dims.iter()
                .zip(strides)
                .map(|(dim, stride)| (dim - 1) * stride)
                .sum::<u32>() as usize
        };
        let a: Vec<BF16> = (0..reach(lhs) + m * k).map(|at| value(at * 3 + 1)).collect();
        let b: Vec<BF16> = (0..reach(rhs) + k * n).map(|at| value(at * 5 + 2)).collect();
        let guard = BF16::from_f32(31.);
        let mut c = vec![guard; batches * m * n + 2];
        let mut packet = batched(m as u32, n as u32, k as u32, dims, lhs, rhs, batches as u32);
        packet.lhs = Global::new(a.as_ptr());
        packet.rhs = Global::new(b.as_ptr());
        packet.output = Global::new_mut(unsafe { c.as_mut_ptr().add(1) });
        assert!(!packet.tiled());
        assert_eq!(admit_inline(&packet), Ok((batches * m * n) as u64), "{dims:?}");
        // SAFETY: the packet is admitted, the operands cover the extents its
        // strides reach and the output holds every matrix past a guard.
        unsafe { BF16::INLINE.dispatch(packet) };
        assert_eq!(c[0].to_bits(), guard.to_bits());
        assert_eq!(c[batches * m * n + 1].to_bits(), guard.to_bits());
        for batch in 0..batches {
            // The batch's coordinates, last axis fastest.
            let (mut rest, mut left, mut right) = (batch, 0, 0);
            for axis in (0..dims.len()).rev() {
                let coordinate = rest % dims[axis] as usize;
                rest /= dims[axis] as usize;
                left += coordinate * lhs[axis] as usize;
                right += coordinate * rhs[axis] as usize;
            }
            for r in 0..m {
                for col in 0..n {
                    let sum = (0..k).fold(0f32, |sum, p| {
                        a[left + r * k + p]
                            .to_f32()
                            .mul_add(b[right + p * n + col].to_f32(), sum)
                    });
                    assert_eq!(
                        c[1 + (batch * m + r) * n + col].to_bits(),
                        BF16::from_f32(sum).to_bits(),
                        "{dims:?} batch {batch} ({r},{col})"
                    );
                }
            }
        }
    }
}
