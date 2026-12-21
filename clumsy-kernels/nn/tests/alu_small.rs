use clumsy_compute::{
    Cast,
    CastImpl,
    F16,
    FusedMulAdd,
    memory::Global,
};
use clumsy_kernels_nn::{
    arguments::{
        Kernel,
        WideMatmulArgs,
    },
    matmul::{
        GemmLaunch,
        alu,
    },
};

fn check<S>(kernel: Kernel<WideMatmulArgs<S>, GemmLaunch>, half: bool, overflow: bool)
where
    S: alu::AluMatmulKernel + CastImpl<f64>,
    f64: CastImpl<S>,
{
    for (m, n, k, aoff, boff) in if overflow {
        vec![(1usize, 65usize, 2usize, 0usize, 0usize)]
    } else {
        vec![
            (1, 64, 1, 0, 0),
            (7, 65, 17, 0, 0),
            (8, 64, 20, 0, 0),
            (9, 65, 17, 0, 0),
            (42, 131, 17, 0, 0),
            (63, 128, 17, 0, 0),
            (64, 127, 17, 0, 0),
            (65, 64, 20, 1, 0),
            (65, 64, 20, 0, 1),
            (42, 128, 20, 4, 4),
        ]
    } {
        let guard: S = 31f64.conv();
        let mut a = vec![guard; 32 + aoff + m * k];
        let mut b = vec![guard; 32 + boff + n * k];
        let aoff = a.as_ptr().align_offset(16) + aoff;
        let boff = b.as_ptr().align_offset(16) + boff;
        for row in 0..m {
            for p in 0..k {
                a[aoff + row * k + p] = if overflow {
                    448.
                } else {
                    ((row * 3 + p * 5) % 11) as f64 / 4. - 1.
                }
                .conv();
            }
        }
        for col in 0..n {
            for p in 0..k {
                b[boff + col * k + p] = if overflow {
                    if p == 0 { 448. } else { -448. }
                } else {
                    ((p * 7 + col * 3) % 13) as f64 / 4. - 1.5
                }
                .conv();
            }
        }
        let before_a: Vec<_> = a.iter().map(|v| (*v).conv::<f64>().to_bits()).collect();
        let before_b: Vec<_> = b.iter().map(|v| (*v).conv::<f64>().to_bits()).collect();
        let mut c = vec![guard; m * n + 2];
        let args = WideMatmulArgs {
            lhs: Global::new(a.as_ptr().wrapping_add(aoff)),
            rhs: Global::new(b.as_ptr().wrapping_add(boff)),
            output: Global::new_mut(c.as_mut_ptr().wrapping_add(1)),
            len: (m * n) as u64,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            lhs_strides: [k as u64, 1],
            rhs_strides: [1, k as u64],
            axes: Global::new(core::ptr::null()),
            batch_rank: 0,
        };
        assert!(clumsy_compute::nn::gemm::alu::small::tiled(&args));
        // Live dense disjoint allocations cover the admitted CPU worker's domain.
        unsafe {
            kernel.dispatch(args);
        }
        assert_eq!(c[0].conv::<f64>(), guard.conv::<f64>());
        assert_eq!(c[m * n + 1].conv::<f64>(), guard.conv::<f64>());
        for row in 0..m {
            for col in 0..n {
                let mut sum = 0_f32;
                for p in 0..k {
                    let a = a[aoff + row * k + p].conv::<f64>() as f32;
                    let b = b[boff + col * k + p].conv::<f64>() as f32;
                    sum = if half {
                        F16::from_f32(a).mul_add(F16::from_f32(b), F16::from_f32(sum)).to_f32()
                    } else {
                        a.mul_add(b, sum)
                    };
                }
                let expected: S = f64::from(sum).conv();
                assert_eq!(
                    c[1 + row * n + col].conv::<f64>(),
                    expected.conv::<f64>(),
                    "{} {m}x{n}x{k} ({row},{col}) half={half}",
                    kernel.name()
                );
                if overflow {
                    assert_eq!(sum.is_infinite(), half);
                    if !half {
                        assert_eq!(sum, 0.);
                    }
                }
            }
        }
        assert_eq!(
            a.iter().map(|v| (*v).conv::<f64>().to_bits()).collect::<Vec<_>>(),
            before_a
        );
        assert_eq!(
            b.iter().map(|v| (*v).conv::<f64>().to_bits()).collect::<Vec<_>>(),
            before_b
        );
    }
}

#[test]
fn small_tiles_cover_edges_and_independent_packet_alignment() {
    check(alu::clumsy_matmul_f16_f32_bt_small::TYPED, false, false);
    check(alu::clumsy_matmul_f16_f16_bt_small::TYPED, true, false);
    check(alu::clumsy_matmul_bf16_f32_bt_small::TYPED, false, false);
    check(alu::clumsy_matmul_f8e4m3fn_f32_bt_small::TYPED, false, false);
    check(alu::clumsy_matmul_f8e4m3fn_f16_bt_small::TYPED, true, false);
    check(alu::clumsy_matmul_f8e5m2_f32_bt_small::TYPED, false, false);
    check(alu::clumsy_matmul_f8e5m2_f16_bt_small::TYPED, true, false);
}

#[test]
fn small_tiles_preserve_half_overflow_before_final_storage_conversion() {
    check(alu::clumsy_matmul_f16_f32_bt_small::TYPED, false, true);
    check(alu::clumsy_matmul_f16_f16_bt_small::TYPED, true, true);
    check(alu::clumsy_matmul_bf16_f32_bt_small::TYPED, false, true);
    check(alu::clumsy_matmul_f8e4m3fn_f32_bt_small::TYPED, false, true);
    check(alu::clumsy_matmul_f8e4m3fn_f16_bt_small::TYPED, true, true);
    check(alu::clumsy_matmul_f8e5m2_f32_bt_small::TYPED, false, true);
    check(alu::clumsy_matmul_f8e5m2_f16_bt_small::TYPED, true, true);
}

#[test]
fn f16_full_small_keeps_ordered_f32_until_final_storage() {
    const M: usize = 9;
    const N: usize = 65;
    const K: usize = 36;
    for (pattern, expected_bits) in [0x3c00, 0, 0, 36, 0x8000, 0x7c00].into_iter().enumerate() {
        let terms = |p| match (pattern, p) {
            // F32 retains the unit term across panels; half accumulation loses it.
            (0, 0) => (F16::from_f32(2048.), F16::ONE),
            (0, 16) => (F16::ONE, F16::ONE),
            (0, 32) => (F16::from_f32(-2048.), F16::ONE),
            // Ordered F32 loses this unit; an F64 sum or reassociation can retain it.
            (1, 0) => (F16::from_f32(4096.), F16::from_f32(4096.)),
            (1, 16) => (F16::ONE, F16::ONE),
            (1, 32) => (F16::from_f32(-4096.), F16::from_f32(4096.)),
            (2 | 5, 0) => (F16::from_f32(448.), F16::from_f32(448.)),
            (2, 17) => (F16::from_f32(448.), F16::from_f32(-448.)),
            (3, _) => (F16::from_bits(1), F16::ONE),
            (4, 35) => (F16::from_bits(1), F16::from_bits(0x8001)),
            _ => (F16::ZERO, F16::ZERO),
        };
        let a: Vec<_> = (0..M * K).map(|i| terms(i % K).0).collect();
        let b: Vec<_> = (0..N * K).map(|i| terms(i % K).1).collect();
        let sum = (0..K).fold(0_f32, |sum, p| terms(p).0.to_f32().mul_add(terms(p).1.to_f32(), sum));
        assert_eq!(F16::from_f32(sum).to_bits(), expected_bits);
        let guard = F16::from_bits(0x5555);
        let mut output = vec![guard; M * N + 2];
        let args = WideMatmulArgs {
            lhs: Global::new(a.as_ptr()),
            rhs: Global::new(b.as_ptr()),
            output: Global::new_mut(output.as_mut_ptr().wrapping_add(1)),
            len: (M * N) as u64,
            m: M as u64,
            n: N as u64,
            k: K as u64,
            lhs_strides: [K as u64, 1],
            rhs_strides: [1, K as u64],
            axes: Global::new(core::ptr::null()),
            batch_rank: 0,
        };
        // Live disjoint dense buffers cover the admitted small worker.
        unsafe { alu::clumsy_matmul_f16_f32_bt_small::TYPED.dispatch(args) };
        assert_eq!(output[0].to_bits(), guard.to_bits());
        assert_eq!(output[M * N + 1].to_bits(), guard.to_bits());
        for value in &output[1..M * N + 1] {
            assert_eq!(value.to_bits(), expected_bits, "pattern={pattern}");
        }
    }
}

fn packed<T>(m: u64, n: u64, k: u64) -> WideMatmulArgs<T> {
    WideMatmulArgs {
        lhs: Global::new(0x1000 as *const T),
        rhs: Global::new(0x2000 as *const T),
        output: Global::new_mut(core::ptr::null_mut()),
        len: m * n,
        m,
        n,
        k,
        lhs_strides: [k, 1],
        rhs_strides: [1, k],
        axes: Global::new(core::ptr::null()),
        batch_rank: 0,
    }
}

#[test]
fn automatic_small_tiles_require_packed_panels_and_useful_parallel_work() {
    use clumsy_compute::BF16;
    let make = packed::<BF16>;
    assert!(alu::small_parallel_work(&make(8, 2432, 64), 76));
    assert!(!alu::small_parallel_work(&make(8, 2431, 64), 76));
    assert!(alu::small_parallel_work(&make(8, 2048, 64), 64));
    assert!(!alu::small_parallel_work(&make(8, 2048, 64), 76));
    assert!(alu::small_parallel_work(&make(640, 32, 64), 76));
    assert!(!alu::small_parallel_work(&make(640, 31, 64), 76));
    assert!(alu::small_parallel_work(&make(8, 4864, 68), 76));
    assert!(!alu::small_parallel_work(&make(8, 4863, 68), 76));
    assert!(alu::small_parallel_work(&packed::<F16>(8, 4864, 64), 76));
    assert!(!alu::small_parallel_work(&packed::<F16>(8, 4863, 64), 76));
    for args in [
        make(7, 8192, 64),
        make(4096, 15, 64),
        make(42, 1024, 60),
        make(42, 1024, 65),
        make(64, 128, 64),
    ] {
        assert!(!alu::small_parallel_work(&args, 64));
    }
    assert!(!alu::small_parallel_work(&make(42, 1024, 64), 0));
    let mut args = make(42, 1024, 64);
    args.lhs = Global::new(0x1008 as *const BF16);
    args.rhs = Global::new(0x2008 as *const BF16);
    assert!(alu::small_parallel_work(&args, 76));
    args.lhs = Global::new(0x1002 as *const BF16);
    assert!(!alu::small_parallel_work(&args, 76));
    args.lhs = Global::new(0x1000 as *const BF16);
    args.rhs = Global::new(0x2002 as *const BF16);
    assert!(!alu::small_parallel_work(&args, 76));
    let mut args = make(42, 1024, 64);
    args.batch_rank = 1;
    assert!(!alu::small_parallel_work(&args, 76));
}
