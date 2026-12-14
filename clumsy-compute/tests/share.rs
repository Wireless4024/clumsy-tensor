//! A CPU launch divides RawTensor traversals among shares; the entry is unchanged.
use clumsy_compute::{
    Contiguous,
    RawTensor,
    Strided,
    element::prepare_divisor,
    execution::{
        Share,
        share,
        with_share,
    },
    ops::{
        Add,
        Fma,
    },
    raw_tensor::InlineSchedule,
    work::LazyWork,
};
use std::sync::atomic::{
    AtomicUsize,
    Ordering,
};

const COUNTS: [u32; 7] = [1, 2, 3, 5, 16, 33, 1000];
const LENGTHS: [usize; 9] = [0, 1, 15, 16, 17, 67, 259, 1027, 4099];
const GUARD: u32 = 0xdead_beef;

/// Run `entry` once per share of a `count`-share launch, one after another.
fn launch(count: u32, entry: impl Fn()) {
    for index in 0..count {
        // SAFETY: every caller's entry is a RawTensor traversal over operands
        // that outlive the loop, and every share runs before the outputs are read.
        unsafe { with_share(index, count, &entry) };
    }
    assert_eq!(share(), Share::WHOLE);
}

/// `entry(output, calls)` must write `expected` between two guards and call its
/// operation the same number of times for every share count: together, each
/// output is computed exactly once.
fn exactly_once(expected: &[u32], entry: impl Fn(*mut u32, &AtomicUsize)) {
    let mut whole_calls = None;
    for count in COUNTS {
        let mut out = vec![GUARD; expected.len() + 2];
        let calls = AtomicUsize::new(0);
        let target = out.as_mut_ptr().wrapping_add(1);
        launch(count, || entry(target, &calls));
        assert_eq!(&out[1..=expected.len()], expected, "{count} shares");
        assert_eq!((out[0], out[expected.len() + 1]), (GUARD, GUARD), "{count} shares");
        let calls = calls.into_inner();
        assert_eq!(*whole_calls.get_or_insert(calls), calls, "{count} shares");
    }
}

#[test]
fn contiguous_maps_of_every_arity_compute_each_output_once() {
    for len in LENGTHS {
        let a: Vec<u32> = (0..len as u32).map(|i| i * 3 + 1).collect();
        let b: Vec<u32> = (0..len as u32).map(|i| i * 5 + 2).collect();
        let c: Vec<u32> = (0..len as u32).map(|i| i * 7 + 3).collect();
        let [lhs, rhs, third] = [&a, &b, &c].map(|v| RawTensor::from_raw_parts(v.as_ptr(), Contiguous::new(len)));
        let view = |target| RawTensor::from_raw_parts_mut(target, Contiguous::new(len));

        let unary: Vec<u32> = a.iter().map(|a| a ^ 0x55).collect();
        exactly_once(&unary, |target, calls| unsafe {
            lhs.map(&view(target), &|a: u32| {
                calls.fetch_add(1, Ordering::Relaxed);
                a ^ 0x55
            });
        });

        let binary: Vec<u32> = (0..len).map(|i| a[i] + b[i]).collect();
        exactly_once(&binary, |target, calls| unsafe {
            lhs.map2(&rhs, &view(target), &|a: u32, b: u32| {
                calls.fetch_add(1, Ordering::Relaxed);
                a + b
            });
        });
        // The deferred flat mapping: one byte cursor for equal widths.
        exactly_once(&binary, |target, calls| unsafe {
            lhs.map2_contiguous(rhs, view(target), |a: u32, b: u32| {
                calls.fetch_add(1, Ordering::Relaxed);
                a + b
            })
            .execute();
        });

        let ternary: Vec<u32> = (0..len).map(|i| a[i] * b[i] + c[i]).collect();
        exactly_once(&ternary, |target, calls| unsafe {
            lhs.map3(&rhs, &third, &view(target), &|a: u32, b: u32, c: u32| {
                calls.fetch_add(1, Ordering::Relaxed);
                a * b + c
            });
        });
    }
}

#[test]
fn flat_maps_with_other_operand_widths_compute_each_output_once() {
    for len in LENGTHS {
        let a: Vec<u32> = (0..len as u32).map(|i| i * 3 + 1).collect();
        let wide: Vec<u64> = (0..len as u64).map(|i| i * 11 + 4).collect();
        let lhs = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(len));
        let rhs = RawTensor::from_raw_parts(wide.as_ptr(), Contiguous::new(len));
        let expected: Vec<u32> = (0..len).map(|i| a[i] + wide[i] as u32).collect();
        // Typed element offsets: the operands differ in width.
        exactly_once(&expected, |target, calls| unsafe {
            lhs.map2_contiguous(
                rhs,
                RawTensor::from_raw_parts_mut(target, Contiguous::new(len)),
                |a: u32, b: u64| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    a + b as u32
                },
            )
            .execute();
        });
        // Two byte cursors: the output is narrower than its inputs.
        let narrow: Vec<u8> = a.iter().map(|&a| a as u8).collect();
        for count in COUNTS {
            let mut out = vec![0xa5u8; len + 2];
            let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr().wrapping_add(1), Contiguous::new(len));
            launch(count, || unsafe {
                lhs.map_scalar(&output, |a| a as u8);
            });
            assert_eq!(&out[1..=len], &narrow, "{count} shares");
            assert_eq!((out[0], out[len + 1]), (0xa5, 0xa5));
        }
    }
}

#[test]
fn strided_and_broadcast_maps_compute_each_output_once() {
    let a: Vec<u32> = (0..3000).collect();
    let b: Vec<u32> = (0..3000).map(|i| i * 2).collect();
    for (dims, sa, sb) in [
        ([3, 17], [24, 1], [0, 1]),
        ([17, 3], [1, 24], [1, 0]),
        ([3, 17], [48, 2], [40, 2]),
        ([40, 24], [24, 1], [0, 1]),
        ([40, 24], [24, 1], [24, 1]),
        ([5, 64], [64, 1], [1, 0]),
    ] {
        let n = dims[0] * dims[1];
        let lhs = RawTensor::from_raw_parts(a.as_ptr().wrapping_add(1), Strided::new(dims, sa));
        let rhs = RawTensor::from_raw_parts(b.as_ptr().wrapping_add(2), Strided::new(dims, sb));
        let expected: Vec<u32> = (0..n)
            .map(|i| {
                let [r, k] = [i / dims[1], i % dims[1]];
                a[1 + r * sa[0] + k * sa[1]] + b[2 + r * sb[0] + k * sb[1]]
            })
            .collect();
        exactly_once(&expected, |target, calls| unsafe {
            lhs.map2(
                &rhs,
                &RawTensor::from_raw_parts_mut(target, Contiguous::new(n)),
                &|a: u32, b: u32| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    a + b
                },
            );
        });
        exactly_once(&expected, |target, calls| unsafe {
            lhs.map2_strided(
                rhs,
                RawTensor::from_raw_parts_mut(target, Contiguous::new(n)),
                |a, b| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    a + b
                },
            )
            .execute();
        });
    }
}

#[test]
fn prepared_inline_schedules_compute_each_output_once() {
    let a: Vec<u32> = (0..3000).collect();
    let b: Vec<u32> = (0..3000).map(|i| i * 2).collect();
    // A schedule is native geometry and a CPU share ignores it: every one must divide alike.
    for schedule in [
        InlineSchedule::Tiles2,
        InlineSchedule::GridStride1,
        InlineSchedule::GridStride2,
    ] {
        // Broadcast, transposed and stepped operands, below and above one native tile.
        for (dims, sa, sb) in [
            ([3, 17], [24, 1], [0, 1]),
            ([17, 3], [1, 24], [1, 0]),
            ([3, 17], [48, 2], [40, 2]),
            ([40, 24], [24, 1], [0, 1]),
            ([24, 40], [1, 24], [1, 24]),
            ([5, 64], [64, 1], [1, 0]),
        ] {
            let n = dims[0] * dims[1];
            let dividers = [dims[0] as u32, dims[1] as u32, 1, 1, 1, 1].map(prepare_divisor);
            let (multipliers, shifts) = (dividers.map(|d| d.0), dividers.map(|d| d.1));
            let lhs = RawTensor::from_raw_parts(a.as_ptr().wrapping_add(1), Strided::new(dims, sa));
            let rhs = RawTensor::from_raw_parts(b.as_ptr().wrapping_add(2), Strided::new(dims, sb));
            let expected: Vec<u32> = (0..n)
                .map(|i| {
                    let [r, k] = [i / dims[1], i % dims[1]];
                    a[1 + r * sa[0] + k * sa[1]] + b[2 + r * sb[0] + k * sb[1]]
                })
                .collect();
            exactly_once(&expected, |target, calls| unsafe {
                lhs.map2_inline_strided(
                    rhs,
                    RawTensor::from_raw_parts_mut(target, Contiguous::new(n)),
                    [&multipliers, &shifts],
                    schedule,
                    |a, b| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        a + b
                    },
                )
                .execute();
            });
        }
        for n in [0usize, 1, 255, 256, 257, 1027] {
            let mut planes = [[0; 6]; 2];
            (planes[0][0], planes[1][0]) = prepare_divisor(n.max(1) as u32);
            let expected: Vec<u32> = (0..n as u32).map(|at| at * 3).collect();
            exactly_once(&expected, |target, calls| unsafe {
                RawTensor::from_raw_parts_mut(target, Contiguous::new(n))
                    .generate_inline_strided::<1, 1, usize>(
                        Strided::new([n], [3]),
                        |_| [3],
                        [&planes[0], &planes[1]],
                        schedule,
                        |[offset]| {
                            calls.fetch_add(1, Ordering::Relaxed);
                            offset as u32
                        },
                    )
                    .execute();
            });
        }
    }
}

#[test]
fn named_packet_operations_match_the_whole_mapping_bit_for_bit() {
    for len in LENGTHS {
        let a: Vec<f32> = (0..len).map(|i| i as f32 * 0.37 - 11.).collect();
        let b: Vec<f32> = (0..len).map(|i| 1e-3 * i as f32 + 0.5).collect();
        let c: Vec<f32> = (0..len).map(|i| 7. - i as f32).collect();
        let [lhs, rhs, third] = [&a, &b, &c].map(|v| RawTensor::from_raw_parts(v.as_ptr(), Contiguous::new(len)));
        let sums: Vec<u32> = (0..len).map(|i| (a[i] + b[i]).to_bits()).collect();
        let fused: Vec<u32> = (0..len).map(|i| a[i].mul_add(b[i], c[i]).to_bits()).collect();
        for count in COUNTS {
            let mut out = vec![f32::NAN; len];
            let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(len));
            launch(count, || unsafe { lhs.map2(&rhs, &output, &Add) });
            assert_eq!(
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                sums,
                "{count} shares"
            );
            out.fill(f32::NAN);
            launch(count, || unsafe { lhs.map3(&rhs, &third, &output, &Fma::default()) });
            assert_eq!(
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                fused,
                "{count} shares"
            );
        }
    }
}

#[test]
fn generation_fill_and_copy_follow_the_share() {
    for len in LENGTHS {
        let source: Vec<u32> = (0..len as u32).map(|i| i * 9 + 5).collect();
        let input = RawTensor::from_raw_parts(source.as_ptr(), Contiguous::new(len));
        for count in COUNTS {
            let mut out = vec![GUARD; len];
            let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(len));
            let calls = AtomicUsize::new(0);
            launch(count, || unsafe {
                output.generate(|index| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    index as u32 * 2
                });
            });
            assert_eq!(out, (0..len as u32).map(|i| i * 2).collect::<Vec<_>>());
            assert_eq!(calls.into_inner(), len);
            launch(count, || unsafe { output.fill(7) });
            assert_eq!(out, vec![7; len]);
            launch(count, || unsafe { input.copy_to(&output) });
            assert_eq!(out, source);
        }
    }
}

#[test]
fn one_share_maps_one_consecutive_block_and_leaves_the_rest() {
    let a: Vec<u32> = (0..1000).collect();
    let lhs = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(1000));
    let mut out = vec![GUARD; 1000];
    let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(1000));
    // SAFETY: the untouched outputs are compared as the initialized guard they hold.
    unsafe {
        with_share(1, 4, || {
            lhs.map2_contiguous(lhs, output, |a: u32, b: u32| a + b).execute()
        });
    }
    for (index, &value) in out.iter().enumerate() {
        let expected = if (250..500).contains(&index) {
            2 * index as u32
        } else {
            GUARD
        };
        assert_eq!(value, expected, "output {index}");
    }
}

#[test]
fn shares_on_their_own_threads_complete_one_mapping() {
    const LEN: usize = 100_003;
    let a: Vec<f32> = (0..LEN).map(|i| i as f32 * 0.25).collect();
    let b: Vec<f32> = (0..LEN).map(|i| 3. - i as f32).collect();
    let expected: Vec<f32> = (0..LEN).map(|i| a[i] + b[i]).collect();
    // The packet a launch hands every share: addresses and a length.
    #[derive(Clone, Copy)]
    struct Packet(*const f32, *const f32, *mut f32);
    // SAFETY: the vectors outlive the scope below and shares write disjoint outputs.
    unsafe impl Send for Packet {}
    unsafe impl Sync for Packet {}
    impl Packet {
        /// The entry: one flat addition, written without a share in sight.
        unsafe fn add(self) {
            let [lhs, rhs] = [self.0, self.1].map(|p| RawTensor::from_raw_parts(p, Contiguous::new(LEN)));
            let output = RawTensor::from_raw_parts_mut(self.2, Contiguous::new(LEN));
            unsafe { lhs.map2(&rhs, &output, &Add) };
        }
    }
    for count in [1u32, 2, 7, 16] {
        let mut out = vec![f32::NAN; LEN];
        let packet = Packet(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
        std::thread::scope(|scope| {
            for index in 0..count {
                scope.spawn(move || {
                    let packet = packet;
                    // SAFETY: the scope joins every share before `out` is read.
                    unsafe { with_share(index, count, || packet.add()) };
                    assert_eq!(share(), Share::WHOLE);
                });
            }
        });
        assert_eq!(out, expected, "{count} shares");
    }
}

#[test]
fn a_job_sees_the_whole_domain_so_nested_work_is_complete() {
    let a: Vec<u32> = (0..64).collect();
    let lhs = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(64));
    let mut out = vec![GUARD; 64];
    let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(64));
    launch(4, || unsafe {
        lhs.map(&output, &|x: u32| {
            assert_eq!(share(), Share::WHOLE);
            let mut inner = [0u32; 9];
            RawTensor::from_raw_parts_mut(inner.as_mut_ptr(), Contiguous::new(9)).fill(x);
            inner.iter().sum::<u32>()
        });
        assert_ne!(share(), Share::WHOLE);
    });
    assert_eq!(out, (0..64).map(|x| x * 9).collect::<Vec<u32>>());

    // The flat byte cursor of equal operand widths takes its share as well.
    let mut out = vec![GUARD; 64];
    let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(64));
    launch(4, || unsafe {
        lhs.map2_contiguous(lhs, output, |x: u32, y: u32| {
            assert_eq!(share(), Share::WHOLE);
            let mut inner = [0u32; 9];
            RawTensor::from_raw_parts_mut(inner.as_mut_ptr(), Contiguous::new(9)).fill(x + y);
            inner.iter().sum::<u32>()
        })
        .execute();
        assert_ne!(share(), Share::WHOLE);
    });
    assert_eq!(out, (0..64).map(|x| x * 18).collect::<Vec<u32>>());
}

#[test]
fn a_job_that_unwinds_gives_the_share_back() {
    let a: Vec<u32> = (0..64).collect();
    let lhs = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(64));
    let mut out = vec![GUARD; 64];
    let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(64));
    // SAFETY: one share on purpose; only its block of `out` is read as mapped.
    unsafe {
        with_share(1, 4, || {
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                lhs.map(&output, &|_: u32| -> u32 { std::panic::resume_unwind(Box::new(())) });
            }));
            assert!(unwound.is_err());
            assert_eq!((share().index(), share().count()), (1, 4));
            // The next traversal of this share still maps its own block only.
            lhs.map(&output, &|x: u32| x + 1);
        });
    }
    assert_eq!(share(), Share::WHOLE);
    for (i, &value) in out.iter().enumerate() {
        assert_eq!(
            value,
            if (16..32).contains(&i) { i as u32 + 1 } else { GUARD },
            "output {i}"
        );
    }
}
