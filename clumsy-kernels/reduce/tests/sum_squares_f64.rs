#![cfg(feature = "alloc")]
use clumsy_compute::{
    BF16,
    Cast,
    CastImpl,
    DynLayout,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
    },
    memory::Global,
};
use clumsy_kernels_reduce::{
    PreparedReduce,
    SumSquaresF64Plan,
    arguments::{
        FullSumArgs,
        ReduceKernel,
        SumSquaresF64Args,
        SumSquaresF64Kernel,
    },
};

fn gpu(subgroup_size: u32) -> Gpu {
    Gpu {
        backend: Backend::Cuda,
        compute_capability: (8, 9),
        compute_unit_count: 76,
        multiprocessor_count: 76,
        subgroup_size,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [65535; 3],
        max_work_items_per_multiprocessor: 1536,
        max_workgroups_per_multiprocessor: 24,
        registers_per_workgroup: 65536,
        registers_per_multiprocessor: 65536,
        shared_bytes_per_multiprocessor: 102400,
        shared_bytes_per_workgroup: 49152,
        shared_bytes_per_workgroup_optin: 101376,
        l2_bytes: 0,
    }
}

#[derive(Clone)]
#[repr(align(32))]
struct Aligned([f64; 4]);

fn check<T: SumSquaresF64Kernel + CastImpl<f64>>(convert: impl Fn(f32) -> T, offsets: usize) {
    for len in [
        1usize, 2, 3, 31, 32, 63, 64, 127, 128, 129, 131, 511, 512, 513, 2047, 2048, 130560, 130561, 131072, 131073,
    ] {
        let facts = gpu(32);
        let prepared = PreparedReduce::new(&DynLayout::contiguous(&[len]).unwrap(), &[]).unwrap();
        let old = prepared.full_sum_plan(&facts).unwrap();
        let produced = SumSquaresF64Plan::new(len, &facts).unwrap();
        assert_eq!(produced.scratch_len(), old.scratch_len());
        for offset in 0..offsets {
            let source: Vec<T> = (0..len + offset)
                .map(|i| {
                    convert(match i % 19 {
                        0 => f32::from_bits(1),
                        1 => -0.,
                        2 => 8192.5,
                        _ => ((i % 37) as f32 - 18.) / 7.3,
                    })
                })
                .collect();
            let mut materialized = vec![Aligned([f64::NAN; 4]); len.div_ceil(4)];
            for i in 0..len {
                let x: f64 = source[offset + i].conv();
                materialized[i / 4].0[i % 4] = x * x;
            }
            let mut expected = [f64::NAN];
            let mut old_scratch = vec![f64::NAN; old.scratch_len()];
            let old_passes = old.bind(
                materialized.as_ptr().cast::<f64>(),
                expected.as_mut_ptr(),
                core::ptr::null(),
                old_scratch.as_mut_ptr(),
            );
            let mut actual = [37f64; 3];
            let mut scratch = vec![37f64; produced.scratch_len() + 2];
            // SAFETY: aligned materialized squares and scalar-aligned producer
            // origins cover len values; both guarded outputs/partials are disjoint.
            unsafe {
                for args in &old_passes {
                    <f64 as ReduceKernel>::FULL_SUM.dispatch(*args);
                }
                let passes = produced.bind(
                    source.as_ptr().add(offset),
                    actual.as_mut_ptr().add(1),
                    scratch.as_mut_ptr().add(1),
                );
                for _ in 0..2 {
                    scratch[1..1 + produced.scratch_len()].fill(f64::NAN);
                    for (new, old) in (&passes).into_iter().zip(&old_passes) {
                        assert_eq!(
                            (new.len, new.parts, new.work_items, new.vectorize, new.final_pass),
                            (old.len, old.parts, old.work_items, old.vectorize, old.final_pass)
                        );
                        T::SUM_SQUARES_F64.dispatch(*new);
                    }
                    assert_eq!(actual[1].to_bits(), expected[0].to_bits(), "len={len}, offset={offset}");
                }
            }
            assert_eq!(actual[0], 37.);
            assert_eq!(actual[2], 37.);
            assert_eq!(scratch[0], 37.);
            assert_eq!(scratch[scratch.len() - 1], 37.);
        }
    }
}

#[test]
fn produced_squares_match_materialized_f64_tree_and_alignment() {
    check::<f32>(|x| x, 5);
    check::<BF16>(BF16::from_f32, 9);
}

#[test]
fn final_fold_retains_width_when_partials_exceed_work_items() {
    let (len, parts, work_items) = (8357usize, 65usize, 32u32);
    let source: Vec<f32> = (0..len).map(|i| ((i % 37) as f32 - 18.) / 7.3).collect();
    let mut wide = vec![Aligned([f64::NAN; 4]); len.div_ceil(4)];
    for i in 0..len {
        wide[i / 4].0[i % 4] = f64::from(source[i]) * f64::from(source[i]);
    }
    let mut actual = [37f64; 3];
    let mut expected = [f64::NAN];
    let mut partials = vec![37f64; parts + 2];
    let mut old_partials = vec![f64::NAN; parts];
    // SAFETY: explicit metadata covers both dense inputs and all guarded
    // partial/output slots; final reads only initialized first-pass partials.
    unsafe {
        let first = SumSquaresF64Args {
            source: Global::new(source.as_ptr()),
            partial_source: Global::new(core::ptr::null()),
            output: Global::new_mut(partials.as_mut_ptr().add(1)),
            len: len as u64,
            parts: parts as u64,
            work_items,
            vectorize: 1,
            final_pass: 0,
            reserved: 0,
        };
        let old = FullSumArgs {
            source: Global::new(wide.as_ptr().cast::<f64>()),
            output: Global::new_mut(old_partials.as_mut_ptr()),
            axes: Global::<u64>::new(core::ptr::null()),
            len: len as u64,
            rank: 0,
            parts: parts as u64,
            work_items,
            vectorize: 1,
            final_pass: 0,
            reserved: 0,
        };
        for _ in 0..2 {
            partials[1..parts + 1].fill(f64::NAN);
            old_partials.fill(f64::NAN);
            <f32 as SumSquaresF64Kernel>::SUM_SQUARES_F64.dispatch(first);
            <f64 as ReduceKernel>::FULL_SUM.dispatch(old);
            <f32 as SumSquaresF64Kernel>::SUM_SQUARES_F64.dispatch(SumSquaresF64Args {
                partial_source: Global::new(partials.as_ptr().add(1)),
                output: Global::new_mut(actual.as_mut_ptr().add(1)),
                len: parts as u64,
                parts: 1,
                vectorize: 0,
                final_pass: 1,
                ..first
            });
            <f64 as ReduceKernel>::FULL_SUM.dispatch(FullSumArgs {
                source: Global::new(old_partials.as_ptr()),
                output: Global::new_mut(expected.as_mut_ptr()),
                len: parts as u64,
                parts: 1,
                vectorize: 0,
                final_pass: 1,
                ..old
            });
            assert_eq!(actual[1].to_bits(), expected[0].to_bits());
        }
    }
    assert_eq!([actual[0], actual[2], partials[0], partials[parts + 1]], [37.; 4]);
}

#[test]
fn produced_plan_preserves_full_sum_boundaries_and_launch_validation() {
    let resources = KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 0,
        static_shared_bytes: 4096,
        local_bytes: 0,
        max_dynamic_shared_bytes: 0,
    };
    for lanes in [32, 64] {
        let facts = gpu(lanes);
        assert!(SumSquaresF64Plan::new(0, &facts).is_none());
        assert_eq!(SumSquaresF64Plan::new(130560, &facts).unwrap().scratch_len(), 0);
        assert!(SumSquaresF64Plan::new(130561, &facts).unwrap().scratch_len() > 0);
        for len in [1usize, 127, 128, 129, 2048, 130561] {
            let p = SumSquaresF64Plan::new(len, &facts).unwrap();
            let passes = p.bind(core::ptr::null::<f32>(), core::ptr::null_mut(), core::ptr::null_mut());
            for args in &passes {
                let context = LaunchContext {
                    gpu: &facts,
                    function: &resources,
                };
                let LaunchDecision::Run(plan) = <f32 as SumSquaresF64Kernel>::SUM_SQUARES_F64
                    .plan(args, &(), &context)
                    .unwrap()
                else {
                    panic!("nonempty work")
                };
                assert_eq!(plan.config.workgroup_count[0], args.parts as u32);
                assert_eq!(plan.config.workgroup_size[0], args.work_items.max(lanes));
                for bad in [
                    SumSquaresF64Args { len: 0, ..*args },
                    SumSquaresF64Args { parts: 0, ..*args },
                    SumSquaresF64Args { work_items: 3, ..*args },
                    SumSquaresF64Args { vectorize: 2, ..*args },
                ] {
                    assert!(
                        <f32 as SumSquaresF64Kernel>::SUM_SQUARES_F64
                            .plan(&bad, &(), &context)
                            .is_err()
                    );
                }
            }
        }
    }
    assert!(SumSquaresF64Plan::new(128, &gpu(48)).is_none());
}
