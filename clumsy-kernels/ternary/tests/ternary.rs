//! Independent coordinate oracle for Where/FMA/clamp traversal.
use clumsy_compute::{
    TypedKernel,
    element::packet::Axes,
    execution::with_share,
    memory::Global,
    ops::{
        Fma,
        Policy,
    },
};
use clumsy_kernels_ternary::{
    WhereArgs,
    WhereKernel,
    clamp::{
        ClampArgs,
        ClampKernel,
    },
    fma::{
        FmaArgs,
        FmaKernel,
    },
};

#[test]
fn flat_forwards_write_each_output_in_exactly_one_share() {
    const LEN: usize = 4099; // Above where's packet cutoff, with a scalar tail.
    #[repr(align(64))]
    struct Output([f32; LEN + 1]);
    // Separate, equally aligned destinations make overlapping writes observable
    // even if the workers would have written identical bits.
    let check = |dispatch: &dyn Fn(*mut f32)| {
        let mut outputs = [const { Output([f32::NAN; LEN + 1]) }; 5];
        for (i, output) in outputs.iter_mut().enumerate() {
            // SAFETY: all five shares run before inspection; the flat packets
            // below use initialized LEN-element inputs and disjoint outputs.
            unsafe { with_share(i as u32, 5, || dispatch(output.0.as_mut_ptr())) };
        }
        for i in 0..LEN {
            assert_eq!(
                outputs.iter().filter(|out| !out.0[i].is_nan()).count(),
                1,
                "element {i}"
            );
        }
        assert!(outputs.iter().all(|out| out.0[LEN].is_nan()));
    };
    let mask = [1i64; LEN];
    let values = [2f32; LEN];
    let p = values.as_ptr();
    // SAFETY: check supplies the fresh output. All three flat inputs cover LEN
    // elements, including the repeated read-only value operand.
    unsafe {
        check(&|out| {
            <i64 as WhereKernel<f32>>::KERNEL.dispatch(WhereArgs::new(mask.as_ptr(), p, p, out, LEN));
        });
        check(&|out| {
            <f32 as FmaKernel>::KERNEL.dispatch(FmaArgs::new(p, p, p, out, LEN, Fma(Policy::Full)));
        });
        check(&|out| {
            <f32 as ClampKernel>::KERNEL.dispatch(ClampArgs {
                input: Global::new(p),
                min: Global::new(p),
                max: Global::new(p),
                output: Global::new_mut(out),
                axes: Axes::flat(),
                len: LEN as u64,
            });
        });
    }
}

/// The entry that takes any packet, then the one that takes only this layout:
/// external axes have no entry of their own.
fn entries<A>(axes: &Axes<6>, [any, contiguous, inline]: [TypedKernel<A>; 3]) -> Vec<TypedKernel<A>> {
    let mut entries = vec![any];
    if axes.is_contiguous() {
        entries.push(contiguous);
    } else if axes.has_narrow_dividers() {
        entries.push(inline);
    }
    entries
}

fn check(dims: &[usize], strides: [Vec<usize>; 3]) {
    check_at(dims, strides.clone(), [0; 3], 0);
    check_at(dims, strides, [2, 3, 5], 7);
}
fn check_at(dims: &[usize], strides: [Vec<usize>; 3], origins: [usize; 3], prefix: usize) {
    let rank = dims.len();
    let len = if rank == 0 { 17 } else { dims.iter().product() };
    let spans = strides.each_ref().map(|s| {
        if rank == 0 {
            len
        } else {
            1 + dims.iter().zip(s).map(|(&d, &s)| (d - 1) * s).sum::<usize>()
        }
    });
    let values: [Vec<f32>; 3] = core::array::from_fn(|j| {
        (0..origins[j] + spans[j] + 1)
            .map(|i| (i as f32 % 17. - 8.) * 0.25)
            .collect()
    });
    let mask: Vec<i64> = (0..origins[0] + spans[0] + 1)
        .map(|i| if i % 3 == 0 { 0 } else { -(i as i64) - 1 })
        .collect();
    let axes: Vec<u64> = dims.iter().chain(strides.iter().flatten()).map(|&v| v as u64).collect();
    let initial = vec![-999f32; prefix + len + 11];
    let mut expected_where = initial.clone();
    let mut expected_fma = initial.clone();
    let mut expected_clamp = initial.clone();
    let mut coordinates = vec![0; rank];
    for at in 0..len {
        // A forward odometer is independent of the production quotient/remainder decoder.
        let offsets = strides.each_ref().map(|s| {
            if rank == 0 {
                at
            } else {
                coordinates.iter().zip(s).map(|(&c, &s)| c * s).sum()
            }
        });
        let [x, y, z] = core::array::from_fn(|j| values[j][origins[j] + offsets[j]]);
        expected_where[prefix + at] = if mask[origins[0] + offsets[0]] != 0 { y } else { z };
        expected_fma[prefix + at] = x.mul_add(y, z);
        expected_clamp[prefix + at] = x.max(y).min(z);
        for axis in (0..rank).rev() {
            coordinates[axis] += 1;
            if coordinates[axis] != dims[axis] {
                break;
            }
            coordinates[axis] = 0;
        }
    }
    let inline = Axes::<6>::try_prepared::<3>(&axes, rank, len);
    for prepared in [false, true] {
        let packet = |output: *mut f32| {
            let args = WhereArgs::new(
                mask.as_ptr().wrapping_add(origins[0]),
                values[1].as_ptr().wrapping_add(origins[1]),
                values[2].as_ptr().wrapping_add(origins[2]),
                output,
                len,
            )
            .with_strides(axes.as_ptr(), rank);
            match inline {
                Some(inline) if prepared => args.with_inline(inline),
                _ => args,
            }
        };
        for kernel in entries(
            &packet(core::ptr::null_mut()).axes,
            [
                <i64 as WhereKernel<f32>>::KERNEL,
                <i64 as WhereKernel<f32>>::CONTIGUOUS,
                <i64 as WhereKernel<f32>>::INLINE_GRID_STRIDE1,
            ],
        ) {
            let mut selected = initial.clone();
            unsafe {
                kernel.dispatch(packet(selected.as_mut_ptr().wrapping_add(prefix)));
            }
            assert_eq!(
                selected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected_where.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{}",
                kernel.name()
            );
        }
        for policy in [Policy::Full, Policy::Approx] {
            let packet = |output: *mut f32| {
                let args = FmaArgs::new(
                    values[0].as_ptr().wrapping_add(origins[0]),
                    values[1].as_ptr().wrapping_add(origins[1]),
                    values[2].as_ptr().wrapping_add(origins[2]),
                    output,
                    len,
                    Fma(policy),
                )
                .with_strides(axes.as_ptr(), rank);
                match inline {
                    Some(inline) if prepared => args.with_inline(inline),
                    _ => args,
                }
            };
            for kernel in entries(
                &packet(core::ptr::null_mut()).axes,
                [
                    <f32 as FmaKernel>::KERNEL,
                    <f32 as FmaKernel>::CONTIGUOUS,
                    <f32 as FmaKernel>::INLINE_GRID_STRIDE1,
                ],
            ) {
                let mut fused = initial.clone();
                unsafe {
                    kernel.dispatch(packet(fused.as_mut_ptr().wrapping_add(prefix)));
                }
                assert_eq!(fused, expected_fma, "{}", kernel.name());
            }
        }
    }
    for prepared in [false, true] {
        let mut clamped = initial.clone();
        let external = if rank == 0 {
            Axes::flat()
        } else {
            Axes::external(Global::new(axes.as_ptr()), rank)
        };
        let axes = if prepared {
            Axes::<6>::try_prepared::<3>(&axes, rank, len).unwrap_or(external)
        } else {
            external
        };
        unsafe {
            <f32 as ClampKernel>::KERNEL.dispatch(ClampArgs {
                input: Global::new(values[0].as_ptr().wrapping_add(origins[0])),
                min: Global::new(values[1].as_ptr().wrapping_add(origins[1])),
                max: Global::new(values[2].as_ptr().wrapping_add(origins[2])),
                output: Global::new_mut(clamped.as_mut_ptr().wrapping_add(prefix)),
                axes,
                len: len as u64,
            });
        }
        assert_eq!(
            clamped.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected_clamp.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
#[test]
fn dense_strided_broadcast_origins_and_unbounded_rank_match_coordinates() {
    check(&[], [vec![], vec![], vec![]]);
    // Only singleton axes prepare to a flat packet: one element at each origin.
    check(&[1, 1], [vec![0, 0], vec![1, 1], vec![0, 1]]);
    check(&[1, 1], [vec![7, 2], vec![3, 8], vec![1, 0]]);
    check(&[17], [vec![2], vec![1], vec![0]]);
    for columns in [4, 32, 33, 255, 256, 257] {
        check(&[3, columns], [vec![columns, 1], vec![0, 1], vec![columns, 1]]);
    }
    check(&[3, 32], [vec![32, 1], vec![1, 0], vec![0, 1]]);
    check(
        &[2, 3, 2, 3, 2, 3],
        [
            vec![108, 36, 18, 6, 3, 1],
            vec![0, 1, 0, 3, 0, 9],
            vec![1, 2, 6, 12, 36, 72],
        ],
    );
    check(
        &[2; 7],
        core::array::from_fn(|_| (0..7).map(|axis| 1 << (6 - axis)).collect()),
    );
    for rank in [2, 4, 129] {
        let mut dims = vec![1; rank];
        dims[0] = 3;
        dims[rank - 1] = 5;
        let mut strides: [Vec<usize>; 3] = core::array::from_fn(|_| vec![0; rank]);
        for (s, [first, last]) in strides.iter_mut().zip([[1, 3], [7, 1], [0, 2]]) {
            s[0] = first;
            s[rank - 1] = last;
        }
        check(&dims, strides);
    }
}

#[test]
fn inline_where_rejects_wide_counts_and_offsets_without_narrowing() {
    assert!(
        clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(
            &[65536, 32768, 32768, 1, 0, 1, 32768, 1],
            2,
            1usize << 31
        )
        .is_none()
    );
    assert!(clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&[2, 1u64 << 32, 0, 1], 1, 2).is_none());
    assert!(clumsy_compute::element::packet::Axes::<6>::try_prepared::<3>(&[3, 1, 1, 1], 1, 2).is_none());
}
#[test]
fn dense_where_cutoff_preserves_selected_bits_origins_and_guards() {
    for len in [4095, 4096, 4097] {
        let mask: Vec<i64> = (0..len + 3).map(|i| if i % 4 == 0 { 0 } else { i64::MIN }).collect();
        let a: Vec<f64> = (0..len + 5)
            .map(|i| f64::from_bits([0x8000_0000_0000_0000, 0x7ff8_0000_0000_1234, 1][i % 3]))
            .collect();
        let b: Vec<f64> = (0..len + 7)
            .map(|i| f64::from_bits([0x7ff8_0000_0000_5678, 0, 0x3ff0_0000_0000_0000][i % 3]))
            .collect();
        for prefix in [1, 4] {
            let mut output = vec![-999f64; prefix + len + 7];
            let mut expected = output.clone();
            for at in 0..len {
                expected[prefix + at] = if mask[at + 1] != 0 { a[at + 2] } else { b[at + 3] };
            }
            let args = WhereArgs::new(
                mask.as_ptr().wrapping_add(1),
                a.as_ptr().wrapping_add(2),
                b.as_ptr().wrapping_add(3),
                output.as_mut_ptr().wrapping_add(prefix),
                len,
            );
            unsafe {
                <i64 as WhereKernel<f64>>::KERNEL.dispatch(args);
            }
            assert_eq!(
                output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn empty_work_never_reads_payload_or_metadata() {
    for rank in [0, 2, 129] {
        let args = WhereArgs::<i64, f32>::new(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            0,
        )
        .with_strides(core::ptr::null(), rank);
        unsafe {
            <i64 as WhereKernel<f32>>::KERNEL.dispatch(args);
            <i64 as WhereKernel<f32>>::CONTIGUOUS.dispatch(args);
        }
        let args = FmaArgs::<f32>::new(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            0,
            Fma(Policy::Full),
        )
        .with_strides(core::ptr::null(), rank);
        unsafe {
            <f32 as FmaKernel>::KERNEL.dispatch(args);
            <f32 as FmaKernel>::CONTIGUOUS.dispatch(args);
        }
        unsafe {
            <f32 as ClampKernel>::KERNEL.dispatch(ClampArgs {
                input: Global::new(core::ptr::null()),
                min: Global::new(core::ptr::null()),
                max: Global::new(core::ptr::null()),
                output: Global::new_mut(core::ptr::null_mut()),
                axes: Axes::external(Global::new(core::ptr::null()), rank),
                len: 0,
            });
        }
    }
}

#[test]
fn clamp_preserves_nan_payload_priority_and_signed_zero() {
    let nan_a = f32::from_bits(0x7fc0_1234);
    let nan_b = f32::from_bits(0xffc0_5678);
    let nan_c = f32::from_bits(0x7fc0_9abc);
    let input = [nan_a, -0., 0., 5., 0., 0., nan_a];
    let min = [0., 0., -0., 2., nan_b, -1., 0.];
    let max = [1., 1., -0., 1., nan_c, nan_c, nan_c];
    let expected = [nan_a, -0., 0., 1., nan_b, nan_c, nan_c].map(f32::to_bits);
    let metadata = [7, 1, 1, 1];
    for axes in [
        Axes::flat(),
        Axes::external(Global::new(metadata.as_ptr()), 1),
        Axes::<6>::try_prepared::<3>(&metadata, 1, 7).unwrap(),
    ] {
        let mut output = [-999f32; 9];
        unsafe {
            <f32 as ClampKernel>::KERNEL.dispatch(ClampArgs {
                input: Global::new(input.as_ptr()),
                min: Global::new(min.as_ptr()),
                max: Global::new(max.as_ptr()),
                output: Global::new_mut(output.as_mut_ptr().wrapping_add(1)),
                axes,
                len: 7,
            });
        }
        assert_eq!(output[1..8].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected);
        assert_eq!([output[0], output[8]], [-999.; 2]);
    }
}

/// The launch context of a card the plans below are sized for.
fn hardware() -> (clumsy_compute::launch::Gpu, clumsy_compute::launch::KernelResources) {
    (
        clumsy_compute::launch::Gpu {
            backend: clumsy_compute::launch::Backend::Cuda,
            compute_capability: (8, 9),
            compute_unit_count: 4,
            multiprocessor_count: 4,
            subgroup_size: 32,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [i32::MAX as u32, 65535, 65535],
            max_work_items_per_multiprocessor: 1536,
            max_workgroups_per_multiprocessor: 24,
            registers_per_workgroup: 65536,
            registers_per_multiprocessor: 65536,
            shared_bytes_per_multiprocessor: 102400,
            shared_bytes_per_workgroup: 49152,
            shared_bytes_per_workgroup_optin: 99328,
            l2_bytes: 1 << 20,
        },
        clumsy_compute::launch::KernelResources {
            max_work_items_per_workgroup: 1024,
            registers_per_work_item: 16,
            static_shared_bytes: 0,
            local_bytes: 0,
            max_dynamic_shared_bytes: 49152,
        },
    )
}

/// A layout's entry admits and plans one job per element of the packets it
/// indexes, refuses every other packet without reading its axes, and skips
/// empty work whatever the packet.
#[test]
fn layout_entries_admit_only_the_packets_they_index() {
    use clumsy_compute::launch::{
        LaunchContext,
        LaunchDecision,
        LaunchError,
    };
    let (gpu, function) = hardware();
    let context = LaunchContext {
        gpu: &gpu,
        function: &function,
    };
    // Three rows of five: a row broadcast as the true values.
    let axes = [3u64, 5, 5, 1, 0, 1, 5, 1];
    let inline = Axes::<6>::try_prepared::<3>(&axes, 2, 15).unwrap();
    assert!(inline.has_narrow_dividers());
    // Tensor clamp uses one entry for flat and prepared axes. Its native plan
    // also accepts external axes; only the shader must refuse them.
    let clamp = <f32 as ClampKernel>::KERNEL.admission().unwrap();
    let packet = |axes| ClampArgs {
        input: Global::new(core::ptr::null()),
        min: Global::new(core::ptr::null()),
        max: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes,
        len: 15,
    };
    assert_eq!(clamp(&packet(Axes::flat())), Ok(15));
    assert_eq!(clamp(&packet(inline)), Ok(15));
    assert!(clamp(&packet(inline.without_dividers())).is_err());
    assert!(clamp(&packet(Axes::external(Global::new(core::ptr::null()), 2))).is_err());
    let not_flat = LaunchError::InvalidWork("contiguous entry requires contiguous inputs");
    let not_inline = LaunchError::InvalidWork("inline-strided entry requires prepared bounded axes");
    macro_rules! admits {
        ($flat:expr, $empty:expr, $contiguous:expr, $indexed:expr) => {{
            let (flat, empty) = ($flat, $empty);
            let prepared = flat.with_inline(inline);
            // Neither predicate reads the external words.
            let external = flat.with_strides(core::ptr::null(), 2);
            let (contiguous, indexed) = ($contiguous, $indexed);
            let admit = contiguous.admission().unwrap();
            assert_eq!(admit(&flat), Ok(15));
            assert!(
                matches!(contiguous.plan(&flat, &(), &context), Ok(LaunchDecision::Run(plan)) if plan.work_items == 15)
            );
            for refused in [prepared, external] {
                assert_eq!(admit(&refused), Err(not_flat));
                assert_eq!(contiguous.plan(&refused, &(), &context).err(), Some(not_flat));
            }
            let admit = indexed.admission().unwrap();
            assert_eq!(admit(&prepared), Ok(15));
            assert!(
                matches!(indexed.plan(&prepared, &(), &context), Ok(LaunchDecision::Run(plan)) if plan.work_items == 15)
            );
            for refused in [flat, external] {
                assert_eq!(admit(&refused), Err(not_inline));
                assert_eq!(indexed.plan(&refused, &(), &context).err(), Some(not_inline));
            }
            for kernel in [contiguous, indexed] {
                for packet in [empty, empty.with_strides(core::ptr::null(), 2)] {
                    assert_eq!(kernel.admission().unwrap()(&packet), Ok(0));
                    assert_eq!(kernel.plan(&packet, &(), &context), Ok(LaunchDecision::Skip));
                }
            }
        }};
    }
    let selection = |len| {
        WhereArgs::<u8, f32>::new(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            len,
        )
    };
    admits!(
        selection(15),
        selection(0),
        <u8 as WhereKernel<f32>>::CONTIGUOUS,
        <u8 as WhereKernel<f32>>::INLINE_GRID_STRIDE1
    );
    let fused = |len| {
        FmaArgs::<f32>::new(
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null_mut(),
            len,
            Fma(Policy::Full),
        )
    };
    admits!(
        fused(15),
        fused(0),
        <f32 as FmaKernel>::CONTIGUOUS,
        <f32 as FmaKernel>::INLINE_GRID_STRIDE1
    );
}
