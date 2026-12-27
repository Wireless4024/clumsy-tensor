#[cfg(feature = "alloc")]
#[path = "support/stack_memory.rs"]
mod stack_memory;
use clumsy_compute::{
    Contiguous,
    Layout,
    RawTensor,
    Simd128,
    Strided,
    memory::{
        Global,
        Memory,
    },
    ops::{
        Add,
        BinaryOp,
        Fma,
        TernaryOp,
        UnaryOp,
    },
};
#[cfg(feature = "alloc")]
use stack_memory::Buffer;

#[test]
fn views_reuse_existing_handles_layouts_and_access_permissions() {
    let input = [1u32, 2, 3, 4, 5];
    let mut output = [0u32; 5];
    let a = RawTensor::from_raw_parts(input.as_ptr(), Contiguous::new(input.len()));
    let out = RawTensor::from_raw_parts_mut(output.as_mut_ptr(), Contiguous::new(input.len()));
    assert_eq!(size_of_val(&a), size_of::<(Global<u32>, Contiguous)>());
    assert_eq!(a.as_ptr(), input.as_ptr());
    assert!(!a.is_empty());
    unsafe {
        a.copy_to(&out);
    }
    assert_eq!(output, input);
    unsafe {
        out.generate(|index| (index * 3) as u32);
    }
    assert_eq!(output, [0, 3, 6, 9, 12]);
    let readonly = out.read_only();
    assert_eq!(unsafe { readonly.read(3) }, 9);
    let (memory, layout) = readonly.into_parts();
    assert_eq!(memory.as_ptr(), output.as_ptr());
    assert_eq!(layout.numel(), 5);
}

#[test]
fn large_copy_preserves_logical_order_without_materializing_elements() {
    type Large = clumsy_compute::BigDecimal<4096>;
    let bytes = size_of::<Large>();
    for (dims, strides) in [
        ([2, 3], [3, 1]),
        ([2, 3], [1, 2]),
        ([2, 3], [8, 2]),
        ([2, 3], [0, 1]),
        ([0, 3], [3, 1]),
    ] {
        let len = dims[0] * dims[1];
        let span = if len == 0 {
            0
        } else {
            (dims[0] - 1) * strides[0] + (dims[1] - 1) * strides[1] + 1
        };
        let input: Vec<u8> = (0..span * bytes + 16).map(|i| (i * 37 + 11) as u8).collect();
        let mut output = vec![0xa5u8; len * bytes + 16];
        let mut expected = output.clone();
        for at in 0..len {
            let source = (at / dims[1] * strides[0] + at % dims[1] * strides[1]) * bytes + 3;
            expected[5 + at * bytes..5 + (at + 1) * bytes].copy_from_slice(&input[source..source + bytes]);
        }
        let source = if len == 0 {
            core::ptr::null()
        } else {
            input.as_ptr().wrapping_add(3).cast::<Large>()
        };
        let source = RawTensor::from_raw_parts(source, Strided::new(dims, strides));
        for compatibility_api in [false, true] {
            output.fill(0xa5);
            let target = if len == 0 {
                core::ptr::null_mut()
            } else {
                output.as_mut_ptr().wrapping_add(5).cast::<Large>()
            };
            let target = RawTensor::from_raw_parts_mut(target, Contiguous::new(len));
            unsafe {
                if compatibility_api {
                    clumsy_compute::data::copy(source.memory(), target.memory(), source.layout());
                } else {
                    source.copy_to(&target);
                }
            }
            assert_eq!(output, expected);
        }
    }
}

#[test]
fn independent_strides_and_broadcasts_map_without_an_owner_or_header_copy() {
    let a: Vec<f32> = (0..300).map(|i| i as f32 / 4.).collect();
    let b: Vec<f32> = (0..300).map(|i| i as f32 / 8.).collect();
    let c: Vec<f32> = (0..300).map(|i| i as f32 / 16.).collect();
    for (dims, sa, sb, sc) in [
        ([3, 17], [24, 1], [0, 1], [1, 0]),
        ([17, 3], [1, 24], [1, 0], [1, 32]),
        ([3, 17], [48, 2], [40, 2], [0, 0]),
        ([1, 17], [usize::MAX, 1], [0, 1], [0, 0]),
    ] {
        let n = dims[0] * dims[1];
        let mut out = vec![-999f32; n + 2];
        let lhs = RawTensor::from_raw_parts(a.as_ptr().wrapping_add(1), Strided::new(dims, sa));
        let rhs = RawTensor::from_raw_parts(b.as_ptr().wrapping_add(2), Strided::new(dims, sb));
        let third = RawTensor::from_raw_parts(c.as_ptr().wrapping_add(3), Strided::new(dims, sc));
        let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr().wrapping_add(1), Contiguous::new(n));
        unsafe {
            lhs.map2(&rhs, &output, &Add);
        }
        for i in 0..n {
            let [r, k] = [i / dims[1], i % dims[1]];
            assert_eq!(out[i + 1], a[1 + r * sa[0] + k * sa[1]] + b[2 + r * sb[0] + k * sb[1]]);
        }
        unsafe {
            lhs.map3(&rhs, &third, &output, &Fma::default());
        }
        for i in 0..n {
            let [r, k] = [i / dims[1], i % dims[1]];
            assert_eq!(
                out[i + 1],
                a[1 + r * sa[0] + k * sa[1]].mul_add(b[2 + r * sb[0] + k * sb[1]], c[3 + r * sc[0] + k * sc[1]])
            );
        }
        assert_eq!(out[0], -999.);
        assert_eq!(out[n + 1], -999.);
    }
}

#[test]
fn closures_and_output_width_changes_keep_all_lanes_and_guard_bytes() {
    let input: Vec<u32> = (0..259).collect();
    let mut narrow = [0xa5u8; 261];
    let mut wide = [0xdead_beef_dead_beefu64; 261];
    let a = RawTensor::from_raw_parts(input.as_ptr(), Contiguous::new(259));
    for scalar in [false, true] {
        narrow.fill(0xa5);
        wide.fill(0xdead_beef_dead_beef);
        let out = RawTensor::from_raw_parts_mut(narrow.as_mut_ptr().wrapping_add(1), Contiguous::new(259));
        unsafe {
            if scalar {
                a.map2_scalar(&a, &out, |x, y| (x + y) as u8);
            } else {
                a.map2(&a, &out, &|x: u32, y: u32| (x + y) as u8);
            }
        }
        assert_eq!(&narrow[1..260], &(0..259).map(|i| (2 * i) as u8).collect::<Vec<_>>());
        assert_eq!((narrow[0], narrow[260]), (0xa5, 0xa5));
        let out = RawTensor::from_raw_parts_mut(wide.as_mut_ptr().wrapping_add(1), Contiguous::new(259));
        unsafe {
            if scalar {
                a.map_scalar(&out, |x| x as u64 * 1_000_000_000);
            } else {
                a.map(&out, &|x: u32| x as u64 * 1_000_000_000);
            }
        }
        for i in 0..259 {
            assert_eq!(wide[i + 1], i as u64 * 1_000_000_000);
        }
        assert_eq!((wide[0], wide[260]), (0xdead_beef_dead_beef, 0xdead_beef_dead_beef));
    }
}

struct Observe<const COMPLEX: bool>(std::cell::Cell<usize>);
macro_rules! observed {
    ($complex:literal,$trait:ident; $($name:ident),+) => {
        impl $trait<f32> for Observe<$complex> {
            type Output = f32;
            const COMPLEX:bool=$complex;
            fn scalar(&self, $($name: f32),+) -> f32 { 0. $(+ $name)+ }
            fn vector128(&self, $($name: Simd128<f32>),+) -> [f32;4] {
                self.0.set(self.0.get()+1);
                $(let $name = $name.into_buffer();)+
                core::array::from_fn(|i| 0. $(+ $name[i])+)
            }
        }
    };
}
observed!(false,UnaryOp; a);
observed!(false,BinaryOp; a,b);
observed!(false,TernaryOp; a,b,c);
observed!(true,UnaryOp; a);
observed!(true,BinaryOp; a,b);
observed!(true,TernaryOp; a,b,c);

#[test]
fn every_arity_preserves_named_packet_overrides_and_cpu_wide_defaults() {
    let a = [1f32; 67];
    let mut out = [0f32; 67];
    let a = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(67));
    let out_view = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(67));
    let op = Observe::<false>(std::cell::Cell::new(0));
    unsafe {
        a.map(&out_view, &op);
    }
    assert_eq!(out, [1.; 67]);
    assert_eq!(op.0.replace(0), 16);
    unsafe {
        a.map2(&a, &out_view, &op);
    }
    assert_eq!(out, [2.; 67]);
    assert_eq!(op.0.replace(0), 16);
    unsafe {
        a.map3(&a, &a, &out_view, &op);
    }
    assert_eq!(out, [3.; 67]);
    assert_eq!(op.0.get(), 16);
}

#[test]
fn preselected_packets_execute_proved_runs_and_keep_cpu_fallbacks() {
    #[repr(align(64))]
    struct Aligned([f32; 288]);
    let a = Aligned(core::array::from_fn(|i| i as f32 / 4.));
    let b = Aligned(core::array::from_fn(|i| i as f32 / 8.));
    for (dims, sa, sb, origins, prefix, packets) in [
        ([3, 16], [20, 1], [0, 1], [4, 4], 4, true),
        ([3, 16], [1, 0], [0, 1], [1, 4], 4, true),
        ([1, 19], [0, 1], [0, 0], [4, 1], 4, true),
        ([3, 17], [24, 1], [0, 1], [4, 4], 4, false),
        ([17, 3], [1, 20], [0, 1], [4, 4], 4, false),
        ([3, 16], [20, 1], [0, 1], [1, 4], 1, false),
    ] {
        let len = dims[0] * dims[1];
        let lhs = RawTensor::from_raw_parts(a.0.as_ptr().wrapping_add(origins[0]), Strided::new(dims, sa));
        let rhs = RawTensor::from_raw_parts(b.0.as_ptr().wrapping_add(origins[1]), Strided::new(dims, sb));
        for binary in [false, true] {
            let mut output = Aligned([-999.; 288]);
            let out = RawTensor::from_raw_parts_mut(output.0.as_mut_ptr().wrapping_add(prefix), Contiguous::new(len));
            let work = if binary {
                lhs.map2_work(&rhs, &out)
            } else {
                lhs.map_work(&out)
            }
            .unwrap();
            assert_eq!(work.packet_jobs() != 0, packets);
            let op = Observe::<false>(std::cell::Cell::new(0));
            unsafe {
                if binary {
                    lhs.map2_packets(&rhs, &out, &op);
                } else {
                    lhs.map_packets(&out, &op);
                }
            }
            for at in 0..len {
                let [row, column] = [at / dims[1], at % dims[1]];
                let x = a.0[origins[0] + row * sa[0] + column * sa[1]];
                let y = if binary {
                    b.0[origins[1] + row * sb[0] + column * sb[1]]
                } else {
                    0.
                };
                assert_eq!(output.0[prefix + at], x + y);
            }
            assert!(
                output.0[..prefix]
                    .iter()
                    .chain(&output.0[prefix + len..])
                    .all(|&v| v == -999.)
            );
            if packets {
                assert_eq!(op.0.get(), work.packet_jobs() as usize);
            }
        }
    }
    let lhs = RawTensor::from_raw_parts(a.0.as_ptr(), Strided::new([3, 16], [20, 1]));
    let mut narrow = [0xa5u8; 50];
    let out = RawTensor::from_raw_parts_mut(narrow.as_mut_ptr().wrapping_add(1), Contiguous::new(48));
    assert_eq!(lhs.map_work(&out).unwrap().packet_jobs(), 0);
    unsafe {
        lhs.map_packets(&out, &|x: f32| x as u8);
    }
    for at in 0..48 {
        assert_eq!(narrow[1 + at], a.0[at / 16 * 20 + at % 16] as u8);
    }
    assert_eq!((narrow[0], narrow[49]), (0xa5, 0xa5));
    // The shared flat schedule processes every complete packet, then handles
    // the remaining elements as scalars.
    for len in [0, 1, 4, 7, 8, 9, 15, 16, 19, 267] {
        let lhs = RawTensor::from_raw_parts(a.0.as_ptr(), Contiguous::new(len));
        let rhs = RawTensor::from_raw_parts(b.0.as_ptr(), Contiguous::new(len));
        for binary in [false, true] {
            let mut output = Aligned([-999.; 288]);
            let out = RawTensor::from_raw_parts_mut(output.0.as_mut_ptr().wrapping_add(4), Contiguous::new(len));
            let op = Observe::<false>(std::cell::Cell::new(0));
            unsafe {
                if binary {
                    lhs.map2_packets(&rhs, &out, &op);
                } else {
                    lhs.map_packets(&out, &op);
                }
            }
            for at in 0..len {
                assert_eq!(output.0[4 + at], a.0[at] + if binary { b.0[at] } else { 0. });
            }
            assert!(output.0[..4].iter().chain(&output.0[4 + len..]).all(|&v| v == -999.));
            assert_eq!(op.0.get(), len / 4);
        }
    }
}

#[test]
fn complex_operations_keep_packets_for_every_arity_and_layout() {
    #[repr(align(64))]
    struct Aligned([f32; 288]);
    let a = Aligned(core::array::from_fn(|i| i as f32 / 4.));
    let b = Aligned(core::array::from_fn(|i| i as f32 / 8.));
    for (dims, sa, sb, packets) in [
        ([1, 67], [0, 1], [0, 1], 16),
        ([3, 16], [20, 1], [0, 1], 12),
        ([3, 16], [1, 0], [0, 1], 12),
        ([3, 17], [24, 1], [0, 1], 12),
        ([17, 3], [1, 20], [0, 1], 12),
    ] {
        let len = dims[0] * dims[1];
        let lhs = RawTensor::from_raw_parts(a.0.as_ptr(), Strided::new(dims, sa));
        let rhs = RawTensor::from_raw_parts(b.0.as_ptr(), Strided::new(dims, sb));
        for arity in 1..=3 {
            for preselected in [false, true] {
                if arity == 3 && preselected {
                    continue;
                }
                let mut output = Aligned([-999.; 288]);
                let out = RawTensor::from_raw_parts_mut(output.0.as_mut_ptr().wrapping_add(4), Contiguous::new(len));
                let op = Observe::<true>(std::cell::Cell::new(0));
                unsafe {
                    match (arity, preselected) {
                        (1, false) => lhs.map(&out, &op),
                        (1, true) => lhs.map_packets(&out, &op),
                        (2, false) => lhs.map2(&rhs, &out, &op),
                        (2, true) => lhs.map2_packets(&rhs, &out, &op),
                        (3, false) => lhs.map3(&rhs, &lhs, &out, &op),
                        _ => unreachable!(),
                    }
                }
                for at in 0..len {
                    let [row, column] = [at / dims[1], at % dims[1]];
                    let x = a.0[row * sa[0] + column * sa[1]];
                    let y = b.0[row * sb[0] + column * sb[1]];
                    assert_eq!(
                        output.0[4 + at],
                        match arity {
                            1 => x,
                            2 => x + y,
                            _ => x + y + x,
                        }
                    );
                }
                assert!(output.0[..4].iter().chain(&output.0[4 + len..]).all(|&v| v == -999.));
                assert_eq!(op.0.get(), packets);
            }
        }
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Record(u32);
unsafe impl clumsy_compute::memory::MemoryValue for Record {}

#[test]
fn explicit_scalar_maps_support_non_simd_values_and_never_read_uninitialized_output() {
    let a = [Record(3); 19];
    let mut out = [core::mem::MaybeUninit::<Record>::uninit(); 19];
    let a = RawTensor::from_raw_parts(a.as_ptr(), Strided::new([1, 19], [usize::MAX, 1]));
    let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr().cast::<Record>(), Contiguous::new(19));
    for scalar in [false, true] {
        unsafe {
            if scalar {
                a.map_scalar(&output, |a| Record(a.0 + 1));
            } else {
                a.map(&output, &|a: Record| Record(a.0 + 1));
            }
        }
        assert_eq!(out.map(|v| unsafe { v.assume_init() }), [Record(4); 19]);
        unsafe {
            if scalar {
                a.map2_scalar(&a, &output, |a, b| Record(a.0 * b.0));
            } else {
                a.map2(&a, &output, &|a: Record, b: Record| Record(a.0 * b.0));
            }
        }
        assert_eq!(out.map(|v| unsafe { v.assume_init() }), [Record(9); 19]);
        unsafe {
            if scalar {
                a.map3_scalar(&a, &a, &output, |a, b, c| Record(a.0 + b.0 + c.0));
            } else {
                a.map3(&a, &a, &output, &|a: Record, b: Record, c: Record| {
                    Record(a.0 + b.0 + c.0)
                });
            }
        }
        assert_eq!(out.map(|v| unsafe { v.assume_init() }), [Record(9); 19]);
    }
}

#[test]
fn explicit_scalar_maps_scale_independent_strides_and_output_widths() {
    use clumsy_compute::work::LazyWork;
    let lhs = [1u32, 2, 3, 0, 0, 4, 5, 6];
    let rhs = [10u32, 20, 30];
    let lhs = RawTensor::from_raw_parts(lhs.as_ptr(), Strided::new([2, 3], [5, 1]));
    let rhs = RawTensor::from_raw_parts(rhs.as_ptr(), Strided::new([2, 3], [0, 1]));
    let mut wide = [u64::MAX; 8];
    let mut narrow = [u8::MAX; 8];
    let output = RawTensor::from_raw_parts_mut(wide.as_mut_ptr().wrapping_add(1), Contiguous::new(6));
    unsafe {
        lhs.map_scalar(&output, u64::from);
    }
    assert_eq!(wide, [u64::MAX, 1, 2, 3, 4, 5, 6, u64::MAX]);
    let output = RawTensor::from_raw_parts_mut(narrow.as_mut_ptr().wrapping_add(1), Contiguous::new(6));
    let dividers = [2, 3, 1, 1, 1, 1].map(clumsy_compute::element::prepare_divisor);
    let multipliers = dividers.map(|d| d.0);
    let shifts = dividers.map(|d| d.1);
    for mode in 0..3 {
        narrow.fill(u8::MAX);
        unsafe {
            match mode {
                0 => lhs.map2_scalar(&rhs, &output, |a, b| (a + b) as u8),
                1 => lhs.map2_strided(rhs, output, |a, b| (a + b) as u8).execute(),
                _ => lhs
                    .map2_inline_strided(
                        rhs,
                        output,
                        [&multipliers, &shifts],
                        clumsy_compute::raw_tensor::InlineSchedule::Tiles2,
                        |a, b| (a + b) as u8,
                    )
                    .execute(),
            }
        }
        assert_eq!(narrow, [u8::MAX, 11, 22, 33, 14, 25, 36, u8::MAX]);
    }
    let output = RawTensor::from_raw_parts_mut(wide.as_mut_ptr().wrapping_add(1), Contiguous::new(6));
    unsafe {
        lhs.map3_scalar(&rhs, &lhs, &output, |a, b, c| u64::from(a + b + c));
    }
    assert_eq!(wide, [u64::MAX, 12, 24, 36, 18, 30, 42, u64::MAX]);
}

// Synthetic device limits for host-side planning, not a promise about a GPU model.
fn planning_fixture() -> (clumsy_compute::launch::Gpu, clumsy_compute::launch::KernelResources) {
    (
        clumsy_compute::launch::Gpu {
            backend: clumsy_compute::launch::Backend::Cuda,
            compute_capability: (8, 9),
            compute_unit_count: 16,
            multiprocessor_count: 16,
            subgroup_size: 32,
            max_work_items_per_workgroup: 1024,
            max_workgroup_size: [1024, 1024, 64],
            max_grid_dim: [65535, 65535, 65535],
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
            static_shared_bytes: 1024,
            local_bytes: 0,
            max_dynamic_shared_bytes: 48128,
        },
    )
}

#[test]
fn inline_strided_preserves_broadcast_singletons_and_wide_output() {
    use clumsy_compute::work::LazyWork;
    let a: Vec<u32> = (1..=50).collect();
    let b: Vec<u32> = (0..7).map(|i| i * 2).collect();
    let dims = [2, 1, 2, 1, 2, 3];
    let lhs = RawTensor::from_raw_parts(a.as_ptr(), Strided::new(dims, [30, usize::MAX, 12, usize::MAX, 5, 1]));
    let rhs = RawTensor::from_raw_parts(b.as_ptr(), Strided::new(dims, [0, usize::MAX, 0, usize::MAX, 4, 1]));
    let mut values = [u64::MAX; 26];
    let output = RawTensor::from_raw_parts_mut(values.as_mut_ptr().wrapping_add(1), Contiguous::new(24));
    let dividers = dims.map(|d| clumsy_compute::element::prepare_divisor(d as u32));
    let multipliers = dividers.map(|d| d.0);
    let shifts = dividers.map(|d| d.1);
    let work = lhs.map2_inline_strided(
        rhs,
        output,
        [&multipliers, &shifts],
        clumsy_compute::raw_tensor::InlineSchedule::Tiles2,
        |a, b| u64::from(a + b),
    );
    let (gpu, function) = planning_fixture();
    let context = clumsy_compute::launch::LaunchContext {
        gpu: &gpu,
        function: &function,
    };
    assert!(matches!(
        work.launch_plan(&context).unwrap(),
        clumsy_compute::launch::LaunchDecision::Run(_)
    ));
    assert_eq!(values, [u64::MAX; 26]);
    unsafe {
        work.execute();
    }
    for at in 0..24 {
        let (row, plane, pair, column) = (at / 12, at / 6 % 2, at / 3 % 2, at % 3);
        assert_eq!(
            values[at + 1],
            u64::from(a[row * 30 + plane * 12 + pair * 5 + column] + b[pair * 4 + column])
        );
    }
    assert_eq!([values[0], values[25]], [u64::MAX; 2]);
}

#[test]
fn inline_schedules_cover_empty_work_and_partial_tiles_without_eager_execution() {
    use clumsy_compute::{
        launch::{
            LaunchContext,
            LaunchDecision,
        },
        raw_tensor::InlineSchedule,
        work::LazyWork,
    };
    use core::cell::Cell;
    for schedule in [
        InlineSchedule::Tiles2,
        InlineSchedule::GridStride1,
        InlineSchedule::GridStride2,
    ] {
        for n in [0usize, 1, 257, 1025] {
            let mut values = vec![u32::MAX; n + 2];
            let visits = vec![Cell::new(0u32); n];
            let output = RawTensor::from_raw_parts_mut(values.as_mut_ptr().wrapping_add(1), Contiguous::new(n));
            let mut multipliers = [0; 6];
            let mut shifts = [0; 6];
            (multipliers[0], shifts[0]) = clumsy_compute::element::prepare_divisor(n.max(1) as u32);
            let work = output.generate_inline_strided::<1, 1, usize>(
                Strided::new([n], [2]),
                |_| [2],
                [&multipliers, &shifts],
                schedule,
                |[offset]| {
                    visits[offset / 2].set(visits[offset / 2].get() + 1);
                    offset as u32
                },
            );
            let (gpu, function) = planning_fixture();
            let context = LaunchContext {
                gpu: &gpu,
                function: &function,
            };
            let decision = work.launch_plan(&context).unwrap();
            if n == 0 {
                assert_eq!(decision, LaunchDecision::Skip);
            } else {
                let LaunchDecision::Run(plan) = decision else {
                    panic!("nonempty work")
                };
                let per_work_item = if schedule == InlineSchedule::GridStride1 { 1 } else { 2 };
                let tile = u64::from(plan.config.workgroup_size[0]) * per_work_item;
                assert!(plan.config.workgroup_size[0] > 0 && plan.config.workgroup_count[0] > 0);
                assert!(u64::from(plan.config.workgroup_count[0]) <= (n as u64).div_ceil(tile));
                assert_eq!(plan.work_items, n as u64);
            }
            assert!(visits.iter().all(|n| n.get() == 0));
            assert!(values.iter().all(|&v| v == u32::MAX));
            unsafe {
                work.execute();
            }
            assert!(visits.iter().all(|n| n.get() == 1));
            for at in 0..n {
                assert_eq!(values[at + 1], (2 * at) as u32);
            }
            assert_eq!([values[0], values[n + 1]], [u32::MAX; 2]);
        }
    }
}

#[test]
fn inline_plans_bound_the_final_u32_counter_advance() {
    use clumsy_compute::{
        launch::{
            LaunchContext,
            LaunchDecision,
        },
        raw_tensor::{
            InlineSchedule,
            plan_inline_strided,
        },
    };
    let n = i32::MAX as u64;
    // The fixed tiles of Tiles2 need one block per tile, so the device must admit
    // a grid as wide as CUDA's real X limit rather than the fixture's 65535.
    let (mut gpu, function) = planning_fixture();
    gpu.max_grid_dim[0] = i32::MAX as u32;
    let context = LaunchContext {
        gpu: &gpu,
        function: &function,
    };
    for (schedule, per_work_item) in [
        (InlineSchedule::GridStride1, 1u64),
        (InlineSchedule::GridStride2, 2),
        (InlineSchedule::Tiles2, 2),
    ] {
        let LaunchDecision::Run(plan) = plan_inline_strided(n, schedule, 4, &context).unwrap() else {
            panic!("nonempty work")
        };
        let tile = u64::from(plan.config.workgroup_size[0]) * per_work_item;
        let step = u64::from(plan.config.workgroup_count[0]) * tile;
        assert!(plan.config.workgroup_count[0] > 0);
        assert_eq!(plan.work_items, n);
        assert!(n - 1 + step <= u64::from(u32::MAX));
    }
}

#[test]
fn empty_and_rank_zero_domains_preserve_noop_and_scalar_semantics() {
    use clumsy_compute::work::LazyWork;
    let empty = RawTensor::from_raw_parts(core::ptr::null::<u32>(), Strided::new([3, 0], [0, 1]));
    let output = RawTensor::from_raw_parts_mut(core::ptr::null_mut::<u32>(), Contiguous::new(0));
    unsafe {
        empty.map2(&empty, &output, &Add);
        empty.copy_to(&output);
        output.fill(7);
    }
    unsafe {
        empty
            .map2_strided(empty, output, |_, _| panic!("empty wide map invoked"))
            .execute();
        let work = empty.map2_inline_strided(
            empty,
            output,
            [&[0; 6]; 2],
            clumsy_compute::raw_tensor::InlineSchedule::Tiles2,
            |_, _| panic!("empty inline map invoked"),
        );
        let (gpu, function) = planning_fixture();
        let context = clumsy_compute::launch::LaunchContext {
            gpu: &gpu,
            function: &function,
        };
        assert_eq!(
            work.launch_plan(&context),
            Ok(clumsy_compute::launch::LaunchDecision::Skip)
        );
        work.execute();
    }
    let one = 6u32;
    let mut out = 0u32;
    let a = RawTensor::from_raw_parts(&one, Strided::new([], []));
    let output = RawTensor::from_raw_parts_mut(&mut out, Contiguous::new(1));
    unsafe {
        a.map2_strided(a, output, |a, b| a + b).execute();
    }
    assert_eq!(out, 12);
    unsafe {
        a.copy_to(&output);
    }
    assert_eq!(out, 6);
    unsafe {
        a.map2_inline_strided(
            a,
            output,
            [&[0; 6]; 2],
            clumsy_compute::raw_tensor::InlineSchedule::Tiles2,
            |a, b| a + b,
        )
        .execute();
    }
    assert_eq!(out, 12);
}

#[cfg(feature = "alloc")]
#[test]
fn generic_memory_uses_caller_owned_stack_storage() {
    use clumsy_compute::memory::Memory;
    let mut input_storage = Buffer::<u32, 67>::new();
    let input = input_storage.memory();
    let mut output_storage = Buffer::<u32, 67>::new();
    let output = output_storage.memory();
    let a = RawTensor::new(input, Contiguous::new(67));
    let out = RawTensor::new(output, Contiguous::new(67));
    unsafe {
        a.generate(|i| i as u32);
        a.map2(&a, &out, &Add);
    }
    for i in 0..67 {
        assert_eq!(unsafe { out.memory().get(i) }, 2 * i as u32);
    }
}

#[test]
fn stored_narrow_values_and_packed_lanes_are_not_reinterpreted_by_maps() {
    use clumsy_compute::{
        BF16,
        F16,
    };
    let a = [F16::from_f32(2.); 19];
    let mut out = [0f32; 19];
    let a = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(19));
    let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(19));
    unsafe {
        a.map(&output, &|x: F16| x.to_f32());
    }
    assert_eq!(out, [2.; 19]);
    let a = [BF16::from_bits(0x7fc1); 19];
    let mut out = [BF16::from_bits(0); 19];
    let a = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(19));
    let output = RawTensor::from_raw_parts_mut(out.as_mut_ptr(), Contiguous::new(19));
    unsafe {
        a.copy_to(&output);
    }
    assert!(out.iter().all(|v| v.to_bits() == 0x7fc1));
}

#[cfg(feature = "alloc")]
#[test]
fn selection_preserves_values_with_independent_origins_and_widths() {
    for step in [1, 2] {
        let len = 67;
        let span = step * len + 4;
        let mask: Vec<u8> = (0..span).map(|i| u8::from(i % 3 != 0)).collect();
        let mut a_storage = Buffer::<f32, 138>::new();
        let a = a_storage.memory();
        let mut b_storage = Buffer::<f32, 138>::new();
        let b = b_storage.memory();
        for i in 0..span {
            unsafe {
                a.set(i, f32::NAN);
                b.set(i, f32::NAN);
            }
        }
        let mut output = vec![-999f32; len + 8];
        unsafe {
            for i in 0..len {
                if mask[2 + i * step] != 0 {
                    a.set(1 + i * step, i as f32);
                } else {
                    b.set(3 + i * step, -(i as f32));
                }
            }
            let condition = RawTensor::from_raw_parts(mask.as_ptr().add(2), Strided::new([len], [step]));
            let on_true = RawTensor::new(a.offset_elements(1), Strided::new([len], [step]));
            let on_false = RawTensor::new(b.offset_elements(3), Strided::new([len], [step]));
            let out = RawTensor::from_raw_parts_mut(output.as_mut_ptr().add(4), Contiguous::new(len));
            condition.select(&on_true, &on_false, &out, |v| v != 0);
        }
        for i in 0..len {
            assert_eq!(
                output[4 + i],
                if mask[2 + i * step] != 0 { i as f32 } else { -(i as f32) }
            );
        }
        assert!(output[..4].iter().chain(&output[4 + len..]).all(|&v| v == -999.));
    }
}

#[test]
fn gpu_work_uses_effective_addresses_shapes_and_broadcast_roles_without_reading_them() {
    // Numeric addresses are deliberately not dereferenced; metadata stays on host.
    let at = |address| core::ptr::without_provenance::<f32>(address);
    let output = RawTensor::from_raw_parts_mut(at(0x3000).cast_mut(), Contiguous::new(259));
    let lhs = RawTensor::from_raw_parts(at(0x1000), Contiguous::new(259));
    let rhs = RawTensor::from_raw_parts(at(0x2000), Contiguous::new(259));
    let work = lhs.map2_work(&rhs, &output).unwrap();
    assert_eq!((work.packet_jobs(), work.tail_jobs()), (64, 3));
    let unaligned = RawTensor::from_raw_parts(at(0x1004), Contiguous::new(259));
    assert_eq!(
        (
            unaligned.map2_work(&rhs, &output).unwrap().packet_jobs(),
            unaligned.map2_work(&rhs, &output).unwrap().jobs()
        ),
        (0, 259)
    );
    let scalar = RawTensor::from_raw_parts(at(0x2004), Strided::new([259], [0]));
    assert_eq!(
        lhs.map2_work(&scalar, &output).unwrap().packet_jobs(),
        64,
        "a splatted scalar needs only scalar alignment"
    );
    assert_eq!(lhs.map3_work(&rhs, &scalar, &output).unwrap().packet_jobs(), 64);
    let bad_shape = RawTensor::from_raw_parts(at(0x2000), Strided::new([7, 37], [37, 1]));
    assert!(lhs.map2_work(&bad_shape, &output).is_err());
    assert!(bad_shape.map2_work(&lhs, &output).is_err());
    assert!(bad_shape.map3_work(&lhs, &bad_shape, &output).is_err());
    assert!(bad_shape.map3_work(&bad_shape, &lhs, &output).is_err());
    let bad_metadata = RawTensor::from_raw_parts(at(0x2000), (259usize, (2, &[7usize]), (2, &[37usize])));
    assert!(bad_metadata.map2_work(&bad_shape, &output).is_err());
    assert!(bad_shape.map2_work(&bad_metadata, &output).is_err());
    let bad_count = RawTensor::from_raw_parts(at(0x2000), (1usize, [259usize], [1usize]));
    assert!(lhs.map2_work(&bad_count, &output).is_err());
    let pitched = RawTensor::from_raw_parts(at(0x1000), Strided::new([3, 17], [24, 1]));
    let out = RawTensor::from_raw_parts_mut(at(0x3000).cast_mut(), Contiguous::new(51));
    assert_eq!(
        pitched.map2_work(&pitched, &out).unwrap().jobs(),
        51,
        "row output alignment rotates"
    );
    let mixed = RawTensor::from_raw_parts(at(0x1000), Strided::new([3, 16], [17, 1]));
    let out = RawTensor::from_raw_parts_mut(at(0x3000).cast_mut(), Contiguous::new(48));
    assert_eq!(
        mixed.map2_work(&mixed, &out).unwrap().jobs(),
        48,
        "input pitch rotates alignment"
    );
    let narrow = RawTensor::from_raw_parts_mut(core::ptr::without_provenance_mut::<u8>(0x4000), Contiguous::new(259));
    assert_eq!(
        lhs.map_work(&narrow).unwrap().jobs(),
        259,
        "width changes retain scalar GPU stores"
    );
}

#[test]
fn general_maps_default_to_scalar_for_wide_and_non_packet_outputs() {
    use clumsy_compute::{
        BigInteger,
        FloatExpansion32,
    };
    let values = [BigInteger::<5>::from(7i32); 19];
    let mut result = [BigInteger::<5>::ZERO; 19];
    let input = RawTensor::from_raw_parts(values.as_ptr(), Strided::new([19], [0]));
    let output = RawTensor::from_raw_parts_mut(result.as_mut_ptr(), Contiguous::new(19));
    assert_eq!(input.map_work(&output).unwrap().packet_jobs(), 0);
    unsafe {
        input.map(&output, &|x: BigInteger<5>| -x);
        assert_eq!(result, [BigInteger::from(-7i32); 19]);
        input.map2(&input, &output, &Add);
        assert_eq!(result, [BigInteger::from(14i32); 19]);
        input.map3(&input, &input, &output, &|x: BigInteger<5>, y, z| x + y + z);
        assert_eq!(result, [BigInteger::from(21i32); 19]);
    }
    let narrow = [4u32; 19];
    let mut records = [Record(0); 19];
    let input = RawTensor::from_raw_parts(narrow.as_ptr(), Contiguous::new(19));
    let output = RawTensor::from_raw_parts_mut(records.as_mut_ptr(), Contiguous::new(19));
    assert_eq!(input.map_work(&output).unwrap().packet_jobs(), 0);
    unsafe {
        input.map(&output, &|x: u32| Record(x));
    }
    assert_eq!(records, [Record(4); 19]);
    {
        use clumsy_compute::BigDecimal;
        let values = [BigDecimal::<16>::ONE; 19];
        let mut result = [BigDecimal::<16>::ZERO; 19];
        let input = RawTensor::from_raw_parts(values.as_ptr(), Contiguous::new(19));
        let output = RawTensor::from_raw_parts_mut(result.as_mut_ptr(), Contiguous::new(19));
        unsafe {
            input.map2(&input, &output, &Add);
        }
        assert_eq!(result, [BigDecimal::TWO; 19]);
        assert_eq!(input.map2_work(&input, &output).unwrap().packet_jobs(), 0);
        let invalid = RawTensor::from_raw_parts(values.as_ptr(), (19, [3usize], [1usize]));
        assert!(invalid.map_work(&output).is_err());
    }
    let values = [FloatExpansion32::<8> { limbs: [0.0; 8] }; 19];
    let mut result = values;
    let input = RawTensor::from_raw_parts(values.as_ptr(), Contiguous::new(19));
    let output = RawTensor::from_raw_parts_mut(result.as_mut_ptr(), Contiguous::new(19));
    assert_eq!(input.map_work(&output).unwrap().packet_jobs(), 0);
    unsafe {
        input.map(&output, &clumsy_compute::ops::Identity);
    }
    assert_eq!(result, values);
}
