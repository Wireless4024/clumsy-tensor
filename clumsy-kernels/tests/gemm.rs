#![cfg(any(feature = "cuda", feature = "hip"))]
//! The dense product on the production CUDA/HIP module owners, over the same
//! cases and exact comparison as the CPU entry.
//! Set `CLUMSY_TEST_KERNEL_IMAGES` to exercise a specific NN image instead
//! of the built-in one, e.g. a wave64 build on a wave32-default device.
use clumsy_compute::{
    BF16,
    F8E4M3FN,
    F8E5M2,
    F16,
    TypedKernel,
    memory::MemoryValue,
};
use clumsy_gpu_driver::{
    Device,
    Stream,
};
use clumsy_kernels::{
    Image,
    Modules,
    NN,
    NativeLoader,
    launch::{
        Backend,
        LaunchDecision,
    },
    nn::gemm::{
        F32Image,
        Fp8Image,
        GemmArgs,
        HalfImage,
        select_bf16,
        select_bf16_f32,
        select_f8e4m3fn,
        select_f8e5m2,
        select_f16,
        select_f16_f32,
        select_f32,
        select_f64,
        tiles_f8e4m3fn,
        tiles_f8e5m2,
    },
};
use std::rc::Rc;

#[path = "../nn/tests/support/epilogue.rs"]
mod epilogue;
#[path = "../nn/tests/support/gemm.rs"]
mod fixture;
#[path = "../nn/tests/support/scaled.rs"]
mod scaled;
#[path = "../nn/tests/support/weight.rs"]
mod weight;

fn native<B: NativeLoader>() -> (Modules<B>, Rc<Stream<B>>) {
    let context = Device::<B>::new(0).unwrap();
    let stream = context.new_stream().unwrap();
    let images = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
        .map(|path| Image::from_directory(std::path::Path::new(&path)).unwrap())
        .unwrap_or_default();
    (Modules::with_images(context, images).unwrap(), stream)
}

fn every_layout<B: NativeLoader, T: MemoryValue>(
    modules: &mut Modules<B>,
    stream: Rc<Stream<B>>,
    select: impl Fn(&GemmArgs<T, T, f32>) -> TypedKernel<GemmArgs<T, T, f32>>,
    tiles: usize,
    encode: impl Fn(f32) -> T,
    dense: Option<[usize; 3]>,
) {
    let mut launches = std::collections::BTreeMap::new();
    fixture::every_layout(encode, dense, |case| {
        let lhs = stream.clone_htod(&case.lhs).unwrap();
        let rhs = stream.clone_htod(&case.rhs).unwrap();
        let axes = stream.clone_htod(&case.axes).unwrap();
        let mut output = case.output();
        let mut device = stream.clone_htod(&output).unwrap();
        {
            let (lhs, _lhs) = lhs.device_ptr(&stream).unwrap();
            let (rhs, _rhs) = rhs.device_ptr(&stream).unwrap();
            let (axes, _axes) = axes.device_ptr(&stream).unwrap();
            let (pointer, _output) = device.device_ptr_mut(&stream).unwrap();
            let args = case.args(
                lhs as *const _,
                rhs as *const _,
                pointer as *mut f32,
                axes as *const u64,
            );
            let entry = select(&args);
            // SAFETY: the uploads cover every offset the case addresses; the
            // guards last through enqueue and the buffers through readback.
            let decision = unsafe { modules.launch(&NN, &stream, &entry, &args, &()) }.unwrap();
            assert_eq!(matches!(decision, LaunchDecision::Skip), args.len == 0);
            if args.len != 0 {
                *launches.entry(entry.name()).or_insert(0) += 1;
            }
        }
        stream.memcpy_dtoh(&device, &mut output).unwrap();
        stream.context().check_err().unwrap();
        output
    });
    let gpu = modules.module_gpu(&NN).unwrap();
    eprintln!(
        "{:?} {} lanes: {launches:?} native launches matched",
        gpu.backend, gpu.subgroup_size
    );
    use clumsy_compute::ops::NumericalPolicy;
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    assert_eq!(launches.keys().any(|name| name.starts_with("clumsy_gemv_")), fast);
    assert_eq!(launches.len(), tiles + usize::from(fast));
}

fn f32_layouts<B: NativeLoader>() {
    let (mut modules, stream) = native::<B>();
    let image = *modules.image_fact::<F32Image>(&NN).unwrap();
    every_layout(
        &mut modules,
        stream,
        |args| select_f32(args, Default::default(), Some(&image)),
        2,
        core::convert::identity,
        None,
    );
}

fn same_format<B: NativeLoader, T: MemoryValue, P>(
    modules: &mut Modules<B>,
    stream: &Rc<Stream<B>>,
    case: &epilogue::Case<T>,
    output: &mut [T],
    select: impl FnOnce(GemmArgs<T>, *const BF16) -> (TypedKernel<P>, P),
) -> Option<&'static str> {
    let lhs = stream.clone_htod(&case.lhs).unwrap();
    let rhs = stream.clone_htod(&case.rhs).unwrap();
    let axes = stream.clone_htod(&case.axes).unwrap();
    let bias = stream.clone_htod(&case.bias).unwrap();
    let mut device = stream.clone_htod(output).unwrap();
    let name = {
        let (lhs, _lhs) = lhs.device_ptr(stream).unwrap();
        let (rhs, _rhs) = rhs.device_ptr(stream).unwrap();
        let (axes, _axes) = axes.device_ptr(stream).unwrap();
        let (bias, _bias) = bias.device_ptr(stream).unwrap();
        let (pointer, _output) = device.device_ptr_mut(stream).unwrap();
        let args = case.args(lhs as *const _, rhs as *const _, axes as *const _, pointer as *mut _);
        let (entry, packet) = select(args, bias as *const _);
        // SAFETY: all views cover the fixture's logical elements and all
        // guards and allocations survive enqueue and readback respectively.
        let decision = unsafe { modules.launch(&NN, stream, &entry, &packet, &()) }.unwrap();
        assert_eq!(matches!(decision, LaunchDecision::Skip), args.len == 0);
        (args.len != 0).then_some(entry.name())
    };
    stream.memcpy_dtoh(&device, output).unwrap();
    stream.context().check_err().unwrap();
    name
}

fn dense_precision<B: NativeLoader>() {
    let (mut modules, stream) = native::<B>();
    let single = *modules.image_fact::<F32Image>(&NN).unwrap();
    let half = *modules.image_fact::<HalfImage>(&NN).unwrap();
    let mut launches = std::collections::BTreeSet::new();
    epilogue::check_f64(|case, out| {
        launches.extend(same_format(&mut modules, &stream, case, out, |args, _| {
            (select_f64(&args, Some(&single.gpu)), args)
        }));
    });
    epilogue::check_acc16(|op, case, out| {
        launches.extend(same_format(&mut modules, &stream, case, out, |args, _| {
            (select_f16(&args, op, Some(&half)), args)
        }));
    });
    epilogue::check_tf32(single.tf32, |op, case, out| {
        launches.extend(same_format(&mut modules, &stream, case, out, |args, _| {
            (select_f32(&args, op, Some(&single)), args)
        }));
    });
    eprintln!("{:?} dense precision matched: {launches:?}", single.gpu.backend);
    assert!(launches.contains("clumsy_gemm_f16_acc16_32x32"));
    assert!(launches.contains("clumsy_gemm_f64_16x16"));
    assert!(launches.contains("clumsy_gemm_f64_32x32"));
    assert_eq!(
        launches.contains("clumsy_gemv_f64"),
        matches!(
            clumsy_compute::ops::NumericalPolicy::default(),
            clumsy_compute::ops::NumericalPolicy::Fast
        )
    );
    for (name, packed) in [("f16_acc16", half.packed_acc16), ("tf32", single.packed_tf32)] {
        for tile in ["32x16", "packed_32x32"] {
            assert_eq!(launches.contains(format!("clumsy_gemm_{name}_{tile}").as_str()), packed);
        }
    }
    assert_eq!(launches.contains("clumsy_gemm_tf32_16x16"), single.packed_tf32);
    assert_eq!(launches.contains("clumsy_gemm_tf32_32x32"), single.tf32);
}

fn half_layouts<B: NativeLoader>() {
    let (mut modules, stream) = native::<B>();
    let image = *modules.image_fact::<HalfImage>(&NN).unwrap();
    let units = image.gpu.compute_unit_count as usize;
    let fast = matches!(
        clumsy_compute::ops::NumericalPolicy::default(),
        clumsy_compute::ops::NumericalPolicy::Fast
    );
    // The same complete grid must use 128×64 when 128×256 is absent.
    let dense = match image.gpu.backend {
        Backend::Cuda => [128 * 64usize.next_multiple_of(units), 256, 768],
        Backend::Hip => [128 * units.max(64).div_ceil(4), 1024, 96],
    };
    every_layout(
        &mut modules,
        stream.clone(),
        |args| select_bf16_f32(args, Some(&image)).direct,
        // The layout fixture includes tight BT at K16 and K48, but no
        // complete 128² BT grid with K32 panels.
        3 + usize::from(image.wide_bf16_f32) + 2 * usize::from(fast && image.packed_bf16_f32),
        BF16::from_f32,
        Some(dense),
    );
    every_layout(
        &mut modules,
        stream.clone(),
        |args| select_f16_f32(args, Some(&image)),
        3 + usize::from(image.wide_f16_f32),
        F16::from_f32,
        Some(dense),
    );
    let mut launches = std::collections::BTreeSet::new();
    epilogue::check(dense, false, F16::from_f32, F16::to_bits, |case, output| {
        launches.extend(same_format(&mut modules, &stream, case, output, |args, _| {
            (select_f16(&args, Default::default(), Some(&image)), args)
        }));
    });
    epilogue::check(dense, true, BF16::from_f32, BF16::to_bits, |case, output| {
        launches.extend(same_format(&mut modules, &stream, case, output, |args, bias| {
            let packet = case.packet(args, bias);
            (select_bf16(&packet, Some(&image)).direct, packet)
        }));
    });
    eprintln!("Half-output entries matched: {launches:?}");
    for (name, packed) in [("bf16", image.packed_bf16), ("f16", image.packed_f16)] {
        for tile in ["packed_32x32", "packed_64x64", "bt_128x128"] {
            assert_eq!(launches.remove(format!("clumsy_gemm_{name}_{tile}").as_str()), packed);
        }
    }
    assert_eq!(
        launches.len(),
        6 + usize::from(image.wide_bf16) + usize::from(image.wide_f16) + 2 * usize::from(fast)
    );
}

fn scaled_fp8<B: NativeLoader>() {
    use clumsy_kernels::nn::gemm::{
        ScaledFp8,
        ScaledFp8Args,
        ScaledFp8Image,
    };

    struct Native<B: NativeLoader>(Modules<B>, Rc<Stream<B>>);
    impl<B: NativeLoader> scaled::Runner for Native<B> {
        const LARGE_SIDE: usize = 1024;

        fn run<T: MemoryValue, D: MemoryValue>(&mut self, case: &scaled::Case<T>, out: &mut [D])
        where
            ScaledFp8Args<T, D>: ScaledFp8,
        {
            let Self(modules, stream) = self;
            let a = stream.clone_htod(&case.a).unwrap();
            let b = stream.clone_htod(&case.b).unwrap();
            let scales = stream.clone_htod(&case.scales).unwrap();
            let axes = stream.clone_htod(&case.axes).unwrap();
            let mut output = stream.clone_htod(out).unwrap();
            {
                let (a, _a) = a.device_ptr(stream).unwrap();
                let (b, _b) = b.device_ptr(stream).unwrap();
                let (s, _s) = scales.device_ptr(stream).unwrap();
                let (x, _x) = axes.device_ptr(stream).unwrap();
                let (o, _o) = output.device_ptr_mut(stream).unwrap();
                let args = case.bind(
                    a as *const T,
                    b as *const T,
                    s as *const f32,
                    x as *const u64,
                    o as *mut D,
                );
                let image = modules.image_fact::<ScaledFp8Image<ScaledFp8Args<T, D>>>(&NN).unwrap();
                let entry = args.select(Some(image)).unwrap();
                eprintln!("{}: {}x{}x{}", entry.name(), args.gemm.m, args.gemm.n, args.gemm.k);
                // SAFETY: the fixture's codes, scales, axes and guarded output
                // are disjoint and live on this stream through readback.
                let decision = unsafe { modules.launch(&NN, stream, &entry, &args, &()) }.unwrap();
                assert_eq!(matches!(decision, LaunchDecision::Skip), args.gemm.len == 0);
            }
            stream.memcpy_dtoh(&output, out).unwrap();
            stream.context().check_err().unwrap();
        }
    }
    let (modules, stream) = native::<B>();
    scaled::check(&mut Native(modules, stream));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and matching NN image"]
fn cuda_scaled_fp8() {
    scaled_fp8::<clumsy_gpu_driver::Cuda>();
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and matching NN image"]
fn hip_scaled_fp8() {
    scaled_fp8::<clumsy_gpu_driver::Hip>();
}

fn weight_only_fp8<B: NativeLoader>() {
    use clumsy_kernels::nn::gemm::{
        Fp8WeightArgs,
        Fp8WeightProduct,
    };

    struct Native<B: NativeLoader>(Modules<B>, Rc<Stream<B>>);
    impl<B: NativeLoader> weight::Runner for Native<B> {
        fn run<T: MemoryValue>(&mut self, case: &weight::Case<'_, T>, out: &mut [T])
        where
            Fp8WeightArgs<T>: Fp8WeightProduct,
        {
            let Self(modules, stream) = self;
            let a = stream.clone_htod(case.lhs).unwrap();
            let b = stream.clone_htod(case.rhs).unwrap();
            let axes = stream.clone_htod(&case.axes).unwrap();
            let mut output = stream.clone_htod(out).unwrap();
            {
                let (a, _a) = a.device_ptr(stream).unwrap();
                let (b, _b) = b.device_ptr(stream).unwrap();
                let (x, _x) = axes.device_ptr(stream).unwrap();
                let (o, _o) = output.device_ptr_mut(stream).unwrap();
                let args = case.bind(a as *const T, b as *const u8, x as *const u64, o as *mut T);
                let entry = args.select().unwrap();
                eprintln!("{}: {}x{}x{}", entry.name(), args.gemm.m, args.gemm.n, args.gemm.k);
                // SAFETY: these allocations own the entire encoded weight,
                // both broadcast axes and disjoint guarded output through readback.
                let decision = unsafe { modules.launch(&NN, stream, &entry, &args, &()) }.unwrap();
                assert!(matches!(decision, LaunchDecision::Run(_)));
            }
            stream.memcpy_dtoh(&output, out).unwrap();
            stream.context().check_err().unwrap();
        }
    }
    let (modules, stream) = native::<B>();
    weight::check(&mut Native(modules, stream));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and matching NN image"]
fn cuda_weight_only_fp8() {
    weight_only_fp8::<clumsy_gpu_driver::Cuda>();
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and matching NN image"]
fn hip_weight_only_fp8() {
    weight_only_fp8::<clumsy_gpu_driver::Hip>();
}

fn raw_fp8<B: NativeLoader>() {
    let (mut modules, stream) = native::<B>();
    let image = *modules.image_fact::<Fp8Image>(&NN).unwrap();
    let mut launches = std::collections::BTreeSet::new();
    // Fill a whole number of SM passes on CUDA. Compact images need no
    // large case. Select after binding the actual guarded device addresses.
    let largest = |present: bool| {
        present.then(|| match image.gpu.backend {
            Backend::Cuda => [
                256,
                128 * 64_usize.next_multiple_of(image.gpu.compute_unit_count as usize),
                768,
            ],
            Backend::Hip => [2048, 1024, 96],
        })
    };
    macro_rules! check {
        ($ty:ty, $select:ident, $tiles:ident, $full:ident, $half:ident) => {
            epilogue::check_fp8(
                8,
                largest(image.$full.largest || image.$half.largest),
                <$ty>::from_f32_saturating,
                <$ty>::to_bits,
                |op, case, output| {
                    let mut alternatives = Vec::new();
                    let selected = same_format(&mut modules, &stream, case, output, |args, _| {
                        let entry = $select(&args, op, Some(&image)).unwrap();
                        // A legal tuning choice need not win the default ranking. Exercise
                        // each such export once, on the first compatible nonempty fixture.
                        if args.len != 0 {
                            alternatives.extend(
                                $tiles(&args, op, &image)
                                    .filter(|other| other.name() != entry.name() && !launches.contains(other.name())),
                            );
                        }
                        (entry, args)
                    });
                    launches.extend(selected);
                    for entry in alternatives {
                        let mut actual = vec![output[0]; output.len()];
                        launches.extend(same_format(
                            &mut modules,
                            &stream,
                            case,
                            &mut actual,
                            |args, _| (entry, args),
                        ));
                        assert!(
                            actual
                                .iter()
                                .zip(&*output)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{}",
                            entry.name()
                        );
                    }
                },
            );
        };
    }
    check!(F8E4M3FN, select_f8e4m3fn, tiles_f8e4m3fn, e4m3fn_acc32, e4m3fn_acc16);
    check!(F8E5M2, select_f8e5m2, tiles_f8e5m2, e5m2_acc32, e5m2_acc16);
    eprintln!("Raw FP8 entries matched: {launches:?}");
    use clumsy_compute::ops::NumericalPolicy;
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let expected = [
        image.e4m3fn_acc32,
        image.e4m3fn_acc16,
        image.e5m2_acc32,
        image.e5m2_acc16,
    ]
    .into_iter()
    .flat_map(|t| {
        [
            fast && t.vector,
            t.masked,
            t.nn_short,
            t.bt_direct,
            t.bt_short,
            t.bt_square,
            t.bt_tall,
            t.square,
            t.tall,
            t.bt,
            t.largest,
        ]
    })
    .filter(|&present| present)
    .count();
    assert_eq!(launches.len(), expected);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA, a matching NN image and no persistent tuning cache"]
fn cuda_split_k() {
    split_k::<clumsy_gpu_driver::Cuda>();
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP, a matching NN image and no persistent tuning cache"]
fn hip_split_k() {
    split_k::<clumsy_gpu_driver::Hip>();
}

fn split_k<B: NativeLoader>() {
    use clumsy_compute::{
        memory::Global,
        ops::NumericalPolicy,
    };
    use clumsy_gpu_driver::{
        Buffer,
        CaptureFrame,
    };
    use clumsy_kernels::{
        TuningLevel,
        TuningPolicy,
        gemm::{
            DenseGemm,
            Product,
        },
        nn::gemm::split::{
            BT_PARTS,
            ODD_BT,
        },
    };

    let (mut modules, stream) = native::<B>();
    let mut gemm = DenseGemm::new(stream.clone());
    let image = *modules.image_fact::<HalfImage>(&NN).unwrap();
    let fast = matches!(NumericalPolicy::default(), NumericalPolicy::Fast);
    let units = image.gpu.compute_unit_count;
    // Keep the small transposed cases above HIP's streaming GEMV range
    // so they still exercise partition tails and cancellation.
    let bt_rows = 17.max(16 * units as usize / 35 + 1);
    // Exercise paired HIP tiles in both B orders, including word copies.
    // Reuse its allocation for smaller views, capture and a direct launch.
    for (m, n, k, bt_padding) in [
        (512usize, 48usize, 2048usize, None),
        (512, 48, 2048, Some(0)),
        (512, 48, 2048, Some(2)),
        // 24 tiles keep four planes within three rounds even on 32 SMs.
        (384, 48, 5120, Some(0)),
        // Exactly 24 KiB of halves per physical unit, reused by the smaller views below.
        (32 * units.max(1) as usize, 96, 2048, None),
        (1535, 48, 2048, None),
        (1535, 42, 2048, None),
        (1535, 43, 2048, Some(0)),
        (1535, 43, 2048, Some(2)),
        (1535, 43, 2080, Some(0)),
        (bt_rows, 35, 2176, Some(0)),
        (17, 48, 2176, None),
        (17, 42, 2176, None),
        (bt_rows, 35, 2089, Some(1)),
        (bt_rows, 35, 2089, Some(0)),
        (17, 35, 2089, None),
        (17, 35, 2049, None),
        (17, 35, 127, Some(0)),
        (719, 497, 933, Some(1)),
        (128 * units.max(1) as usize, 128, 96, Some(0)),
    ] {
        // Pad both orders for the edge worker. Keep K=2049 tightly packed
        // so graph replay also covers the general, unaligned gather.
        let edge = matches!(k, 933 | 2089);
        let (pitch, nn_pitch) = if edge {
            (k.next_multiple_of(8), n.next_multiple_of(2))
        } else {
            (k, n)
        };
        let mut a = vec![BF16::from_f32(f32::NAN); m * pitch];
        for (i, row) in a.chunks_exact_mut(pitch).enumerate() {
            row[..k].fill(BF16::from_f32(if i % 2 == 0 { 1.0 } else { -1.0 }));
        }
        let [bk, bn] = bt_padding.map_or([nn_pitch, 1], |pad| [1, k + pad]);
        let mut b = vec![BF16::from_f32(1.0); (k - 1) * bk + (n - 1) * bn + 1];
        // Column zero loses the final unit only when split. In column one,
        // the large terms cancel within the first half, but not within a
        // quarter. This distinguishes actual four-plane execution from two.
        let mut probe = |col, cancel, residual| {
            for i in 0..k {
                let x = if i == 0 {
                    -33554432.0
                } else if i == cancel {
                    33554432.0
                } else {
                    f32::from(i == residual)
                };
                b[i * bk + col * bn] = BF16::from_f32(x);
            }
        };
        probe(0, k - 32, k - 1);
        if k.is_multiple_of(128) {
            probe(1, k / 4, k / 4 + 32);
        }
        let mut a = stream.clone_htod(&a).unwrap();
        let b = stream.clone_htod(&b).unwrap();
        let mut out = vec![f32::NAN; m * n + 2];
        let mut c = stream.clone_htod(&out).unwrap();
        let mut submit = |gemm: &mut DenseGemm<B>, c: &mut Buffer<B, f32>, policy| {
            let (lhs, _lhs) = a.device_ptr(&stream).unwrap();
            let (rhs, _rhs) = b.device_ptr(&stream).unwrap();
            let (output, _output) = c.device_ptr_mut(&stream).unwrap();
            let args = GemmArgs {
                lhs: Global::new(lhs as *const BF16),
                rhs: Global::new(rhs as *const BF16),
                output: Global::new_mut((output as *mut f32).wrapping_add(1)),
                axes: Global::new(core::ptr::null()),
                len: (m * n) as u64,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                batch_rank: 0,
                lhs_strides: [pitch as u32, 1],
                rhs_strides: [bk as u32, bn as u32],
            };
            let plan = select_bf16_f32(&args, Some(&image));
            if matches!(k, 933 | 96) && units != 0 {
                let expected = if k == 96 {
                    "clumsy_gemm_bf16_f32_bt_128x128"
                } else {
                    "clumsy_gemm_bf16_f32_packed_64x64"
                };
                assert_eq!(plan.direct.name() == expected, fast && image.packed_bf16_f32);
            }
            let split = plan.split;
            if bt_padding == Some(2)
                && let Some(s) = split
            {
                // A two-element pad forces word copies. A busy grid can
                // favor the masked worker even with whole K panels.
                let words =
                    s.partial.name() == BT_PARTS.name() || s.partial.name() == "clumsy_gemm_bf16_f32_edge_parts";
                assert_eq!(words, image.split_bt || image.split_edges);
            }
            if !k.is_multiple_of(16)
                && let Some(s) = split
            {
                if bt_padding == Some(0) {
                    let expected = if ODD_BT && image.split_bt {
                        BT_PARTS.name()
                    } else {
                        "clumsy_gemm_bf16_f32_parts"
                    };
                    assert_eq!(s.partial.name(), expected);
                } else {
                    assert_eq!(
                        s.partial.name() == "clumsy_gemm_bf16_f32_edge_parts",
                        edge && image.split_edges
                    );
                }
            }
            // SAFETY: padded A, B allocated through its last strided element, disjoint guarded output.
            // All allocations remain live through readback.
            unsafe { gemm.launch(&mut modules, Product::Bf16F32(args), &[], policy) }.unwrap();
            split.map(|s| s.scratch_len() / (m * n))
        };
        let heuristic = TuningPolicy::Enabled(TuningLevel::Heuristic);
        let split = submit(
            &mut gemm,
            &mut c,
            if k == 2049 { heuristic } else { TuningPolicy::Bypass },
        );
        let graph = if split.is_some() && k == 2049 {
            stream.memcpy_dtoh(&c, &mut out).unwrap();
            assert_eq!(out[1], 0.0, "the warm heuristic should have selected a split");
            // Reuse the larger allocation, including on replay after the
            // stream-bound owner has gone away. The frame retains the guards'
            // allocations; inputs are changed only outside capture.
            let mut frame = CaptureFrame::record(&stream).unwrap();
            assert_eq!(submit(&mut gemm, &mut c, TuningPolicy::Bypass), split);
            unsafe { frame.begin_capture() }.unwrap();
            assert_eq!(submit(&mut gemm, &mut c, TuningPolicy::Bypass), split);
            Some(frame.finish().unwrap())
        } else {
            None
        };
        stream.memcpy_dtoh(&c, &mut out).unwrap();
        stream.context().check_err().unwrap();
        if image.split_bf16_f32 && units >= 32 && fast {
            let fits = m * n * 2 * size_of::<f32>() <= 24 * 1024 * units as usize;
            // CUDA can keep direct BT packets on a broad grid, or on a
            // smaller grid when both the pitch and K64 panels are whole.
            let direct_bt = image.packed_bf16_f32
                && image.gpu.backend == Backend::Cuda
                && bt_padding.is_some()
                && (m * n > 2048 * units as usize
                    || (bt_padding == Some(0) && k == 2048 && m.div_ceil(32) * n.div_ceil(32) > units as usize));
            assert_eq!(split.is_some(), fits && k >= 2048 && !direct_bt);
            if k == 5120 {
                assert_eq!(split, Some(4));
            }
        } else if !image.split_bf16_f32 || !fast {
            assert_eq!(split, None);
        }
        assert!(out[0].is_nan() && out[m * n + 1].is_nan());
        for (i, &x) in out[1..=m * n].iter().enumerate() {
            let value = if i % n == 0 {
                f32::from(split.is_none())
            } else if i % n == 1 && k.is_multiple_of(128) {
                f32::from(split != Some(4))
            } else {
                k as f32
            };
            assert_eq!(x, if (i / n) % 2 == 0 { value } else { -value }, "k={k}, cell {i}");
        }
        if let Some(graph) = graph {
            gemm = DenseGemm::new(stream.clone());
            // Same module cache, fresh stream-local owner. A frame cannot grow
            // scratch for the cached split, so the direct dot retains the unit.
            {
                let _frame = CaptureFrame::record(&stream).unwrap();
                submit(&mut gemm, &mut c, heuristic);
            }
            stream.memcpy_dtoh(&c, &mut out).unwrap();
            assert_eq!(out[1], 1.0, "a cached split must not launch without workspace");
            stream
                .memcpy_htod(&mut a, &vec![BF16::from_f32(2.0); m * pitch])
                .unwrap();
            let mut release = stream.context().new_event(false).unwrap();
            // SAFETY: the module and external views stay live, all accesses
            // are serialized on the capture stream, and HIP needs publication.
            unsafe { graph.launch() }.unwrap();
            release.record(&stream).unwrap();
            release.synchronize().unwrap();
            stream.memcpy_dtoh(&c, &mut out).unwrap();
            assert!(out[0].is_nan() && out[m * n + 1].is_nan());
            for row in out[1..=m * n].chunks_exact(n) {
                assert_eq!(row[0], 0.0);
                assert!(row[1..].iter().all(|&x| x == (2 * k) as f32));
            }
        }
        eprintln!("{:?}: {m}×{n}×{k}, partitions={split:?}", image.gpu.backend);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and matching NN image"]
fn cuda_dense_precision() {
    dense_precision::<clumsy_gpu_driver::Cuda>();
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and matching NN image"]
fn hip_dense_precision() {
    dense_precision::<clumsy_gpu_driver::Hip>();
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and matching NN image"]
fn cuda_raw_fp8() {
    raw_fp8::<clumsy_gpu_driver::Cuda>();
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and matching NN image"]
fn hip_raw_fp8() {
    raw_fp8::<clumsy_gpu_driver::Hip>();
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_every_layout_matches_the_ordered_scalar_product() {
    f32_layouts::<clumsy_gpu_driver::Cuda>();
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device and matching NN image"]
fn cuda_half_matrix_steps_match_the_exact_product() {
    half_layouts::<clumsy_gpu_driver::Cuda>();
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device with a published NN code object"]
fn hip_every_layout_matches_the_ordered_scalar_product() {
    f32_layouts::<clumsy_gpu_driver::Hip>();
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires a HIP device and matching NN image"]
fn hip_half_matrix_steps_match_the_exact_product() {
    half_layouts::<clumsy_gpu_driver::Hip>();
}
