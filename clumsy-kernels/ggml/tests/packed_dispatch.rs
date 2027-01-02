#![cfg(feature = "ggml")]
use clumsy_compute::nn::quantized::QuantizedMatmulArgs;
use clumsy_compute::{
    BF16,
    DType,
    DynLayout,
    TypedKernel,
    encoding::QuantizedFormat,
    launch::{
        Backend,
        Gpu,
        KernelResources,
        LaunchContext,
        LaunchDecision,
        LaunchError,
    },
    memory::Global,
};
use clumsy_kernels_ggml::{
    MmqMode,
    ProductArgs,
};
use clumsy_kernels_nn::{
    PreparedMatmul,
    arguments::MatmulArgs,
};
#[path = "../../../clumsy-compute/tests/common/ggml_reference.rs"]
mod reference;

#[test]
fn superblock_mmq_matches_stock_decoders_across_tile_edges() {
    use QuantizedFormat as F;
    use clumsy_kernels_ggml::PackedProduct;

    let cases = reference::cases(include_bytes!(
        "../../../clumsy-compute/tests/fixtures/ggml-reference.bin"
    ));
    // Six 32-token tiles pair into three 64-token tiles, with a partial last tile.
    let (m, n, k) = (161usize, 129usize, 512usize);
    // Exactly representable matrix activations: every 32- and 64-value scale
    // is one, including groups whose scaled sum is not stored in D2S6.
    let x: Vec<f32> = (0..m * k)
        .map(|i| {
            if i % 32 == 0 {
                127.
            } else {
                ((i * 19 % 25) as i32 - 12) as f32
            }
        })
        .collect();
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[m, k]).unwrap(),
        &DynLayout::strided(&[k, n], &[1, 768]).unwrap(),
    )
    .unwrap();
    for format in [
        F::IQ1_M,
        F::IQ1_S,
        F::IQ2_XXS,
        F::IQ2_XS,
        F::IQ2_S,
        F::IQ3_XXS,
        F::IQ3_S,
        F::IQ4_XS,
        F::Q2_K,
        F::Q5_K,
        F::Q6_K,
    ] {
        let case = cases.iter().find(|c| c.format == format).unwrap();
        let words: Vec<_> = case
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        // Halfword-aligned base, three physical blocks per row, two logical
        // blocks. Alternating a zero block distinguishes the rows and K chunks.
        let mut w = vec![0u16; 1 + n * 3 * words.len()];
        for r in 0..n {
            let first = 1 + (3 * r + r % 2) * words.len();
            w[first..first + words.len()].copy_from_slice(&words);
        }
        let mut out = vec![f32::NAN; m * n + 2];
        let args = QuantizedMatmulArgs::new(
            prepared.bind(x.as_ptr(), core::ptr::null(), out[1..].as_mut_ptr()),
            w[1..].as_ptr().cast(),
            0,
        );
        let facts = Gpu {
            compute_unit_count: 1,
            ..gpu()
        };
        let p = PackedProduct::prepare(
            format,
            DType::F32,
            &args,
            prepared.metadata(),
            Some(&facts),
            MmqMode::Whole,
        )
        .unwrap()
        .unwrap();
        if matches!(
            format,
            F::Q5_K | F::Q6_K | F::IQ2_XXS | F::IQ2_XS | F::IQ2_S | F::IQ3_XXS | F::IQ3_S | F::IQ4_XS
        ) {
            let name = format!("{format:?}").to_ascii_lowercase();
            assert_eq!(p.multiply.name(), format!("clumsy_ggml_mmq64_m64_{name}"));
        }
        assert!(matches!(
            p.layout,
            clumsy_compute::nn::quantized::ggml::OperandLayout::Matrix(_)
        ));
        let mut packed = vec![0u128; 2 + p.scratch_bytes.div_ceil(16)];
        for (entry, packet) in p.stages(&args, packed[1..].as_mut_ptr().cast()) {
            unsafe { entry.dispatch(packet) };
        }
        assert!(out[0].is_nan() && out[m * n + 1].is_nan());
        assert_eq!((packed[0], packed[packed.len() - 1]), (0, 0));
        for t in 0..m {
            let expected: [f32; 2] =
                core::array::from_fn(|b| case.values.iter().zip(&x[t * k + b * 256..]).map(|(w, x)| w * x).sum());
            for r in 0..n {
                assert_eq!(out[1 + t * n + r], expected[r % 2], "{format:?} token {t} row {r}");
            }
        }
    }
}
#[test]
fn q6_k_mmq_keeps_finite_scaled_dots_in_range() {
    let (m, k) = (8, 256);
    // (-32) * (-128) * 2^-12 = 1 for every decoded weight.
    let mut w = [0u16; 105];
    w[96..104].fill(0x8080);
    w[104] = clumsy_compute::F16::from_f32(2f32.powi(-12)).to_bits();
    let x = vec![2f32.powi(116); m * k];
    let mut out = vec![f32::NAN; m];
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[m, k]).unwrap(),
        &DynLayout::strided(&[k, 1], &[1, k]).unwrap(),
    )
    .unwrap();
    let args = QuantizedMatmulArgs::new(
        prepared.bind(x.as_ptr(), core::ptr::null(), out.as_mut_ptr()),
        w.as_ptr().cast(),
        0,
    );
    let p = clumsy_kernels_ggml::PackedProduct::prepare(
        QuantizedFormat::Q6_K,
        DType::F32,
        &args,
        prepared.metadata(),
        Some(&gpu()),
        MmqMode::Whole,
    )
    .unwrap()
    .unwrap();
    assert!(matches!(
        p.layout,
        clumsy_compute::nn::quantized::ggml::OperandLayout::Matrix(_)
    ));
    let mut packed = vec![0u128; p.scratch_bytes.div_ceil(16)];
    for (entry, packet) in p.stages(&args, packed.as_mut_ptr().cast()) {
        unsafe { entry.dispatch(packet) };
    }
    assert_eq!(out, vec![2f32.powi(124); m]);
}

fn gpu() -> Gpu {
    Gpu {
        backend: Backend::Cuda,
        compute_capability: (8, 9),
        compute_unit_count: 76,
        multiprocessor_count: 76,
        subgroup_size: 32,
        max_work_items_per_workgroup: 1024,
        max_workgroup_size: [1024, 1024, 64],
        max_grid_dim: [512, 65535, 65535],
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

fn typed_packet<T>(m: usize, n: usize, k: usize, batch: usize) -> QuantizedMatmulArgs<T> {
    // These geometry-only fixtures supply their own one-axis metadata, including
    // malformed tables. Keep that raw packet contract independent of preparation.
    QuantizedMatmulArgs::new(
        MatmulArgs {
            lhs: Global::new(core::ptr::null()),
            rhs: Global::new(core::ptr::null()),
            output: Global::new_mut(core::ptr::null_mut()),
            len: (batch * m * n) as u64,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            lhs_strides: [k as u64, 1],
            rhs_strides: [1, k as u64],
            axes: Global::new(core::ptr::null()),
            batch_rank: 1,
        },
        core::ptr::null(),
        0,
    )
}

fn resources() -> KernelResources {
    KernelResources {
        max_work_items_per_workgroup: 1024,
        registers_per_work_item: 0,
        static_shared_bytes: 0,
        local_bytes: 0,
        max_dynamic_shared_bytes: 49152,
    }
}

struct StreamFinishEntry {
    kernel: TypedKernel<ProductArgs>,
    checked: unsafe fn(ProductArgs) -> Result<(), LaunchError>,
    rows: u32,
    tokens: u32,
    quantum: u32,
}

fn stream_finish_entries() -> [StreamFinishEntry; 6] {
    macro_rules! entry {
        ($name:ident, $rows:literal, $tokens:literal, $quantum:literal) => {
            StreamFinishEntry {
                kernel: clumsy_kernels_ggml::$name::TYPED,
                checked: clumsy_kernels_ggml::$name::dispatch_checked,
                rows: $rows,
                tokens: $tokens,
                quantum: $quantum,
            }
        };
    }
    [
        entry!(clumsy_ggml_stream128_64_finish, 64, 32, 128),
        entry!(clumsy_ggml_stream256_64_finish, 64, 32, 256),
        entry!(clumsy_ggml_stream128_64x16_finish, 64, 16, 128),
        entry!(clumsy_ggml_stream256_64x16_finish, 64, 16, 256),
        entry!(clumsy_ggml_stream128_128_finish, 128, 32, 128),
        entry!(clumsy_ggml_stream256_128_finish, 128, 32, 256),
    ]
}

fn stream_finish_packet(entry: &StreamFinishEntry) -> ProductArgs {
    let k = u64::from(entry.quantum) * 3;
    ProductArgs {
        lhs: Global::new(core::ptr::null()),
        rhs: Global::new(core::ptr::null()),
        output: Global::new_mut(core::ptr::null_mut()),
        axes: Global::new(core::ptr::null()),
        packed: Global::new_mut(core::ptr::null_mut()),
        len: u64::from(entry.rows) + 1,
        m: 1,
        n: u64::from(entry.rows) + 1,
        k,
        lhs_strides: [k, 1],
        rhs_strides: [1, k],
        batch_rank: 0,
        rhs_offset: 0,
        extent: k.next_multiple_of(512),
        workgroup_count: 1,
        workgroup_size: entry.tokens,
        shared: 0,
        bf16: 0,
        parts: 5,
    }
}

#[test]
fn stream_finish_rejects_invalid_packets_before_geometry() {
    let invalid: [(&str, fn(&mut ProductArgs)); 12] = [
        ("zero workers", |a| a.parts = 0),
        ("too many workers", |a| a.parts = 7),
        ("zero m", |a| a.m = 0),
        ("zero n", |a| a.n = 0),
        ("zero k", |a| a.k = 0),
        ("zero len", |a| a.len = 0),
        ("incomplete batch", |a| a.len += 1),
        ("wide m", |a| a.m = u64::from(u32::MAX) + 1),
        ("wide n", |a| a.n = u64::from(u32::MAX) + 1),
        ("wide last index", |a| a.len = u64::from(u32::MAX) + 2),
        ("wrong extent", |a| a.extent += 512),
        ("packet before geometry", |a| {
            a.parts = 0;
            a.workgroup_count = 0;
            a.workgroup_size = 0;
        }),
    ];
    let mut failures = Vec::new();
    for entry in stream_finish_entries() {
        assert!(matches!(
            entry.kernel.plan(
                &stream_finish_packet(&entry),
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            ),
            Ok(LaunchDecision::Run(_))
        ));
        for (label, mutate) in invalid {
            let mut args = stream_finish_packet(&entry);
            mutate(&mut args);
            let result = entry.kernel.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources(),
                },
            );
            if !matches!(result, Err(LaunchError::InvalidWork(_))) {
                failures.push(format!("{}: {label}: {result:?}", entry.kernel.name()));
            }
            // Malformed metadata must return before touching these null handles.
            assert!(matches!(
                unsafe { (entry.checked)(args) },
                Err(LaunchError::InvalidWork(_))
            ));
        }
        #[cfg(target_pointer_width = "64")]
        {
            // Coordinate bounds fit, but tiles * 256 K chunks exceeds u32.
            let mut args = stream_finish_packet(&entry);
            args.n = 1 << 31;
            args.len = args.n;
            args.k = u64::from(entry.quantum) * 256;
            args.extent = args.k;
            args.parts = 1;
            let result = entry.kernel.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources(),
                },
            );
            if !matches!(result, Err(LaunchError::InvalidWork(_))) {
                failures.push(format!("{}: schedule overflow: {result:?}", entry.kernel.name()));
            }
            assert!(matches!(
                unsafe { (entry.checked)(args) },
                Err(LaunchError::InvalidWork(_))
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn stream_finish_keeps_scalar_geometry_and_schedule_edges() {
    for entry in stream_finish_entries() {
        for (backend, subgroup_size) in [(Backend::Cuda, 32), (Backend::Hip, 64)] {
            let facts = Gpu {
                backend,
                subgroup_size,
                ..gpu()
            };
            for parts in [1, 5, 6] {
                let mut args = stream_finish_packet(&entry);
                args.k -= 1; // Partial final K chunk, with tails in M and N too.
                args.parts = parts;
                args.workgroup_count = 7;
                args.workgroup_size = 8;
                args.shared = 128;
                let LaunchDecision::Run(plan) = entry
                    .kernel
                    .plan(
                        &args,
                        &(),
                        &LaunchContext {
                            gpu: &facts,
                            function: &resources(),
                        },
                    )
                    .unwrap()
                else {
                    panic!("expected scalar finish launch")
                };
                assert_eq!(plan.config.workgroup_count, [7, 1, 1]);
                assert_eq!(plan.config.workgroup_size, [8, 1, 1]);
                assert_eq!(plan.config.dynamic_shared_bytes, 128);
                assert_eq!(plan.work_items, 7); // The existing GPU grid-based work unit.
            }
        }
        let mut args = stream_finish_packet(&entry);
        args.workgroup_count = 0;
        assert!(matches!(
            entry.kernel.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
        args.workgroup_count = 1;
        let limited = KernelResources {
            max_work_items_per_workgroup: 1,
            ..resources()
        };
        assert!(matches!(
            entry.kernel.plan(
                &args,
                &(),
                &LaunchContext {
                    gpu: &gpu(),
                    function: &limited
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
        #[cfg(target_pointer_width = "64")]
        {
            args.m = 8;
            args.n = 1 << 29;
            args.len = 1 << 32; // The count is wide, but its last index fits u32.
            args.k = 256;
            args.extent = 512;
            args.parts = 1;
            assert!(matches!(
                entry.kernel.plan(
                    &args,
                    &(),
                    &LaunchContext {
                        gpu: &gpu(),
                        function: &resources()
                    }
                ),
                Ok(LaunchDecision::Run(_))
            ));
            args.n += 1;
            args.len = args.m * args.n;
            assert!(matches!(
                entry.kernel.plan(
                    &args,
                    &(),
                    &LaunchContext {
                        gpu: &gpu(),
                        function: &resources()
                    }
                ),
                Err(LaunchError::InvalidWork(_))
            ));
        }
    }
}

#[test]
fn checked_stream_finishes_read_only_live_slots_and_round_bf16_once() {
    const GUARD: usize = 8;
    const SENTINEL: f32 = -91.;
    for entry in stream_finish_entries() {
        let rows = entry.rows as usize;
        let tile = rows * entry.tokens as usize;
        let len = rows + 1;
        let mut partials = vec![f32::NAN; 2 * 5 * tile + 2 * GUARD];
        partials[..GUARD].fill(SENTINEL);
        partials[GUARD + 2 * 5 * tile..].fill(SENTINEL);
        // Two tiles, three chunks each, five workers: boundaries 0,1,2,3,4,6.
        // Tile 0 uses slots 1/2/4; tile 1 uses slots 7/8. Other slots stay NaN.
        for p in 0..rows {
            partials[GUARD + tile + p] = 16_777_216.;
            partials[GUARD + 2 * tile + p] = 1.;
            partials[GUARD + 4 * tile + p] = -16_777_216.;
        }
        partials[GUARD + 7 * tile] = 256.75;
        partials[GUARD + 8 * tile] = 0.75;
        let before: Vec<_> = partials.iter().map(|v| v.to_bits()).collect();
        let packet = || {
            let mut args = stream_finish_packet(&entry);
            args.lhs = Global::new(partials[GUARD..].as_ptr().cast());
            // CPU logical admission is independent of these GPU coordinates.
            args.workgroup_count = 0;
            args.workgroup_size = 0;
            args
        };

        let mut out = vec![SENTINEL; len + 2 * GUARD];
        let mut args = packet();
        args.output = Global::new_mut(out[GUARD..].as_mut_ptr().cast());
        unsafe { (entry.checked)(args).unwrap() };
        assert!(out[GUARD..GUARD + rows].iter().all(|v| *v == 0.));
        assert_eq!(out[GUARD + rows], 257.5);
        assert!(out[..GUARD].iter().chain(&out[GUARD + len..]).all(|v| *v == SENTINEL));

        let sentinel = BF16::from_f32(SENTINEL);
        let mut half = vec![sentinel; len + 2 * GUARD];
        let mut args = packet();
        args.bf16 = 2; // Every nonzero flag retains the BF16 meaning.
        args.output = Global::new_mut(half[GUARD..].as_mut_ptr().cast());
        unsafe { (entry.checked)(args).unwrap() };
        assert!(half[GUARD..GUARD + rows].iter().all(|v| v.to_f32() == 0.));
        assert_eq!(half[GUARD + rows].to_f32(), 258.);
        assert!(half[..GUARD].iter().chain(&half[GUARD + len..]).all(|v| *v == sentinel));

        // One worker cuts no tiles, so finish is legal and writes nothing.
        out.fill(SENTINEL);
        let mut args = packet();
        args.parts = 1;
        args.output = Global::new_mut(out[GUARD..].as_mut_ptr().cast());
        unsafe { (entry.checked)(args).unwrap() };
        assert!(out.iter().all(|v| *v == SENTINEL));
        assert!(partials.iter().map(|v| v.to_bits()).eq(before));
    }
}

#[test]
fn vector_rows_match_general_pack_with_zero_k_padding() {
    use clumsy_kernels_ggml::PackedProduct;

    let (m, n, k) = (4, 1, 544);
    for singleton in [false, true] {
        let (left_dims, right_dims, right_strides) = if singleton {
            (vec![1, m, k], vec![1, 1, k, n], vec![0, 0, 1, k])
        } else {
            (vec![m, k], vec![k, n], vec![1, k])
        };
        let prepared = PreparedMatmul::new(
            &DynLayout::contiguous(&left_dims).unwrap(),
            &DynLayout::strided(&right_dims, &right_strides).unwrap(),
        )
        .unwrap();
        assert!(prepared.metadata().is_empty());
        assert!(
            prepared
                .output_layout()
                .dims()
                .eq(if singleton { vec![1, 1, m, n] } else { vec![m, n] })
        );
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 251) as f32 - 120.0) / 7.0).collect();
        let a = QuantizedMatmulArgs::new(
            prepared.bind(x.as_ptr(), core::ptr::null(), core::ptr::null_mut()),
            core::ptr::null(),
            0,
        );
        let select = |facts: &Gpu| {
            PackedProduct::prepare(
                QuantizedFormat::Q8_0,
                DType::F32,
                &a,
                prepared.metadata(),
                Some(facts),
                MmqMode::Disabled,
            )
            .unwrap()
            .unwrap()
        };
        let facts = gpu();
        let mut limited = gpu();
        limited.max_grid_dim[1] = 1;
        let run = |facts: &Gpu, direct| {
            let pack = select(facts);
            let words = pack.scratch_bytes / 4;
            let mut dst = vec![0xa5a5a5a5u32; words + 8];
            let (entry, packet) = pack.stages(&a, dst[4..].as_mut_ptr().cast()).next().unwrap();
            if direct {
                assert_eq!(entry.name(), "clumsy_ggml_pack_vector_rows");
            }
            let LaunchDecision::Run(plan) = entry
                .plan(
                    &packet,
                    &(),
                    &LaunchContext {
                        gpu: facts,
                        function: &resources(),
                    },
                )
                .unwrap()
            else {
                panic!("expected pack")
            };
            assert_eq!(
                plan.config.workgroup_count,
                if direct { [4, m as u32, 1] } else { [16, 1, 1] }
            );
            unsafe { entry.dispatch(packet) };
            assert!(dst[..4].iter().chain(&dst[4 + words..]).all(|w| *w == 0xa5a5a5a5));
            dst
        };
        assert_eq!(run(&facts, true), run(&limited, false));
    }
}
#[test]
fn shader_pack_fits_one_host_binding_before_committing_to_mmq() {
    use clumsy_kernels_ggml::PackedProduct;

    // On a 32-bit host four or five bindings leave 29 bits for offsets.
    // K=32 pads to 512, even though the same activation row is broadcast.
    let plan = |rows, limit| {
        let mut a = typed_packet::<BF16>(rows, 1, 32, 1);
        a.lhs_strides[0] = 0;
        PackedProduct::prepare_shader(QuantizedFormat::Q8_0, DType::F32, &a, &[1, 0, 0], limit).unwrap()
    };
    let limit = (1 << 29) - 1;
    let rows = limit / 576;
    assert_eq!(plan(rows, limit).unwrap().scratch_bytes, rows * 576);
    assert!(plan(rows + 1, limit).is_none());
    assert!(plan(4_000_000, limit).is_none()); // Exceeds isize::MAX on wasm32.
}

#[test]
fn hip_mmq_pack_bounds_global_x_without_allocating_the_batch() {
    let k = 512 << 20;
    let a = typed_packet::<BF16>(32, 1, k, 1);
    let facts = Gpu {
        backend: Backend::Hip,
        max_grid_dim: [u32::MAX, 65535, 65535],
        ..gpu()
    };
    // One large K range needs 2^24 pack workgroups without overflowing a batch's packed base.
    let axes = [1, (32 * k) as u64, 0];
    let p = clumsy_kernels_ggml::PackedProduct::prepare(
        QuantizedFormat::Q8_0,
        DType::F32,
        &a,
        &axes,
        Some(&facts),
        MmqMode::Auto,
    )
    .unwrap()
    .unwrap();
    let mut stages = p.stages(&a, core::ptr::null_mut());
    let (entry, pack) = stages.next().unwrap();
    let (_, product) = stages.next().unwrap();
    assert_eq!(entry.name(), "clumsy_ggml_pack_d4");
    assert_eq!(pack.workgroup_count, u32::MAX / pack.workgroup_size);
    assert!(product.workgroup_count.checked_mul(product.workgroup_size).is_some());
}

#[cfg(all(feature = "ggml", target_pointer_width = "64"))]
#[test]
fn q4_matmul32_checks_output_and_packed_bases_before_launch() {
    use clumsy_kernels_ggml::PackedProduct;
    let gpu = gpu();
    let admitted = |m, n, k, batch, dev: &Gpu| {
        let a = typed_packet::<f32>(m, n, k, batch);
        let axes = [batch as u64, (m * k) as u64, 0];
        PackedProduct::prepare(
            QuantizedFormat::Q4_K,
            DType::F32,
            &a,
            &axes[..3 * a.batch_rank as usize],
            Some(dev),
            MmqMode::Auto,
        )
        .unwrap()
        .is_some()
    };
    // Last output index is exactly u32::MAX. One more column no longer fits.
    assert!(admitted(8, 1 << 29, 256, 1, &gpu));
    assert!(!admitted(8, (1 << 29) + 1, 256, 1, &gpu));
    // Output is tiny. It is the second batch's packed u32-word base that crosses the limit.
    let k = u32::MAX as usize / (32 * 36) / 4 * 512;
    assert!(admitted(32, 1, k, 2, &gpu));
    assert!(!admitted(32, 1, k + 256, 2, &gpu)); // extent rounds up to the next 512
    assert!(!admitted(
        32,
        1,
        k + 256,
        2,
        &Gpu {
            backend: Backend::Hip,
            ..gpu
        }
    ));

    let a = typed_packet::<f32>(32, 128, 256, 1);
    // A batch dimension cannot exceed the total number of batches.
    assert!(
        PackedProduct::prepare(
            QuantizedFormat::Q4_K,
            DType::F32,
            &a,
            &[1 << 32, 8192, 0],
            Some(&gpu),
            MmqMode::Auto
        )
        .is_err()
    );
    let p = PackedProduct::prepare(
        QuantizedFormat::Q4_K,
        DType::F32,
        &a,
        &[1, 32 * 256, 0],
        Some(&gpu),
        MmqMode::Auto,
    )
    .unwrap()
    .unwrap();
    let (entry, mut packet) = p.stages(&a, core::ptr::null_mut()).nth(1).unwrap();
    assert!(
        entry
            .plan(
                &packet,
                &(),
                &LaunchContext {
                    gpu: &gpu,
                    function: &resources()
                }
            )
            .is_ok()
    );
    packet.extent += 512;
    assert!(
        entry
            .plan(
                &packet,
                &(),
                &LaunchContext {
                    gpu: &gpu,
                    function: &resources()
                }
            )
            .is_err()
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn mmq16_accepts_a_wide_second_half_word_offset() {
    use clumsy_kernels_ggml::{
        PackedProduct,
        PackedRecipe,
    };
    let gpu = gpu();
    let recipe = PackedRecipe::Mmq { rows: 64, tokens: 16 };
    // The last batch starts at word 4_294_967_040. The second half-tile
    // starts 16 * 36 words later, which the worker computes in usize.
    for (batches, legal) in [(1_754_481, true), (1_754_482, false)] {
        let a = typed_packet::<f32>(17, 1, 32, batches);
        let p = PackedProduct::prepare_recipe(
            QuantizedFormat::Q8_0,
            DType::F32,
            &a,
            &[batches as u64, 17 * 32, 0],
            Some(&gpu),
            recipe,
        )
        .unwrap();
        assert_eq!(p.is_some(), legal);
        if let Some(p) = p {
            let (entry, packet) = p.stages(&a, core::ptr::null_mut()).nth(1).unwrap();
            entry
                .plan(
                    &packet,
                    &(),
                    &LaunchContext {
                        gpu: &gpu,
                        function: &resources(),
                    },
                )
                .unwrap();
        }
    }
}

#[test]
fn hip_q8_tiled_plan_uses_the_entry_shape() {
    let facts = Gpu {
        backend: Backend::Hip,
        ..gpu()
    };
    let a = typed_packet::<f32>(35, 129, 288, 1);
    let p = clumsy_kernels_ggml::PackedProduct::prepare(
        QuantizedFormat::Q8_0,
        DType::F32,
        &a,
        &[1, 35 * 288, 0],
        Some(&facts),
        MmqMode::Auto,
    )
    .unwrap()
    .unwrap();
    let (entry, mut packet) = p.stages(&a, core::ptr::null_mut()).nth(1).unwrap();
    assert_eq!(entry.name(), "clumsy_ggml_mmq64_q8_0");
    packet.workgroup_count = 1;
    let LaunchDecision::Run(plan) = entry
        .plan(
            &packet,
            &(),
            &LaunchContext {
                gpu: &facts,
                function: &resources(),
            },
        )
        .unwrap()
    else {
        panic!("expected a launch")
    };
    assert_eq!(plan.config.workgroup_count, [6, 1, 1]);
    assert_eq!(plan.config.workgroup_size, [256, 1, 1]);
    assert!(matches!(
        entry.plan(
            &packet,
            &(),
            &LaunchContext {
                gpu: &Gpu {
                    subgroup_size: 64,
                    ..facts
                },
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidGeometry(_))
    ));
    packet.parts = 0;
    assert!(matches!(
        entry.plan(
            &packet,
            &(),
            &LaunchContext {
                gpu: &Gpu {
                    subgroup_size: 64,
                    ..facts
                },
                function: &resources()
            }
        ),
        Err(LaunchError::InvalidWork(_))
    ));
}

#[test]
fn plan_rejections_preserve_packet_errors() {
    use clumsy_kernels_ggml::{
        PackedProduct,
        PackedRecipe,
    };
    let facts = gpu();
    let unsupported = Gpu {
        subgroup_size: 64,
        ..facts
    };
    let invalid_width = Gpu {
        subgroup_size: 16,
        ..facts
    };
    let dense = PreparedMatmul::new(
        &DynLayout::contiguous(&[4, 544]).unwrap(),
        &DynLayout::strided(&[544, 1], &[1, 544]).unwrap(),
    )
    .unwrap();
    let args = QuantizedMatmulArgs::new(
        dense.bind(core::ptr::null::<f32>(), core::ptr::null(), core::ptr::null_mut()),
        core::ptr::null(),
        0,
    );
    let product = PackedProduct::prepare(
        QuantizedFormat::Q8_0,
        DType::F32,
        &args,
        dense.metadata(),
        Some(&facts),
        MmqMode::Disabled,
    )
    .unwrap()
    .unwrap();
    let (pack, mut packet) = product.stages(&args, core::ptr::null_mut()).next().unwrap();
    assert!(matches!(
        pack.plan(
            &packet,
            &(),
            &LaunchContext {
                gpu: &facts,
                function: &resources()
            }
        ),
        Ok(LaunchDecision::Run(_))
    ));
    let limited = Gpu {
        max_grid_dim: [512, 1, 65535],
        ..facts
    };
    for device in [unsupported, invalid_width, limited] {
        assert!(matches!(
            pack.plan(
                &packet,
                &(),
                &LaunchContext {
                    gpu: &device,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
    }
    packet.bf16 = 1;
    for device in [facts, unsupported, invalid_width, limited] {
        assert!(matches!(
            pack.plan(
                &packet,
                &(),
                &LaunchContext {
                    gpu: &device,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
    }

    let args = typed_packet::<f32>(1, 65, 768, 2);
    for recipe in [
        PackedRecipe::Mmq { rows: 64, tokens: 32 },
        PackedRecipe::StreamK {
            rows: 64,
            tokens: 32,
            k_chunk: 256,
            workers: 2,
        },
    ] {
        let product = PackedProduct::prepare_recipe(
            QuantizedFormat::Q8_0,
            DType::F32,
            &args,
            &[2, 768, 0],
            Some(&facts),
            recipe,
        )
        .unwrap()
        .unwrap();
        let (entry, mut packet) = product.stages(&args, core::ptr::null_mut()).nth(1).unwrap();
        assert!(matches!(
            entry.plan(
                &packet,
                &(),
                &LaunchContext {
                    gpu: &facts,
                    function: &resources()
                }
            ),
            Ok(LaunchDecision::Run(_))
        ));
        assert!(matches!(
            entry.plan(
                &packet,
                &(),
                &LaunchContext {
                    gpu: &unsupported,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidGeometry(_))
        ));
        packet.parts = 0;
        assert!(matches!(
            entry.plan(
                &packet,
                &(),
                &LaunchContext {
                    gpu: &unsupported,
                    function: &resources()
                }
            ),
            Err(LaunchError::InvalidWork(_))
        ));
    }
}

// Whether a 128-channel CUDA entry is available outside the short-K region.
const MMQ_FORMATS: [(QuantizedFormat, bool); 13] = {
    use QuantizedFormat as F;
    [
        (F::Q8_0, true),
        (F::Q4_K, true),
        (F::Q5_K, true),
        (F::Q6_K, false),
        (F::IQ4_XS, true),
        (F::IQ1_M, false),
        (F::IQ1_S, false),
        (F::IQ2_XXS, false),
        (F::IQ2_XS, false),
        (F::IQ2_S, false),
        (F::IQ3_XXS, false),
        (F::IQ3_S, false),
        (F::Q2_K, false),
    ]
};

#[test]
fn short_cuda_dots_use_64_channels_for_all_formats_through_two_subgroups() {
    let facts = Gpu {
        compute_unit_count: 76,
        ..gpu()
    };
    for (format, wide) in MMQ_FORMATS {
        let default = if wide { 128 } else { 64 };
        let name = format!("{format:?}").to_ascii_lowercase();
        for (n, k, rows) in [
            (76 * 64, 1024, 64),
            (76 * 64 + 1, 1024, default),
            (76 * 64, 1280, default),
        ] {
            let a = typed_packet::<f32>(32, n, k, 2);
            let p = clumsy_kernels_ggml::PackedProduct::prepare(
                format,
                DType::F32,
                &a,
                &[2, (32 * k) as u64, 0],
                Some(&facts),
                MmqMode::Auto,
            )
            .unwrap()
            .unwrap();
            let (entry, packet) = p.stages(&a, core::ptr::null_mut()).nth(1).unwrap();
            assert_eq!(entry.name(), format!("clumsy_ggml_mmq{rows}_{name}"));
            assert_eq!(packet.parts, 1);
            assert_eq!(packet.workgroup_count as usize, n.div_ceil(rows) * 2);
        }
    }
}

#[test]
fn explicit_split_k_preserves_partition_storage_and_grid_caps() {
    use clumsy_kernels_ggml::{
        PackedProduct,
        PackedRecipe,
    };
    for backend in [Backend::Cuda, Backend::Hip] {
        let facts = Gpu {
            backend,
            compute_unit_count: if backend == Backend::Hip { 64 } else { 76 },
            multiprocessor_count: if backend == Backend::Hip { 32 } else { 76 },
            max_grid_dim: [7, 1, 1],
            ..gpu()
        };
        for (format, wide) in MMQ_FORMATS {
            let rows = if wide && backend == Backend::Cuda { 128 } else { 64 };
            for (n, k, batches, parts) in [
                (16 * rows, 12288, 1, 4),
                (16 * rows, 2048, 1, 2),
                (16 * rows, 1024, 1, 1),
                (16 * rows, 12288, 8, 1),
                (128 * rows, 12288, 1, 1),
            ] {
                let split = parts > 1;
                let a = typed_packet::<BF16>(32, n, k, batches);
                let axes = [batches as u64, (32 * k) as u64, 0];
                let recipe = if split {
                    PackedRecipe::SplitK {
                        rows: rows as u32,
                        tokens: 32,
                        parts: parts as u32,
                    }
                } else {
                    PackedRecipe::Mmq {
                        rows: rows as u32,
                        tokens: 32,
                    }
                };
                let p = PackedProduct::prepare_recipe(format, DType::F32, &a, &axes, Some(&facts), recipe)
                    .unwrap()
                    .unwrap();
                assert_eq!(p.is_split(), split);
                let pack_bytes = p.layout.bytes(32, k, batches).unwrap();
                assert_eq!(
                    p.scratch_bytes,
                    pack_bytes + if split { 4 * parts * a.len as usize } else { 0 }
                );
                let stages: Vec<_> = p.stages(&a, core::ptr::null_mut()).collect();
                assert_eq!(stages.len(), if split { 3 } else { 2 });
                if split {
                    let (entry, packet) = &stages[1];
                    let LaunchDecision::Run(plan) = entry
                        .plan(
                            packet,
                            &(),
                            &LaunchContext {
                                gpu: &facts,
                                function: &resources(),
                            },
                        )
                        .unwrap()
                    else {
                        panic!("expected split")
                    };
                    assert_eq!(packet.parts, parts as u32);
                    assert_eq!(plan.work_items, 16 * parts as u64);
                    assert_eq!(plan.config.workgroup_count[0], 7);
                    assert_eq!(stages[2].0.name(), "clumsy_ggml_mmq_sum_parts");
                }
            }
        }
    }
}

#[test]
fn cuda_iq_tiles_do_not_pad_an_extra_32_tokens() {
    use QuantizedFormat as F;
    use clumsy_kernels_ggml::{
        PackedProduct,
        PackedRecipe,
    };

    let a = typed_packet::<f32>(65, 17408, 5120, 1);
    for (format, rows, tokens) in [
        (F::IQ2_S, 64, 32),
        (F::IQ2_XS, 64, 32),
        (F::IQ2_XXS, 64, 32),
        (F::IQ3_S, 64, 32),
        (F::IQ3_XXS, 64, 32),
        (F::IQ4_XS, 128, 32),
        (F::Q5_K, 64, 64),
        (F::Q6_K, 64, 64),
    ] {
        let p = PackedProduct::prepare(format, DType::F32, &a, &[1, 65 * 5120, 0], Some(&gpu()), MmqMode::Auto)
            .unwrap()
            .unwrap();
        assert_eq!(p.recipe(), PackedRecipe::Mmq { rows, tokens }, "{format:?}");
    }
}

#[test]
fn default_uses_vector_whole_or_k128_without_static_planes() {
    use clumsy_kernels_ggml::PackedProduct;
    for (m, n, k, batches, entry) in [
        (1, 4096, 5120, 1, "clumsy_ggml_mmvq_"),
        (8, 4096, 1024, 1, "clumsy_ggml_mmq"),
        (32, 4096, 5120, 1, "clumsy_ggml_stream128_"),
        (32, 4096, 5120, 8, "clumsy_ggml_mmq"),
    ] {
        let a = typed_packet::<f32>(m, n, k, batches);
        let axes = [batches as u64, (m * k) as u64, 0];
        let facts = gpu();
        let p = PackedProduct::prepare(
            QuantizedFormat::Q4_K,
            DType::F32,
            &a,
            &axes,
            Some(&facts),
            MmqMode::Auto,
        )
        .unwrap()
        .unwrap();
        let stages: Vec<_> = p.stages(&a, core::ptr::null_mut()).collect();
        assert!(stages[1].0.name().starts_with(entry), "{}", stages[1].0.name());
        assert_eq!(stages.len(), if entry.contains("stream") { 3 } else { 2 });
        for (entry, packet) in &stages {
            entry
                .plan(
                    packet,
                    &(),
                    &LaunchContext {
                        gpu: &facts,
                        function: &resources(),
                    },
                )
                .unwrap();
        }
    }
}

#[test]
fn explicit_recipes_separate_legality_from_default_preferences() {
    use clumsy_kernels_ggml::{
        PackedProduct,
        PackedRecipe,
    };
    let facts = gpu();
    for (format, _) in MMQ_FORMATS {
        let a = typed_packet::<f32>(1, 65, 768, 2);
        let axes = [2, 768, 0];
        let default = PackedProduct::prepare(format, DType::F32, &a, &axes, Some(&facts), MmqMode::Auto)
            .unwrap()
            .unwrap();
        assert!(matches!(default.recipe(), PackedRecipe::Mmvq { .. }));
        for &[rows, tokens] in PackedProduct::supported_tiles(format) {
            let recipes = [
                PackedRecipe::Mmq { rows, tokens },
                PackedRecipe::SplitK { rows, tokens, parts: 3 },
                PackedRecipe::StreamK {
                    rows,
                    tokens,
                    k_chunk: 128,
                    workers: 2,
                },
                PackedRecipe::StreamK {
                    rows,
                    tokens,
                    k_chunk: 256,
                    workers: 2,
                },
                PackedRecipe::StreamK {
                    rows,
                    tokens,
                    k_chunk: 512,
                    workers: 2,
                },
            ];
            for recipe in recipes {
                let product =
                    PackedProduct::prepare_recipe(format, DType::F32, &a, &axes, Some(&facts), recipe).unwrap();
                if tokens == 64 && !matches!(recipe, PackedRecipe::Mmq { .. }) {
                    // The 64-token entries only support whole-K products.
                    assert!(product.is_none());
                    continue;
                }
                let product = product.unwrap();
                assert_eq!(product.recipe(), recipe);
                for (entry, packet) in product.stages(&a, core::ptr::null_mut()) {
                    entry
                        .plan(
                            &packet,
                            &(),
                            &LaunchContext {
                                gpu: &facts,
                                function: &resources(),
                            },
                        )
                        .unwrap();
                }
            }
        }
    }
    let a = typed_packet::<f32>(17, 65, 768, 2);
    let axes = [2, 17 * 768, 0];
    assert!(
        PackedProduct::prepare(
            QuantizedFormat::Q8_0,
            DType::F32,
            &a,
            &axes,
            Some(&facts),
            MmqMode::Disabled
        )
        .unwrap()
        .is_none()
    );
    let recipe = PackedRecipe::Mmvq { columns: 8, rows: 2 };
    let product = PackedProduct::prepare_recipe(QuantizedFormat::Q8_0, DType::F32, &a, &axes, Some(&facts), recipe)
        .unwrap()
        .unwrap();
    let (_, packet) = product.stages(&a, core::ptr::null_mut()).nth(1).unwrap();
    assert_eq!(packet.workgroup_count, 65u32.div_ceil(2) * 17u32.div_ceil(8) * 2);
    assert_eq!(packet.workgroup_size, 64);
}

#[test]
fn explicit_recipes_keep_numerical_geometry_and_partition_bounds() {
    use clumsy_kernels_ggml::{
        PackedProduct,
        PackedRecipe,
    };
    let a = typed_packet::<f32>(1, 65, 768, 1);
    let axes = [1, 768, 0];
    let facts = gpu();
    let whole = PackedRecipe::Mmq { rows: 64, tokens: 16 };
    for recipe in [
        PackedRecipe::Mmvq { columns: 0, rows: 2 },
        PackedRecipe::Mmvq { columns: 8, rows: 4 },
        PackedRecipe::Mmq { rows: 128, tokens: 16 },
        PackedRecipe::SplitK {
            rows: 64,
            tokens: 16,
            parts: 0,
        },
        PackedRecipe::SplitK {
            rows: 64,
            tokens: 16,
            parts: 1,
        },
        PackedRecipe::SplitK {
            rows: 64,
            tokens: 16,
            parts: 4,
        },
        PackedRecipe::StreamK {
            rows: 64,
            tokens: 16,
            k_chunk: 64,
            workers: 2,
        },
        PackedRecipe::StreamK {
            rows: 64,
            tokens: 16,
            k_chunk: 512,
            workers: 0,
        },
        PackedRecipe::StreamK {
            rows: 64,
            tokens: 16,
            k_chunk: 512,
            workers: 7,
        },
    ] {
        assert!(
            PackedProduct::prepare_recipe(QuantizedFormat::Q8_0, DType::F32, &a, &axes, Some(&facts), recipe)
                .unwrap()
                .is_none(),
            "{recipe:?}"
        );
    }
    for reconstruction in [DType::F16, DType::BF16] {
        assert!(
            PackedProduct::prepare_recipe(QuantizedFormat::Q8_0, reconstruction, &a, &axes, Some(&facts), whole)
                .unwrap()
                .is_none()
        );
    }
    let wave64 = Gpu {
        subgroup_size: 64,
        ..facts
    };
    assert!(
        PackedProduct::prepare_recipe(QuantizedFormat::Q8_0, DType::F32, &a, &axes, Some(&wave64), whole)
            .unwrap()
            .is_none()
    );
    let limited = Gpu {
        max_grid_dim: [1, 1, 1],
        ..facts
    };
    let stream = PackedRecipe::StreamK {
        rows: 64,
        tokens: 16,
        k_chunk: 256,
        workers: 2,
    };
    assert!(
        PackedProduct::prepare_recipe(QuantizedFormat::Q8_0, DType::F32, &a, &axes, Some(&limited), stream)
            .unwrap()
            .is_none()
    );
    // K256 and K512 share the same partition boundaries; only the inner
    // worker loop width differs, including an odd final 256-value chunk.
    let k256 = clumsy_compute::nn::quantized::ggml::tiled::StreamK::new(2, 768, 5, 256).unwrap();
    let k512 = clumsy_compute::nn::quantized::ggml::tiled::StreamK::new(2, 768, 5, 512).unwrap();
    assert_eq!((k256.chunks, k256.total, k256.workers), (3, 6, 5));
    assert_eq!((k512.chunks, k512.total, k512.workers), (3, 6, 5));
}

#[test]
fn split_q8_keeps_partial_planes_f32_until_the_final_bf16_store() {
    use clumsy_compute::{
        F16,
        encoding::Q8_0,
    };
    use clumsy_kernels_ggml::{
        PackedProduct,
        PackedRecipe,
    };
    let (batch, m, n, k) = (3, 9, 3, 5152);
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[batch, m, k]).unwrap(),
        &DynLayout::strided(&[k, n], &[1, k]).unwrap(),
    )
    .unwrap();
    // 21 chunks, with just one 32-value group in the last chunk.
    // Small contributions from later chunks must survive until the final cast.
    let mut x: Vec<_> = (0..batch * m * k)
        .map(|i| BF16::from_f32(if i % 32 == 0 { 127. } else { 1. }))
        .collect();
    let w: Vec<_> = (0..n * k / 32)
        .map(|i| {
            let mut codes = [0; 32];
            codes[1] = 1;
            Q8_0 {
                codes,
                scale: F16::from_f32(match i % (k / 32) {
                    0 => 256.,
                    79 | 160 => 1.,
                    _ => 0.,
                }),
            }
        })
        .collect();
    let mut out = vec![BF16::from_f32(-1.); batch * m * n + 2];
    // Two workers share the middle tile and each writes a whole tile directly.
    for (recipe, limit) in [
        (
            Some(PackedRecipe::SplitK {
                rows: 128,
                tokens: 32,
                parts: 5,
            }),
            512,
        ),
        (None, 512),
        (None, 2),
    ] {
        out.fill(BF16::from_f32(-1.));
        let a = QuantizedMatmulArgs::new(
            prepared.bind(x.as_ptr(), core::ptr::null(), out[1..].as_mut_ptr()),
            w.as_ptr().cast(),
            0,
        );
        let facts = Gpu {
            max_grid_dim: [limit, 1, 1],
            ..gpu()
        };
        let p = match recipe {
            Some(recipe) => PackedProduct::prepare_recipe(
                QuantizedFormat::Q8_0,
                DType::F32,
                &a,
                prepared.metadata(),
                Some(&facts),
                recipe,
            ),
            None => PackedProduct::prepare(
                QuantizedFormat::Q8_0,
                DType::F32,
                &a,
                prepared.metadata(),
                Some(&facts),
                MmqMode::Auto,
            ),
        }
        .unwrap()
        .unwrap();
        assert!(p.is_split());
        let mut tmp = vec![u128::MAX; p.scratch_bytes.div_ceil(16) + 2];
        for (entry, packet) in p.stages(&a, tmp[1..].as_mut_ptr().cast()) {
            unsafe { entry.dispatch(packet) };
        }
        assert!(out[1..out.len() - 1].iter().all(|v| v.to_f32() == 258.));
        assert_eq!((out[0].to_f32(), out.last().unwrap().to_f32()), (-1., -1.));
        assert_eq!((tmp[0], *tmp.last().unwrap()), (u128::MAX, u128::MAX));
    }

    for &[rows, tokens] in PackedProduct::supported_tiles(QuantizedFormat::Q8_0) {
        let mut recipes = vec![
            PackedRecipe::Mmq { rows, tokens },
            PackedRecipe::SplitK { rows, tokens, parts: 3 },
        ];
        for k_chunk in [128, 256, 512] {
            for workers in [2, 5] {
                recipes.push(PackedRecipe::StreamK {
                    rows,
                    tokens,
                    k_chunk,
                    workers,
                });
            }
        }
        for recipe in recipes {
            let a = QuantizedMatmulArgs::new(
                prepared.bind(x.as_ptr(), core::ptr::null(), out[1..].as_mut_ptr()),
                w.as_ptr().cast(),
                0,
            );
            let p =
                PackedProduct::prepare_recipe(QuantizedFormat::Q8_0, DType::F32, &a, prepared.metadata(), None, recipe)
                    .unwrap()
                    .unwrap();
            let mut tmp = vec![u128::MAX; p.scratch_bytes.div_ceil(16) + 2];
            for sign in [1., -1.] {
                for (i, x) in x.iter_mut().enumerate() {
                    *x = BF16::from_f32(sign * if i % 32 == 0 { 127. } else { 1. });
                }
                out.fill(BF16::from_f32(-1.));
                for (entry, packet) in p.stages(&a, tmp[1..].as_mut_ptr().cast()) {
                    unsafe { entry.dispatch(packet) };
                }
                assert!(
                    out[1..out.len() - 1].iter().all(|v| v.to_f32() == sign * 258.),
                    "{recipe:?}"
                );
                assert_eq!((out[0].to_f32(), out.last().unwrap().to_f32()), (-1., -1.));
                assert_eq!((tmp[0], *tmp.last().unwrap()), (u128::MAX, u128::MAX));
            }
        }
    }
}

#[test]
fn q8_mmq_scales_each_block_across_tile_and_k_tails() {
    use clumsy_compute::{
        F16,
        encoding::Q8_0,
    };
    use clumsy_kernels_ggml::PackedProduct;

    let (m, n, k) = (35, 65, 288);
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[m, k]).unwrap(),
        &DynLayout::strided(&[k, n], &[1, k + 32]).unwrap(),
    )
    .unwrap();
    // A signed 127 in every block makes these dyadic activations exactly representable by D4.
    let lhs: Vec<f32> = (0..m * k)
        .map(|i| {
            let code = if i.is_multiple_of(32) {
                -127
            } else {
                (i * 7 % 39) as i32 - 19
            };
            code as f32 * [0.25, 0.5, 1.0][i / 32 % 3]
        })
        .collect();
    let pitch = k / 32 + 1;
    let w: Vec<_> = (0..1 + pitch * n)
        .map(|b| Q8_0 {
            scale: F16::from_f32([1., -0.5, 0.25][b % 3]),
            codes: core::array::from_fn(|j| ((j * 7 + b * 3) % 53) as i8 - 26),
        })
        .collect();
    let mut out = vec![f32::NAN; m * n + 2];
    let a = QuantizedMatmulArgs::new(
        prepared.bind(lhs.as_ptr(), core::ptr::null(), out[1..].as_mut_ptr()),
        w.as_ptr().cast(),
        32,
    );
    let product = PackedProduct::prepare(
        QuantizedFormat::Q8_0,
        DType::F32,
        &a,
        prepared.metadata(),
        None,
        MmqMode::Auto,
    )
    .unwrap()
    .unwrap();
    assert_eq!(product.multiply.name(), "clumsy_ggml_mmq128_q8_0");
    let mut tmp = vec![0u128; product.scratch_bytes.div_ceil(16)];
    for (entry, packet) in product.stages(&a, tmp.as_mut_ptr().cast()) {
        unsafe { entry.dispatch(packet) }
    }
    assert!(out[0].is_nan() && out[m * n + 1].is_nan());
    let control = out[1..=m * n].to_vec();
    out.fill(f32::NAN);
    let (_, mut packet) = product.stages(&a, tmp.as_mut_ptr().cast()).nth(1).unwrap();
    packet.workgroup_count = (m.div_ceil(32) * n.div_ceil(64)) as u32;
    unsafe { clumsy_kernels_ggml::clumsy_ggml_mmq64_q8_0::TYPED.dispatch(packet) };
    assert_eq!(out[1..=m * n], control);
    assert!(out[0].is_nan() && out[m * n + 1].is_nan());
    for t in 0..m {
        for r in 0..n {
            let oracle: f32 = (0..k)
                .map(|j| {
                    let b = &w[1 + r * pitch + j / 32];
                    lhs[t * k + j] * f32::from(b.codes[j % 32]) * b.scale.to_f32()
                })
                .sum();
            assert_eq!(out[1 + t * n + r], oracle, "token {t}, weight row {r}");
        }
    }
}

#[test]
fn iq4_xs_mmq_matches_decoded_nonlinear_codes_with_exact_d4_activations() {
    use clumsy_compute::{
        F16,
        encoding::{
            Decode,
            IQ4_XS,
        },
        memory::Global,
    };
    use clumsy_kernels_ggml::{
        ProductArgs,
        clumsy_ggml_mmq64_iq4_xs,
        clumsy_ggml_mmq128_iq4_xs,
        clumsy_ggml_pack_d4,
    };
    let (m, n, k) = (35usize, 129usize, 512usize);
    let pitch = 3;
    // Every 32-value group has a max magnitude of 127, so D4 is exact.
    let x: Vec<_> = (0..m * k)
        .map(|j| if j % 32 == 0 { 127.0 } else { ((j * 11 % 49) as i32 - 24) as f32 } * 0.25)
        .collect();
    let w: Vec<_> = (0..1 + n * pitch)
        .map(|b| {
            let mut bytes = core::array::from_fn(|i| (b * 19 + i * 37) as u8);
            bytes[..2].copy_from_slice(&F16::from_f32(0.03125).to_bits().to_le_bytes());
            IQ4_XS { bytes }
        })
        .collect();
    let mut out = vec![f32::NAN; m * n + 2];
    let mut d4 = vec![0u128; (m * (k / 128) * 144).div_ceil(16)];
    let dst = unsafe { out.as_mut_ptr().add(1) };
    let packed = d4.as_mut_ptr();
    let packet = |workgroup_count| ProductArgs {
        lhs: Global::new(x.as_ptr().cast()),
        rhs: Global::new(w.as_ptr().cast()),
        output: Global::new_mut(dst.cast()),
        axes: Global::new(core::ptr::null()),
        packed: Global::new_mut(packed.cast()),
        len: (m * n) as u64,
        m: m as u64,
        n: n as u64,
        k: k as u64,
        lhs_strides: [k as u64, 1],
        rhs_strides: [1, (256 * pitch) as u64],
        batch_rank: 0,
        rhs_offset: 256,
        extent: k as u64,
        workgroup_count,
        workgroup_size: 256,
        shared: 0,
        bf16: 0,
        parts: 1,
    };
    unsafe { clumsy_ggml_pack_d4::TYPED.dispatch(packet((m * (k / 128)).div_ceil(8) as u32)) };
    let mut expected = vec![0.; m * n];
    for r in 0..n {
        let mut decoded = [0f32; 512];
        for b in 0..2 {
            unsafe {
                <IQ4_XS as Decode<f32>>::decode(&Global::new(&w[1 + r * pitch + b]), &Global::new(&()), |i, v| {
                    decoded[b * 256 + i] = v
                });
            }
        }
        for t in 0..m {
            expected[t * n + r] = decoded.iter().zip(&x[t * k..]).map(|(w, x)| w * x).sum();
        }
    }
    for (rows, entry) in [
        (64, clumsy_ggml_mmq64_iq4_xs::TYPED),
        (128, clumsy_ggml_mmq128_iq4_xs::TYPED),
    ] {
        out.fill(f32::NAN);
        unsafe { entry.dispatch(packet((m.div_ceil(32) * n.div_ceil(rows)) as u32)) };
        assert_eq!(&out[1..=m * n], expected.as_slice());
        assert!(out[0].is_nan() && out[m * n + 1].is_nan());
    }
}

#[test]
fn q4_k_mmq_applies_group_scales_and_minima_across_tiles() {
    use clumsy_compute::{
        F16,
        encoding::{
            Decode,
            Q4_K,
        },
        memory::Global,
    };
    use clumsy_kernels_ggml::PackedProduct;
    let (m, n, k) = (35, 65, 512);
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[m, k]).unwrap(),
        &DynLayout::strided(&[k, n], &[1, k + 256]).unwrap(),
    )
    .unwrap();
    let lhs: Vec<_> = (0..m * k)
        .map(|i| {
            let v = if i % 32 == 0 { 127 } else { (i % 29) as i32 - 14 };
            v as f32 * 0.25
        })
        .collect();
    // A valid borrowed block stream need not start on a four-byte boundary.
    #[repr(C, align(4))]
    struct HalfwordAligned {
        prefix: u16,
        weights: [Q4_K; 1 + 3 * 65],
    }
    let backing = HalfwordAligned {
        prefix: 0,
        weights: core::array::from_fn(|b| {
            let mut w = Q4_K {
                bytes: core::array::from_fn(|j| (b * 19 + j * 37) as u8),
            };
            w.bytes[..2].copy_from_slice(&F16::from_f32(0.25).to_bits().to_le_bytes());
            w.bytes[2..4].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
            w
        }),
    };
    let weights = &backing.weights;
    assert_eq!(weights.as_ptr().addr() % 4, 2);
    let mut out = vec![f32::NAN; m * n + 2];
    let a = QuantizedMatmulArgs::new(
        prepared.bind(lhs.as_ptr(), core::ptr::null(), out[1..].as_mut_ptr()),
        weights.as_ptr().cast(),
        256,
    );
    let product = PackedProduct::prepare(
        QuantizedFormat::Q4_K,
        DType::F32,
        &a,
        prepared.metadata(),
        None,
        MmqMode::Auto,
    )
    .unwrap()
    .unwrap();
    let mut tmp = vec![0u128; product.scratch_bytes.div_ceil(16)];
    for ((entry, packet), name) in product
        .stages(&a, tmp.as_mut_ptr().cast())
        .zip(["clumsy_ggml_pack_ds4", "clumsy_ggml_mmq128_q4_k"])
    {
        assert_eq!(entry.name(), name);
        unsafe { entry.dispatch(packet) }
    }
    assert!(out[0].is_nan() && out[m * n + 1].is_nan());
    let control = out[1..=m * n].to_vec();
    out.fill(f32::NAN);
    let (_, mut packet) = product.stages(&a, tmp.as_mut_ptr().cast()).nth(1).unwrap();
    packet.workgroup_count = (m.div_ceil(32) * n.div_ceil(64)) as u32;
    unsafe { clumsy_kernels_ggml::clumsy_ggml_mmq64_q4_k::TYPED.dispatch(packet) };
    assert_eq!(&out[1..=m * n], control.as_slice());
    assert!(out[0].is_nan() && out[m * n + 1].is_nan());
    for r in 0..n {
        let mut decoded = [0.; 512];
        for b in 0..2 {
            unsafe {
                <Q4_K as Decode<f32>>::decode(&Global::new(&weights[1 + 3 * r + b]), &Global::new(&()), |i, v| {
                    decoded[b * 256 + i] = v
                })
            };
        }
        for t in 0..m {
            let expected: f32 = decoded.iter().zip(&lhs[t * k..]).map(|(w, x)| w * x).sum();
            assert_eq!(out[1 + t * n + r], expected, "token {t}, weight row {r}");
        }
    }
}

#[test]
fn q8_0_decode_selects_by_compiled_width_not_processor() {
    use clumsy_kernels_ggml::PackedProduct;
    let prepared = PreparedMatmul::new(
        &DynLayout::contiguous(&[1, 4096]).unwrap(),
        &DynLayout::strided(&[4096, 4096], &[1, 4096]).unwrap(),
    )
    .unwrap();
    let args = QuantizedMatmulArgs::new(
        prepared.bind::<BF16>(core::ptr::null(), core::ptr::null(), core::ptr::null_mut()),
        core::ptr::null(),
        0,
    );
    for (backend, capability, width, packed) in [
        (Backend::Cuda, (8, 6), 32, true),
        (Backend::Cuda, (8, 9), 32, true),
        (Backend::Hip, (0, 0), 32, true),
        (Backend::Hip, (0, 0), 64, false),
        (Backend::Hip, (0, 0), 16, false),
    ] {
        let facts = Gpu {
            backend,
            compute_capability: capability,
            subgroup_size: width,
            ..gpu()
        };
        let route = PackedProduct::prepare(
            QuantizedFormat::Q8_0,
            DType::F32,
            &args,
            prepared.metadata(),
            Some(&facts),
            MmqMode::Disabled,
        )
        .unwrap();
        assert_eq!(
            route.as_ref().map(|p| p.multiply.name()),
            packed.then_some("clumsy_ggml_mmvq_q8_0_1x1")
        );
    }
}
