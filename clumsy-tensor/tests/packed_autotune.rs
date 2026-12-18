//! Native packed-recipe qualification and ordinary Tensor tuning controls.
//! Supply the exact GGML, NN and DATA images through CLUMSY_TEST_KERNEL_IMAGES.
//! Run the ignored tests serially; the process cache modes need separate runs.
#![cfg(all(feature = "ggml", any(feature = "cuda", feature = "hip")))]
use clumsy_compute::{
    BF16,
    DType,
    DynLayout,
    F16,
    Scalar,
    encoding::QuantizedFormat,
    memory::MemoryValue,
};
use clumsy_gpu_driver::{
    GpuBackend,
    Stream,
};
use clumsy_kernels::{
    GGML,
    ModuleRuntime,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        Measurement,
        NativeMeasurement,
        TuningCache,
        TuningOptions,
    },
    ggml::{
        PackedProduct,
        PackedRecipe,
    },
    nn::{
        PreparedMatmul,
        quantized::QuantizedMatmulArgs,
    },
    packed_ggml::PackedInvocation,
};
use clumsy_tensor::Result;
use std::{
    cell::RefCell,
    fmt::Debug,
    rc::Rc,
};
#[path = "../../clumsy-compute/tests/common/ggml_reference.rs"]
mod reference;

const FORMATS: [QuantizedFormat; 13] = [
    QuantizedFormat::Q8_0,
    QuantizedFormat::Q2_K,
    QuantizedFormat::Q4_K,
    QuantizedFormat::Q5_K,
    QuantizedFormat::Q6_K,
    QuantizedFormat::IQ1_M,
    QuantizedFormat::IQ1_S,
    QuantizedFormat::IQ2_XXS,
    QuantizedFormat::IQ2_XS,
    QuantizedFormat::IQ2_S,
    QuantizedFormat::IQ3_XXS,
    QuantizedFormat::IQ3_S,
    QuantizedFormat::IQ4_XS,
];

fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_TEST_KERNEL_IMAGES to the GGML, NN and DATA images under test"))?;
    clumsy_tensor::Image::from_directory(std::path::Path::new(&path))
}

trait Element: Scalar + MemoryValue + Default + Debug + PartialEq {
    fn from_f32(value: f32) -> Self;
}
impl Element for f32 {
    fn from_f32(value: f32) -> Self {
        value
    }
}
impl Element for BF16 {
    fn from_f32(value: f32) -> Self {
        BF16::from_f32(value)
    }
}

struct Fixture<T> {
    format: QuantizedFormat,
    shape: [usize; 3],
    input: Vec<T>,
    weights: Vec<u16>,
    constant_expected: Option<T>,
}
impl<T: Element> Fixture<T> {
    fn new(format: QuantizedFormat, shape: [usize; 3]) -> Self {
        let [m, n, k] = shape;
        assert!(k.is_multiple_of(format.block_values()));
        let cases = reference::cases(include_bytes!("../../clumsy-compute/tests/fixtures/ggml-reference.bin"));
        let cases: Vec<_> = cases.iter().filter(|case| case.format == format).take(2).collect();
        assert_eq!(cases.len(), 2);
        assert!(cases.iter().all(|case| case.values.len() == format.block_values()));
        let blocks = k / format.block_values();
        let mut weights = Vec::new();
        for block in 0..n * blocks {
            let case = cases[(block + block / blocks) % 2];
            weights.extend(case.bytes.as_chunks::<2>().0.iter().copied().map(u16::from_le_bytes));
        }
        // Every activation scale is exactly representable. Codes and signs vary
        // across tokens, channels and K; the independent GGML blocks vary too.
        let input = (0..m * k)
            .map(|i| {
                T::from_f32(if i % 32 == 0 {
                    127.
                } else {
                    ((i * 19 + i / k * 7) % 25) as f32 - 12.
                })
            })
            .collect();
        Self {
            format,
            shape,
            input,
            weights,
            constant_expected: None,
        }
    }

    fn preparation(&self) -> Result<PreparedMatmul> {
        let [m, n, k] = self.shape;
        Ok(PreparedMatmul::new(
            &DynLayout::contiguous(&[m, k])?,
            &DynLayout::strided(&[k, n], &[1, k])?,
        )?)
    }

    fn guard_elements(&self) -> usize {
        16 / core::mem::size_of::<T>()
    }

    fn guarded_output(&self) -> Vec<T> {
        vec![T::from_f32(-313.); self.shape[0] * self.shape[1] + 2 * self.guard_elements()]
    }

    // MMVQ's integer-lane truncation is part of some IQ formats' arithmetic.
    // Its host body is the oracle for that recipe, independent of the old
    // M<8 selection heuristic; matrix recipes use their own packed host body.
    fn oracle(&self, recipe: PackedRecipe) -> Result<Vec<T>> {
        let prepared = self.preparation()?;
        let mut output = self.guarded_output();
        let pad = self.guard_elements();
        let args = QuantizedMatmulArgs::new(
            prepared.bind(self.input.as_ptr(), core::ptr::null(), output[pad..].as_mut_ptr()),
            self.weights.as_ptr().cast(),
            0,
        );
        let product = PackedProduct::prepare_recipe(self.format, DType::F32, &args, prepared.metadata(), None, recipe)?
            .expect("an admitted native recipe must have its CPU packed body");
        assert_eq!(product.recipe(), recipe);
        let mut scratch = vec![u128::MAX; product.scratch_bytes.div_ceil(16) + 2];
        for _ in 0..2 {
            output.fill(T::from_f32(-313.));
            for (entry, packet) in product.stages(&args, scratch[1..].as_mut_ptr().cast()) {
                // SAFETY: the current typed operands, output and aligned scratch
                // satisfy this same recipe's checked allocation bounds.
                unsafe { entry.dispatch(packet) };
            }
            assert_eq!(scratch[0], u128::MAX, "leading scratch guard: {recipe:?}");
            assert_eq!(
                *scratch.last().unwrap(),
                u128::MAX,
                "trailing scratch guard: {recipe:?}"
            );
            self.check_guards(&output, recipe);
            if let Some(expected) = self.constant_expected {
                assert!(
                    output[pad..output.len() - pad].iter().all(|&value| value == expected),
                    "constant oracle: {recipe:?}"
                );
            }
        }
        Ok(output[pad..output.len() - pad].to_vec())
    }

    fn check_guards(&self, output: &[T], recipe: PackedRecipe) {
        let pad = self.guard_elements();
        assert!(
            output[..pad]
                .iter()
                .chain(&output[output.len() - pad..])
                .all(|v| *v == T::from_f32(-313.)),
            "output guard: {:?} {:?} {recipe:?}",
            self.format,
            self.shape
        );
    }

    fn check(&self, output: &[T], expected: &[T], recipe: PackedRecipe) {
        self.check_guards(output, recipe);
        let pad = self.guard_elements();
        assert_eq!(expected.len(), output.len() - 2 * pad);
        for (i, (actual, expected)) in output[pad..output.len() - pad].iter().zip(expected).enumerate() {
            assert_eq!(
                actual,
                expected,
                "{:?} {:?} {:?} {recipe:?} output {i}",
                T::DTYPE,
                self.format,
                self.shape
            );
        }
    }
}

fn partial_bf16_fixture() -> Fixture<BF16> {
    let mut fixture = Fixture::<BF16>::new(QuantizedFormat::Q8_0, [9, 65, 5152]);
    let [m, n, k] = fixture.shape;
    fixture.input = (0..m * k)
        .map(|i| BF16::from_f32(if i % 32 == 0 { 127. } else { 1. }))
        .collect();
    let mut bytes = Vec::new();
    for block in 0..n * k / 32 {
        let scale = match block % (k / 32) {
            0 => 256.,
            79 | 160 => 1.,
            _ => 0.,
        };
        bytes.extend_from_slice(&F16::from_f32(scale).to_bits().to_le_bytes());
        let mut codes = [0; 32];
        codes[1] = 1;
        bytes.extend_from_slice(&codes);
    }
    fixture.weights = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    fixture.constant_expected = Some(BF16::from_f32(258.));
    fixture
}

fn candidates<B: GpuBackend, T: Element>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    fixture: &Fixture<T>,
) -> Result<()> {
    let backend = runtime.gpu().backend;
    let prepared = fixture.preparation()?;
    let input = stream.clone_htod(&fixture.input)?;
    let weights = stream.clone_htod(&fixture.weights)?;
    let guard = fixture.guarded_output();
    let mut output = stream.clone_htod(&guard)?;
    let mut accepted = Vec::new();
    let mut rejected = 0;
    let choices;
    {
        let (ap, _a) = input.device_ptr(stream)?;
        let (bp, _b) = weights.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = QuantizedMatmulArgs::new(
            prepared.bind(
                ap as *const T,
                core::ptr::null(),
                (cp as *mut T).wrapping_add(fixture.guard_elements()),
            ),
            bp as *const u8,
            0,
        );
        let invocation = PackedInvocation::new(runtime, fixture.format, DType::F32, &args, prepared.metadata())?
            .expect("packed fixture admitted");
        choices = PackedRecipe::candidates(runtime, &invocation, TuningLevel::Parameters)?;
    }
    for recipe in choices {
        stream.memcpy_htod(&mut output, &guard)?;
        let expected;
        {
            let (ap, _a) = input.device_ptr(stream)?;
            let (bp, _b) = weights.device_ptr(stream)?;
            let (cp, _c) = output.device_ptr_mut(stream)?;
            let args = QuantizedMatmulArgs::new(
                prepared.bind(
                    ap as *const T,
                    core::ptr::null(),
                    (cp as *mut T).wrapping_add(fixture.guard_elements()),
                ),
                bp as *const u8,
                0,
            );
            let invocation = PackedInvocation::new(runtime, fixture.format, DType::F32, &args, prepared.metadata())?
                .expect("packed fixture admitted");
            let current = recipe.prepare(runtime, &invocation)?;
            if backend == clumsy_compute::launch::Backend::Hip
                && matches!(
                    recipe,
                    PackedRecipe::Mmq { rows: 64, tokens: 16 }
                        | PackedRecipe::SplitK {
                            rows: 64,
                            tokens: 16,
                            ..
                        }
                        | PackedRecipe::StreamK {
                            rows: 64,
                            tokens: 16,
                            ..
                        }
                )
            {
                assert!(
                    current.is_none(),
                    "HIP's 256-thread integer tile requires at least 32 tokens: {recipe:?}"
                );
                rejected += 1;
                continue;
            }
            let Some(mut current) = current else {
                rejected += 1;
                continue;
            };
            expected = fixture.oracle(recipe)?;
            for _ in 0..3 {
                // SAFETY: guards remain held through every complete repeated
                // run, and the buffers outlive stream completion/readback.
                unsafe { recipe.run(runtime, &mut current)? };
            }
        }
        fixture.check(&stream.clone_dtoh(&output)?, &expected, recipe);
        assert!(!accepted.contains(&recipe), "duplicate recipe: {recipe:?}");
        accepted.push(recipe);
        println!(
            "PACKED_CANDIDATE_PASS {:?} {:?} {:?} {recipe:?}",
            fixture.format,
            T::DTYPE,
            fixture.shape
        );
    }
    for family in 0usize..6 {
        assert!(
            accepted.iter().any(|recipe| match recipe {
                PackedRecipe::Mmvq { .. } => family == 0,
                PackedRecipe::Mmq { .. } => family == 1,
                PackedRecipe::SplitK { .. } => family == 2,
                PackedRecipe::StreamK { k_chunk, .. } =>
                    *k_chunk == [128, 256, 512][family.saturating_sub(3)] && family >= 3,
            }),
            "missing packed family {family}: {:?} {:?} {accepted:?}",
            fixture.format,
            fixture.shape
        );
    }
    let tokens: &[u32] = match backend {
        clumsy_compute::launch::Backend::Cuda => &[16, 32],
        clumsy_compute::launch::Backend::Hip => &[32],
    };
    for &tokens in tokens {
        assert!(
            accepted
                .iter()
                .any(|recipe| matches!(recipe, PackedRecipe::Mmq { rows: 64, tokens: t } if *t == tokens)),
            "missing 64x{tokens} matrix entry: {:?}",
            fixture.format
        );
    }
    if backend == clumsy_compute::launch::Backend::Cuda
        && PackedProduct::supported_tiles(fixture.format).contains(&[128, 32])
    {
        assert!(
            accepted.contains(&PackedRecipe::Mmq { rows: 128, tokens: 32 }),
            "missing CUDA 128x32 entry: {:?}",
            fixture.format
        );
    }
    assert_eq!(
        stream.clone_dtoh(&weights)?,
        fixture.weights,
        "encoded weights must remain unchanged"
    );
    println!(
        "PACKED_CASE_PASS {:?} {:?} {:?} accepted={} rejected={rejected}",
        fixture.format,
        T::DTYPE,
        fixture.shape,
        accepted.len()
    );
    Ok(())
}

fn smoke<B: GpuBackend>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>) -> Result<()> {
    candidates(
        runtime,
        stream,
        &Fixture::<f32>::new(QuantizedFormat::Q8_0, [7, 65, 768]),
    )
}
fn all_formats<B: GpuBackend>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>) -> Result<()> {
    for format in FORMATS {
        candidates(runtime, stream, &Fixture::<f32>::new(format, [7, 65, 768]))?;
    }
    Ok(())
}
fn bf16_tails<B: GpuBackend>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>) -> Result<()> {
    for format in [QuantizedFormat::Q8_0, QuantizedFormat::Q4_K, QuantizedFormat::IQ2_S] {
        candidates(runtime, stream, &Fixture::<BF16>::new(format, [33, 129, 1792]))?;
    }
    let fixture = partial_bf16_fixture();
    candidates(runtime, stream, &fixture)
}

fn timing<B: GpuBackend>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    cache: &Rc<RefCell<TuningCache<PackedRecipe>>>,
    format: QuantizedFormat,
    shape: [usize; 3],
) -> Result<()> {
    let fixture = Fixture::<f32>::new(format, shape);
    let prepared = fixture.preparation()?;
    let input = stream.clone_htod(&fixture.input)?;
    let weights = stream.clone_htod(&fixture.weights)?;
    let mut output = stream.clone_htod(&fixture.guarded_output())?;
    let (winner, ordinary, times);
    {
        let (ap, _a) = input.device_ptr(stream)?;
        let (bp, _b) = weights.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = QuantizedMatmulArgs::new(
            prepared.bind(
                ap as *const f32,
                core::ptr::null(),
                (cp as *mut f32).wrapping_add(fixture.guard_elements()),
            ),
            bp as *const u8,
            0,
        );
        let invocation = PackedInvocation::new(runtime, format, DType::F32, &args, prepared.metadata())?
            .expect("timing fixture admitted");
        let key = PackedRecipe::key(&invocation);
        cache.borrow_mut().clear();
        // The same shared tuner used by Tensor selects the recipe. The event
        // comparison below measures each complete prepared invocation, including
        // packing, compute and any final reduction. Live scratch is overwritten.
        #[cfg(feature = "fastrace")]
        let before = clumsy_kernels::profiling::discovery_counters();
        winner = unsafe { runtime.execute_tuned(cache, &invocation, TuningOptions::new(TuningLevel::Parameters))? };
        #[cfg(feature = "fastrace")]
        {
            let after = clumsy_kernels::profiling::discovery_counters();
            println!(
                "PACKED_SEARCH {format:?} {shape:?} timers={} measurements={}",
                after.tuning_timers - before.tuning_timers,
                after.tuning_measurements - before.tuning_measurements
            );
        }
        assert_eq!(
            cache.borrow().get(&key).unwrap().searched_level,
            TuningLevel::Parameters
        );
        let (default, mut baseline) = PackedRecipe::heuristic(runtime, &invocation)?;
        ordinary = default;
        let mut tuned = winner
            .prepare(runtime, &invocation)?
            .expect("selected recipe remains eligible");
        let mut measurement = NativeMeasurement::new(Rc::clone(stream));
        let mut samples = [[0f32; 3]; 2];
        unsafe {
            for _ in 0..2 {
                ordinary.run(runtime, &mut baseline)?;
                winner.run(runtime, &mut tuned)?;
            }
            for round in 0..3 {
                for arm in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                    samples[arm][round] = if arm == 0 {
                        measurement.measure(runtime, &ordinary, &mut baseline, 16)?
                    } else {
                        measurement.measure(runtime, &winner, &mut tuned, 16)?
                    };
                }
            }
            winner.run(runtime, &mut tuned)?;
        }
        for arm in &mut samples {
            arm.sort_by(f32::total_cmp);
        }
        times = [samples[0][1], samples[1][1]];
    }
    fixture.check(&stream.clone_dtoh(&output)?, &fixture.oracle(winner)?, winner);
    {
        let (ap, _a) = input.device_ptr(stream)?;
        let (bp, _b) = weights.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = QuantizedMatmulArgs::new(
            prepared.bind(
                ap as *const f32,
                core::ptr::null(),
                (cp as *mut f32).wrapping_add(fixture.guard_elements()),
            ),
            bp as *const u8,
            0,
        );
        let invocation = PackedInvocation::new(runtime, format, DType::F32, &args, prepared.metadata())?
            .expect("timing fixture admitted");
        let mut current = ordinary
            .prepare(runtime, &invocation)?
            .expect("ordinary recipe remains eligible");
        // SAFETY: current guards and owners cover this fresh ordinary binding.
        unsafe { ordinary.run(runtime, &mut current)? };
    }
    fixture.check(&stream.clone_dtoh(&output)?, &fixture.oracle(ordinary)?, ordinary);
    assert!(times.iter().all(|time| time.is_finite() && *time > 0.));
    println!(
        "PACKED_TIMING {format:?} {shape:?} ordinary={ordinary:?} winner={winner:?} resident_ms={times:?} speedup={:.4} includes=pack+compute+reduce",
        times[0] / times[1]
    );
    Ok(())
}

macro_rules! native_tests {
    ($feature:literal, $device:ty, $smoke:ident, $formats:ident, $tails:ident, $timing:ident) => {
        #[cfg(feature = $feature)]
        #[test]
        #[ignore = "requires the exact native GGML images in CLUMSY_TEST_KERNEL_IMAGES"]
        fn $smoke() -> Result<()> {
            let device = <$device>::with_images(0, images()?)?;
            device.with_module(&GGML, |rt| smoke(rt, device.stream()))?;
            device.context().check_err()?;
            Ok(())
        }
        #[cfg(feature = $feature)]
        #[test]
        #[ignore = "requires the exact native GGML images in CLUMSY_TEST_KERNEL_IMAGES"]
        fn $formats() -> Result<()> {
            let device = <$device>::with_images(0, images()?)?;
            device.with_module(&GGML, |rt| all_formats(rt, device.stream()))?;
            device.context().check_err()?;
            Ok(())
        }
        #[cfg(feature = $feature)]
        #[test]
        #[ignore = "requires the exact native GGML images in CLUMSY_TEST_KERNEL_IMAGES"]
        fn $tails() -> Result<()> {
            let device = <$device>::with_images(0, images()?)?;
            device.with_module(&GGML, |rt| bf16_tails(rt, device.stream()))?;
            device.context().check_err()?;
            Ok(())
        }
        #[cfg(feature = $feature)]
        #[test]
        #[ignore = "requires qualified GGML images and exclusive native timing"]
        fn $timing() -> Result<()> {
            anyhow::ensure!(
                std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
                "unset the disk cache for a fresh measured comparison"
            );
            let device = <$device>::with_images(0, images()?)?;
            let cache = device.module_tuning(&GGML)?.cache::<PackedRecipe>();
            for (format, shape) in [
                (QuantizedFormat::Q8_0, [1, 1024, 4096]),
                (QuantizedFormat::Q8_0, [7, 1024, 4096]),
                (QuantizedFormat::Q8_0, [32, 1024, 5120]),
                (QuantizedFormat::Q8_0, [64, 1024, 4096]),
                (QuantizedFormat::Q4_K, [17, 3072, 4096]),
                (QuantizedFormat::Q4_K, [32, 1024, 5120]),
                (QuantizedFormat::IQ2_S, [32, 1024, 5120]),
            ] {
                device.with_module(&GGML, |rt| timing(rt, device.stream(), &cache, format, shape))?;
            }
            device.context().check_err()?;
            Ok(())
        }
    };
}
native_tests!(
    "cuda",
    clumsy_tensor::CudaDevice,
    cuda_candidate_smoke,
    cuda_all_formats,
    cuda_bf16_tails,
    cuda_timing
);
native_tests!(
    "hip",
    clumsy_tensor::HipDevice,
    hip_candidate_smoke,
    hip_all_formats,
    hip_bf16_tails,
    hip_timing
);

// These checks require the counters, so a build without fastrace cannot report
// a vacuous pass for bypass, capture or cross-process zero-measurement reuse.
#[cfg(feature = "fastrace")]
mod controls {
    use super::*;
    use clumsy_kernels::packed_ggml::PackedKey;
    use clumsy_tensor::{
        Device,
        NativeGraphCapture,
        Tensor,
        do_tuning,
        without_tuning,
    };

    const N: usize = 65;
    const K: usize = 768;
    const M: usize = 7;

    fn key(m: usize) -> PackedKey {
        format_key(QuantizedFormat::Q8_0, m)
    }

    fn format_key(format: QuantizedFormat, m: usize) -> PackedKey {
        PackedKey {
            format: format.name().to_owned(),
            reconstruction: DType::F32,
            dtype: DType::F32,
            len: (m * N) as u64,
            m: m as u64,
            n: N as u64,
            k: K as u64,
            lhs_strides: [K as u64, 1],
            rhs_strides: [1, K as u64],
            batch_rank: 0,
            rhs_offset: 0,
            axes: Box::default(),
            alignment: [0; 3],
        }
    }

    fn cache(device: &Device) -> Result<Rc<RefCell<TuningCache<PackedRecipe>>>> {
        Ok(match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => device.module_tuning(&GGML)?,
            #[cfg(feature = "hip")]
            Device::Hip(device) => device.module_tuning(&GGML)?,
            _ => unreachable!(),
        }
        .cache::<PackedRecipe>())
    }

    fn counts() -> [u64; 10] {
        let c = clumsy_kernels::profiling::discovery_counters();
        [
            c.tuning_module_lookups,
            c.tuning_family_lookups,
            c.tuning_keys,
            c.tuning_candidates,
            c.tuning_fingerprints,
            c.tuning_disk_setups,
            c.tuning_disk_reads,
            c.tuning_disk_writes,
            c.tuning_timers,
            c.tuning_measurements,
        ]
    }

    fn no_measurements(before: [u64; 10]) {
        assert_eq!(
            &counts()[8..],
            &before[8..],
            "no timer creation or candidate measurement"
        );
    }

    async fn inputs(device: &Device, m: usize, scale: f32) -> Result<(Tensor, Tensor)> {
        format_inputs(device, QuantizedFormat::Q8_0, m, scale).await
    }

    async fn format_inputs(device: &Device, format: QuantizedFormat, m: usize, scale: f32) -> Result<(Tensor, Tensor)> {
        let x = Tensor::from_slice_on(&vec![127. * scale; m * K], &[m, K], device).await?;
        // Both physical formats encode exactly 0.5 for every weight. Control
        // scales must also survive the matrix pack's reciprocal round trip;
        // integral scales alone do not guarantee exact reconstruction.
        let mut block = vec![0u8; format.block_bytes()];
        match format {
            QuantizedFormat::Q8_0 => {
                block[..2].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
                block[2..].fill(1);
            }
            QuantizedFormat::Q2_K => {
                block[..16].fill(1);
                block[16..80].fill(0x55);
                block[80..82].copy_from_slice(&F16::from_f32(0.5).to_bits().to_le_bytes());
            }
            _ => unreachable!(),
        }
        let mut raw = Vec::new();
        for _ in 0..N * K / format.block_values() {
            raw.extend_from_slice(&block);
        }
        let w = clumsy_tensor::quantized::from_encoded_format(format, &raw, device)
            .await?
            .reshape(&[N, K])?
            .with_dequant_dtype(DType::F32)?;
        Ok((x, w.permute(&[1, 0])?))
    }

    async fn check_output(step: &str, output: Tensor, scale: f32) -> Result<()> {
        let output = output.to_device(&Device::Cpu).await?;
        let expected = 127. * scale * 0.5 * K as f32;
        for (index, &actual) in output.as_slice::<f32>()?.iter().enumerate() {
            assert_eq!(
                actual, expected,
                "packed output step={step} index={index} actual={actual:?} expected={expected:?} scale={scale:?}"
            );
        }
        Ok(())
    }

    #[expect(
        clippy::await_holding_refcell_ref,
        reason = "the held bucket proves bypass never enters enabled tuning state"
    )]
    async fn scoped(device: Device, reload: Device) -> Result<()> {
        anyhow::ensure!(
            std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
            "unset disk caching to prove a cold miss and effort upgrade"
        );
        let (a, b) = inputs(&device, M, 1.).await?;
        let cold = counts();
        let first = without_tuning(|| a.matmul(&b, None)).await?;
        let mut frame = NativeGraphCapture::record(&device)?;
        drop(without_tuning(|| a.matmul(&b, None)).await?);
        // SAFETY: the exclusive stream repeats the recorded operation; both
        // initialized inputs outlive graph replay and provisional outputs.
        unsafe { frame.begin_capture()? };
        let captured = without_tuning(|| a.matmul(&b, None)).await;
        let graph = frame.finish();
        let captured = captured?;
        let mut graph = graph?;
        unsafe { graph.launch()? };
        assert_eq!(counts(), cold, "cold bypass must not enroll any tuning state");
        check_output("Q8_0 cold bypass", first, 1.).await?;
        check_output("Q8_0 captured bypass", captured, 1.).await?;
        drop(graph);

        let choices = cache(&device)?;
        choices.borrow_mut().clear();
        let heuristic = counts();
        check_output(
            "Q8_0 cold effort0",
            do_tuning(TuningLevel::Heuristic, || a.matmul(&b, None)).await?,
            1.,
        )
        .await?;
        no_measurements(heuristic);
        assert_eq!(
            choices.borrow().get(&key(M)).unwrap().searched_level,
            TuningLevel::Heuristic
        );
        let enrolled = counts();
        for effort in [TuningLevel::Plans, TuningLevel::Parameters] {
            let before = counts();
            check_output(
                &format!("Q8_0 effort upgrade {effort:?}"),
                do_tuning(effort, || a.matmul(&b, None)).await?,
                1.,
            )
            .await?;
            assert_eq!(choices.borrow().get(&key(M)).unwrap().searched_level, effort);
            assert!(counts()[9] > before[9], "effort upgrade must perform measured search");
            assert_eq!(
                &counts()[..2],
                &enrolled[..2],
                "the device retains its typed family bucket"
            );
        }
        let tuned = *choices.borrow().get(&key(M)).unwrap();
        let (changed, weights) = inputs(&device, M, 3.).await?;
        let before = counts();
        check_output(
            "Q8_0 rebound effort0",
            do_tuning(TuningLevel::Heuristic, || changed.matmul(&weights, None)).await?,
            3.,
        )
        .await?;
        no_measurements(before);
        assert_eq!(choices.borrow().get(&key(M)), Some(&tuned));

        let held = choices.borrow_mut();
        let before = counts();
        let output = do_tuning(TuningLevel::Parameters, || {
            without_tuning(|| changed.matmul(&weights, None))
        })
        .await?;
        assert_eq!(counts(), before, "warm bypass must not touch the held tuning bucket");
        assert_eq!(held.get(&key(M)), Some(&tuned));
        drop(held);
        check_output("Q8_0 warm bypass", output, 3.).await?;

        let reloaded = cache(&reload)?;
        assert_eq!(reloaded.borrow().get(&key(M)), Some(&tuned));
        let (a, b) = inputs(&reload, M, 5.).await?;
        let before = counts();
        check_output(
            "Q8_0 new owner effort0",
            do_tuning(TuningLevel::Heuristic, || a.matmul(&b, None)).await?,
            5.,
        )
        .await?;
        no_measurements(before);

        for rows in [M, M + 1] {
            let (a, b) = inputs(&reload, rows, 8.).await?;
            let cached = reloaded.borrow().get(&key(rows)).copied();
            println!("PACKED_PRE_CAPTURE rows={rows} cached={cached:?}");
            let before = counts();
            let eager = do_tuning(TuningLevel::Heuristic, || a.matmul(&b, None)).await?;
            no_measurements(before);
            if let Some(record) = cached {
                assert_eq!(reloaded.borrow().get(&key(rows)), Some(&record));
            }
            check_output("Q8_0 pre-capture same recipe", eager, 8.).await?;
            let mut frame = NativeGraphCapture::record(&reload)?;
            let before = counts();
            drop(do_tuning(TuningLevel::Parameters, || a.matmul(&b, None)).await?);
            if rows != M {
                reloaded.borrow_mut().clear();
            }
            unsafe { frame.begin_capture()? };
            let output = do_tuning(TuningLevel::Parameters, || a.matmul(&b, None)).await;
            let graph = frame.finish();
            let output = output?;
            let mut graph = graph?;
            unsafe { graph.launch()? };
            no_measurements(before);
            check_output(
                if rows == M {
                    "Q8_0 capture hit"
                } else {
                    "Q8_0 capture miss"
                },
                output,
                8.,
            )
            .await?;
            let record = *reloaded.borrow().get(&key(rows)).unwrap();
            if rows == M {
                assert_eq!(record, tuned);
            } else {
                assert_eq!(record.searched_level, TuningLevel::Heuristic);
            }
        }

        // Q2_K's old F32 heuristic cannot cover seven tokens with its four-
        // column MMVQ entry. A cold effort-zero call keeps the decoded
        // fallback, while an existing measured packed recipe is still reusable.
        let format = QuantizedFormat::Q2_K;
        let shape = format_key(format, M);
        let (a, b) = format_inputs(&device, format, M, 1.).await?;
        let before = counts();
        check_output(
            "Q2_K cold effort0 fallback",
            do_tuning(TuningLevel::Heuristic, || a.matmul(&b, None)).await?,
            1.,
        )
        .await?;
        no_measurements(before);
        assert!(
            choices.borrow().get(&shape).is_none(),
            "decoded fallback is not a packed recipe"
        );
        let before = counts();
        check_output(
            "Q2_K effort2 upgrade",
            do_tuning(TuningLevel::Parameters, || a.matmul(&b, None)).await?,
            1.,
        )
        .await?;
        assert!(counts()[9] > before[9]);
        let q2_tuned = *choices.borrow().get(&shape).unwrap();
        assert_eq!(q2_tuned.searched_level, TuningLevel::Parameters);
        let (a, b) = format_inputs(&reload, format, M, 5.).await?;
        let before = counts();
        check_output(
            "Q2_K new owner effort0",
            do_tuning(TuningLevel::Heuristic, || a.matmul(&b, None)).await?,
            5.,
        )
        .await?;
        no_measurements(before);
        assert_eq!(reloaded.borrow().get(&shape), Some(&q2_tuned));
        let before = counts();
        check_output("Q2_K bypass fallback", without_tuning(|| a.matmul(&b, None)).await?, 5.).await?;
        assert_eq!(
            counts(),
            before,
            "Q2_K bypass must preserve decoded fallback without entering the cache"
        );
        println!("PACKED_SCOPES_PASS tuned={tuned:?} counters={:?}", counts());
        println!("PACKED_FALLBACK_REUSE_PASS format={format:?} record={q2_tuned:?}");
        Ok(())
    }

    // Run in separate processes using one task-owned cache directory:
    // search/effort2, reuse/effort0, then stale/effort0 after changing the saved
    // key in the existing JSON record. The shared tuner owns all persistence.
    async fn persistent(device: Device) -> Result<()> {
        anyhow::ensure!(
            std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_some(),
            "set an isolated CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR"
        );
        let mode = std::env::var("CLUMSY_PACKED_CACHE_MODE")?;
        let level = TuningLevel::from_env()?.expect("set explicit tuning effort 2 for search or 0 for reuse/stale");
        match mode.as_str() {
            "search" => {
                assert_eq!(level, TuningLevel::Parameters);
            }
            "reuse" | "stale" => {
                assert_eq!(level, TuningLevel::Heuristic);
            }
            _ => anyhow::bail!("CLUMSY_PACKED_CACHE_MODE must be search, reuse or stale"),
        }
        let scale = if mode == "search" { 1. } else { 3. };
        for format in [QuantizedFormat::Q8_0, QuantizedFormat::Q2_K] {
            let (a, b) = format_inputs(&device, format, M, scale).await?;
            let before = counts();
            let output = do_tuning(level, || a.matmul(&b, None)).await?;
            let after = counts();
            if mode == "search" {
                assert!(
                    after[8] > before[8] && after[9] > before[9],
                    "fresh search must create timing events and measure candidates"
                );
                assert!(after[7] > before[7], "the winner must be offered to shared persistence");
            } else {
                no_measurements(before);
                assert!(after[6] > before[6], "a new process must consult persisted records");
            }
            check_output(&format!("persistent {mode} {format:?}"), output, scale).await?;
            let record = cache(&device)?.borrow().get(&format_key(format, M)).copied();
            if mode == "stale" && format == QuantizedFormat::Q2_K {
                assert!(
                    record.is_none(),
                    "rejected stale Q2_K record must reach the decoded fallback"
                );
            } else {
                let expected = if mode == "stale" {
                    TuningLevel::Heuristic
                } else {
                    TuningLevel::Parameters
                };
                assert_eq!(record.unwrap().searched_level, expected);
            }
            let delta: [u64; 10] = core::array::from_fn(|i| after[i] - before[i]);
            println!(
                "PACKED_CACHE_PASS mode={mode} format={format:?} requested={level:?} record={} counters={delta:?}",
                serde_json::to_string(&record)?
            );
        }
        Ok(())
    }

    macro_rules! control_tests {
        ($feature:literal, $constructor:ident, $scoped:ident, $persistent:ident) => {
            #[cfg(feature = $feature)]
            #[clumsy_compute_macros::test]
            #[ignore = "requires GGML/NN/DATA images and no persistent cache"]
            async fn $scoped() -> Result<()> {
                scoped(
                    Device::$constructor(0, images()?)?,
                    Device::$constructor(0, images()?)?,
                )
                .await
            }
            #[cfg(feature = $feature)]
            #[clumsy_compute_macros::test]
            #[ignore = "requires exact images, an isolated cache, explicit effort and CLUMSY_PACKED_CACHE_MODE"]
            async fn $persistent() -> Result<()> {
                persistent(Device::$constructor(0, images()?)?).await
            }
        };
    }
    control_tests!(
        "cuda",
        cuda_with_images,
        cuda_scoped_tuning_and_capture,
        cuda_persistent_winner
    );
    control_tests!(
        "hip",
        hip_with_images,
        hip_scoped_tuning_and_capture,
        hip_persistent_winner
    );
}
