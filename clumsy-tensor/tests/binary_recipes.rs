//! Force native binary recipes on exact supplied BINARY images, then compare
//! resident ordinary/selected execution with the same measurement adapter.
//! Run ignored tests serially with CLUMSY_TEST_KERNEL_IMAGES set to the image
//! directory. Correctness needs Add F32/F16/BF16/F64 and Less F32/U8 exports.
#![cfg(any(feature = "cuda", feature = "hip"))]

use clumsy_compute::{
    BF16,
    DynLayout,
    F16,
    Scalar,
    memory::{
        Memory,
        MemoryValue,
    },
    ops::{
        Add,
        Less,
        OperationConfig,
    },
};
use clumsy_gpu_driver::{
    GpuBackend,
    Stream,
};
use clumsy_kernels::{
    BINARY,
    ModuleRuntime,
    TuningLevel,
    autotune::{
        AutotunableImpl,
        Measurement,
        NativeMeasurement,
        TuningCache,
        TuningOptions,
    },
    binary::{
        BinaryArgs,
        BinaryEntry,
        BinaryKernel,
        BinaryRecipe,
        Prepared,
    },
    binary_tuning::{
        BinaryImpl,
        BinaryInvocation,
    },
};
use clumsy_tensor::Result;
use std::{
    cell::RefCell,
    fmt::Debug,
    rc::Rc,
};

fn images() -> Result<Vec<clumsy_tensor::Image>> {
    let path = std::env::var_os("CLUMSY_TEST_KERNEL_IMAGES")
        .ok_or_else(|| anyhow::anyhow!("set CLUMSY_TEST_KERNEL_IMAGES to the exact BINARY images under test"))?;
    let images = clumsy_tensor::Image::from_directory(std::path::Path::new(&path))?;
    anyhow::ensure!(
        images.iter().any(|image| image.module().as_ref() == BINARY.name()),
        "CLUMSY_TEST_KERNEL_IMAGES must contain a BINARY image"
    );
    Ok(images)
}

trait Element: Scalar + MemoryValue + Default + Debug + PartialEq {
    fn from_u32(value: u32) -> Self;
}
impl Element for f32 {
    fn from_u32(value: u32) -> Self {
        value as Self
    }
}
impl Element for f64 {
    fn from_u32(value: u32) -> Self {
        value as Self
    }
}
impl Element for F16 {
    fn from_u32(value: u32) -> Self {
        Self::from_f32(value as f32)
    }
}
impl Element for BF16 {
    fn from_u32(value: u32) -> Self {
        Self::from_f32(value as f32)
    }
}
impl Element for u8 {
    fn from_u32(value: u32) -> Self {
        value as Self
    }
}

struct Case {
    name: &'static str,
    lhs: DynLayout,
    rhs: DynLayout,
    offsets: [usize; 3],
    role: BinaryEntry,
    packet: bool,
}
impl Case {
    fn dense(name: &'static str, len: usize, offsets: [usize; 3], packet: bool) -> Result<Self> {
        let layout = DynLayout::contiguous(&[len])?;
        Ok(Self {
            name,
            lhs: layout.clone(),
            rhs: layout,
            offsets,
            role: BinaryEntry::Contiguous,
            packet,
        })
    }
    fn scalar(name: &'static str, len: usize) -> Result<Self> {
        Ok(Self {
            name,
            lhs: DynLayout::contiguous(&[len])?,
            rhs: DynLayout::contiguous(&[] as &[usize])?,
            // Scalar broadcasts need natural scalar alignment, not packet alignment.
            offsets: [0, 1, 0],
            role: BinaryEntry::InlineStrided,
            packet: true,
        })
    }
    fn transpose(name: &'static str, rows: usize, columns: usize) -> Result<Self> {
        Ok(Self {
            name,
            lhs: DynLayout::strided(&[rows, columns], &[1, rows])?,
            rhs: DynLayout::contiguous(&[rows, columns])?,
            offsets: [0; 3],
            role: BinaryEntry::InlineStrided,
            packet: false,
        })
    }
    fn stride2(name: &'static str, len: usize) -> Result<Self> {
        let layout = DynLayout::strided(&[len], &[2])?;
        Ok(Self {
            name,
            lhs: layout.clone(),
            rhs: layout,
            offsets: [0; 3],
            role: BinaryEntry::InlineStrided,
            packet: false,
        })
    }
}

fn cases() -> Result<Vec<Case>> {
    let wide = DynLayout::strided(&[2; 7], &[1, 3, 9, 27, 81, 243, 729])?;
    Ok(vec![
        Case::dense("contiguous_tail_4099", 4099, [0; 3], true)?,
        Case::dense("misaligned_tail_1031", 1031, [1; 3], false)?,
        Case {
            name: "row_broadcast_65x68",
            lhs: DynLayout::contiguous(&[65usize, 68])?,
            rhs: DynLayout::contiguous(&[68usize])?,
            offsets: [0; 3],
            role: BinaryEntry::InlineStrided,
            packet: true,
        },
        Case::scalar("scalar_broadcast_4099", 4099)?,
        Case::transpose("transpose_65x67", 65, 67)?,
        Case::stride2("stride2_1031", 1031)?,
        Case {
            name: "external_rank7",
            lhs: wide.clone(),
            rhs: wide,
            offsets: [0; 3],
            role: BinaryEntry::Strided,
            packet: false,
        },
    ])
}

struct Fixture<T> {
    case: Case,
    prepared: Prepared,
    lhs: Vec<T>,
    rhs: Vec<T>,
}
impl<T: Element> Fixture<T> {
    fn new(case: Case) -> Result<Self> {
        let pad = 16 / size_of::<T>();
        let prepared = clumsy_kernels::binary::prepare(&case.lhs, &case.rhs)?;
        // Small integers and their sums are exact in every tested floating type.
        // Both operands vary, including stride holes and surrounding storage.
        let lhs = (0..pad + case.offsets[0] + case.lhs.span_elements() + pad)
            .map(|i| T::from_u32(((i * 17 + 3) % 31) as u32))
            .collect();
        let rhs = (0..pad + case.offsets[1] + case.rhs.span_elements() + pad)
            .map(|i| T::from_u32(((i * 11 + 7) % 29) as u32))
            .collect();
        Ok(Self {
            case,
            prepared,
            lhs,
            rhs,
        })
    }
    fn len(&self) -> usize {
        self.prepared.output_layout().numel()
    }
    fn output_origin<U>(&self) -> usize {
        16 / size_of::<U>() + self.case.offsets[2]
    }
    fn guarded_output<U: Element>(&self) -> Vec<U> {
        vec![U::from_u32(173); self.output_origin::<U>() + self.len() + 16 / size_of::<U>()]
    }
    fn bind<Op: BinaryKernel<T>>(
        &self,
        operation: Op,
        lhs: *const T,
        rhs: *const T,
        output: *mut Op::Output,
        metadata: *const u8,
    ) -> BinaryArgs<T, Op::Output, Op> {
        self.prepared
            .bind(
                lhs.wrapping_add(16 / size_of::<T>() + self.case.offsets[0]),
                rhs.wrapping_add(16 / size_of::<T>() + self.case.offsets[1]),
                output.wrapping_add(self.output_origin::<Op::Output>()),
            )
            .with_metadata(metadata)
            .with_parameter(operation)
    }
    fn oracle<Op: BinaryKernel<T>>(&self, operation: Op) -> Vec<Op::Output>
    where
        Op::Output: Element,
    {
        let mut output = self.guarded_output();
        let args = self.bind(
            operation,
            self.lhs.as_ptr(),
            self.rhs.as_ptr(),
            output.as_mut_ptr(),
            self.prepared.metadata().as_ptr(),
        );
        assert_eq!(args.entry(), self.case.role);
        // SAFETY: Prepared validates both layouts; the host allocations include
        // each logical origin, complete strided spans and disjoint guarded output.
        unsafe { args.kernel().dispatch(args) };
        let origin = self.output_origin::<Op::Output>();
        assert!(
            output[..origin]
                .iter()
                .chain(&output[origin + self.len()..])
                .all(|value| *value == Op::Output::from_u32(173)),
            "{} CPU oracle changed an output guard",
            self.case.name
        );
        output
    }
    fn accepts<U: Element>(&self, recipe: BinaryRecipe) -> bool {
        match recipe {
            BinaryRecipe::Heuristic => true,
            BinaryRecipe::Scalar128x4
            | BinaryRecipe::Scalar256x4
            | BinaryRecipe::Scalar256x16
            | BinaryRecipe::Scalar256x32
            | BinaryRecipe::Scalar512x4 => self.case.role != BinaryEntry::InlineStrided,
            BinaryRecipe::InlineGridStride1 | BinaryRecipe::InlineGridStride2 => {
                self.case.role == BinaryEntry::InlineStrided
            }
            BinaryRecipe::Packet128 => self.case.packet && size_of::<T>() == size_of::<U>(),
        }
    }
}

fn check_values<T: Element>(case: &str, what: &str, actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len(), "{case} {what}: length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual, expected, "{case} {what} {:?} at {index}", T::DTYPE);
    }
}

fn forced<B, T, Op>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>, case: Case, operation: Op) -> Result<()>
where
    B: GpuBackend,
    T: Element,
    Op: BinaryKernel<T> + OperationConfig,
    Op::Output: Element,
{
    let fixture = Fixture::<T>::new(case)?;
    let expected = fixture.oracle(operation);
    let guard = fixture.guarded_output::<Op::Output>();
    let lhs = stream.clone_htod(&fixture.lhs)?;
    let rhs = stream.clone_htod(&fixture.rhs)?;
    let metadata = stream.clone_htod(fixture.prepared.metadata())?;
    let mut output = stream.clone_htod(&guard)?;
    let mut accepted = 0;
    let mut rejected = 0;
    // Deliberately bypass candidates(): every explicit recipe must either run
    // correctly or reject the known incompatible role/proof before submission.
    for recipe in BinaryRecipe::PARAMETERS {
        stream.memcpy_htod(&mut output, &guard)?;
        let should_run = fixture.accepts::<Op::Output>(recipe);
        {
            let (ap, _a) = lhs.device_ptr(stream)?;
            let (bp, _b) = rhs.device_ptr(stream)?;
            let (mp, _m) = metadata.device_ptr(stream)?;
            let (cp, _c) = output.device_ptr_mut(stream)?;
            let args = fixture.bind(
                operation,
                ap as *const T,
                bp as *const T,
                cp as *mut Op::Output,
                mp as *const u8,
            );
            assert_eq!(args.entry(), fixture.case.role);
            let alignment = [
                args.lhs.as_ptr().addr() & 15,
                args.rhs.as_ptr().addr() & 15,
                args.output.as_ptr().addr() & 15,
            ];
            let work = fixture.prepared.work_for::<T, T, Op::Output>()?;
            let invocation = BinaryInvocation::new(args, work, fixture.prepared.traversal())?;
            let choice = BinaryImpl::<T, Op>::new(recipe);
            let current = choice.prepare(runtime, &invocation)?;
            assert_eq!(
                current.is_some(),
                should_run,
                "{} {:?}->{:?} {recipe:?} alignment={alignment:?}: admission",
                fixture.case.name,
                T::DTYPE,
                <Op::Output as Scalar>::DTYPE
            );
            if let Some(mut current) = current {
                println!(
                    "BINARY_RECIPE {:?} {:?}->{:?} case={} recipe={recipe:?} entry={} launch={:?} alignment={alignment:?}",
                    runtime.gpu().backend,
                    T::DTYPE,
                    <Op::Output as Scalar>::DTYPE,
                    fixture.case.name,
                    current.entry_name(),
                    current.plan()
                );
                for _ in 0..3 {
                    // SAFETY: all current access guards are held through every
                    // repeated launch; immutable inputs/metadata and exclusive
                    // output remain allocated through readback completion.
                    unsafe { choice.run(runtime, &mut current)? };
                }
                accepted += 1;
            } else {
                rejected += 1;
                println!(
                    "BINARY_RECIPE_REJECT {:?} {:?}->{:?} case={} recipe={recipe:?}",
                    runtime.gpu().backend,
                    T::DTYPE,
                    <Op::Output as Scalar>::DTYPE,
                    fixture.case.name
                );
            }
        }
        check_values(
            fixture.case.name,
            &format!("{recipe:?} guarded output"),
            &stream.clone_dtoh(&output)?,
            if should_run { &expected } else { &guard },
        );
    }
    assert!(
        accepted > 0 && rejected > 0,
        "forced cases must exercise admission and rejection"
    );
    check_values(
        fixture.case.name,
        "preserved lhs",
        &stream.clone_dtoh(&lhs)?,
        &fixture.lhs,
    );
    check_values(
        fixture.case.name,
        "preserved rhs",
        &stream.clone_dtoh(&rhs)?,
        &fixture.rhs,
    );
    check_values(
        fixture.case.name,
        "preserved metadata",
        &stream.clone_dtoh(&metadata)?,
        fixture.prepared.metadata(),
    );
    println!(
        "BINARY_CASE_PASS {:?} {:?}->{:?} case={} accepted={accepted} rejected={rejected}",
        runtime.gpu().backend,
        T::DTYPE,
        <Op::Output as Scalar>::DTYPE,
        fixture.case.name
    );
    Ok(())
}

fn correctness<B: GpuBackend>(runtime: &mut ModuleRuntime<'_>, stream: &Rc<Stream<B>>) -> Result<()> {
    for case in cases()? {
        forced::<B, f32, Add>(runtime, stream, case, Add)?;
    }
    forced::<B, F16, Add>(runtime, stream, Case::dense("f16_tail_4099", 4099, [0; 3], true)?, Add)?;
    forced::<B, BF16, Add>(runtime, stream, Case::dense("bf16_tail_4099", 4099, [0; 3], true)?, Add)?;
    forced::<B, f64, Add>(runtime, stream, Case::dense("f64_tail_4099", 4099, [0; 3], true)?, Add)?;
    forced::<B, f32, Less>(
        runtime,
        stream,
        Case::dense("less_f32_to_u8", 4099, [0; 3], true)?,
        Less,
    )?;
    forced::<B, u8, Less>(runtime, stream, Case::dense("less_u8_to_u8", 4099, [0; 3], true)?, Less)?;
    Ok(())
}

type AddCache = Rc<RefCell<TuningCache<BinaryImpl<f32, Add>>>>;

fn timing<B: GpuBackend>(
    runtime: &mut ModuleRuntime<'_>,
    stream: &Rc<Stream<B>>,
    cache: &AddCache,
    case: Case,
) -> Result<()> {
    let fixture = Fixture::<f32>::new(case)?;
    let expected = fixture.oracle(Add);
    let guard = fixture.guarded_output::<f32>();
    let lhs = stream.clone_htod(&fixture.lhs)?;
    let rhs = stream.clone_htod(&fixture.rhs)?;
    let metadata = stream.clone_htod(fixture.prepared.metadata())?;
    let mut output = stream.clone_htod(&guard)?;
    let work = fixture.prepared.work::<f32>()?;
    let ordinary = BinaryImpl::<f32, Add>::new(BinaryRecipe::Heuristic);
    let winner;
    {
        let (ap, _a) = lhs.device_ptr(stream)?;
        let (bp, _b) = rhs.device_ptr(stream)?;
        let (mp, _m) = metadata.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = fixture.bind(Add, ap as *const f32, bp as *const f32, cp as *mut f32, mp as *const u8);
        let invocation = BinaryInvocation::new(args, work, fixture.prepared.traversal())?;
        let key = BinaryImpl::<f32, Add>::key(&invocation);
        cache.borrow_mut().clear();
        // SAFETY: selection repeats the same guarded, disjoint mapping on this
        // runtime's stream; source and metadata owners outlive completion.
        winner = unsafe { runtime.execute_tuned(cache, &invocation, TuningOptions::new(TuningLevel::Parameters))? };
        assert_eq!(
            cache.borrow().get(&key).unwrap().searched_level,
            TuningLevel::Parameters
        );
    }
    // Reinitialize after candidate search so a selected partial writer cannot
    // inherit valid values left by another measured recipe.
    stream.memcpy_htod(&mut output, &guard)?;
    {
        let (ap, _a) = lhs.device_ptr(stream)?;
        let (bp, _b) = rhs.device_ptr(stream)?;
        let (mp, _m) = metadata.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = fixture.bind(Add, ap as *const f32, bp as *const f32, cp as *mut f32, mp as *const u8);
        let invocation = BinaryInvocation::new(args, work, fixture.prepared.traversal())?;
        let mut selected = winner
            .prepare(runtime, &invocation)?
            .expect("selected recipe must remain eligible");
        // SAFETY: this isolated execution has fresh current access guards.
        unsafe { winner.run(runtime, &mut selected)? };
    }
    check_values(
        fixture.case.name,
        "selected output before comparison",
        &stream.clone_dtoh(&output)?,
        &expected,
    );
    stream.memcpy_htod(&mut output, &guard)?;
    {
        let (ap, _a) = lhs.device_ptr(stream)?;
        let (bp, _b) = rhs.device_ptr(stream)?;
        let (mp, _m) = metadata.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = fixture.bind(Add, ap as *const f32, bp as *const f32, cp as *mut f32, mp as *const u8);
        let invocation = BinaryInvocation::new(args, work, fixture.prepared.traversal())?;
        let mut baseline = ordinary
            .prepare(runtime, &invocation)?
            .expect("ordinary recipe must remain eligible");
        // SAFETY: fresh guards bind the same validated operands and output.
        unsafe { ordinary.run(runtime, &mut baseline)? };
    }
    check_values(
        fixture.case.name,
        "ordinary output before comparison",
        &stream.clone_dtoh(&output)?,
        &expected,
    );

    let mut samples = [[0f32; 3]; 2];
    {
        let (ap, _a) = lhs.device_ptr(stream)?;
        let (bp, _b) = rhs.device_ptr(stream)?;
        let (mp, _m) = metadata.device_ptr(stream)?;
        let (cp, _c) = output.device_ptr_mut(stream)?;
        let args = fixture.bind(Add, ap as *const f32, bp as *const f32, cp as *mut f32, mp as *const u8);
        let invocation = BinaryInvocation::new(args, work, fixture.prepared.traversal())?;
        let mut baseline = ordinary
            .prepare(runtime, &invocation)?
            .expect("ordinary recipe must remain eligible");
        let mut tuned = winner
            .prepare(runtime, &invocation)?
            .expect("selected recipe must remain eligible");
        println!(
            "BINARY_TIMING_ENTRIES {:?} case={} ordinary={} {:?} selected={} {:?} recipe={:?}",
            runtime.gpu().backend,
            fixture.case.name,
            baseline.entry_name(),
            baseline.plan(),
            tuned.entry_name(),
            tuned.plan(),
            winner.recipe()
        );
        let mut measurement = NativeMeasurement::new(Rc::clone(stream));
        // SAFETY: both prepared executions refer to these guarded resident
        // inputs and the same exclusive output. Runs are ordered on one stream.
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
    }
    check_values(
        fixture.case.name,
        "timed output",
        &stream.clone_dtoh(&output)?,
        &expected,
    );
    check_values(
        fixture.case.name,
        "preserved lhs",
        &stream.clone_dtoh(&lhs)?,
        &fixture.lhs,
    );
    check_values(
        fixture.case.name,
        "preserved rhs",
        &stream.clone_dtoh(&rhs)?,
        &fixture.rhs,
    );
    for arm in &mut samples {
        assert!(arm.iter().all(|time| time.is_finite() && *time > 0.));
        arm.sort_by(f32::total_cmp);
    }
    let times = [samples[0][1], samples[1][1]];
    let logical_bytes = fixture.len() * 3 * size_of::<f32>();
    let unique_bytes = (fixture.case.lhs.numel() + fixture.case.rhs.numel() + fixture.len()) * size_of::<f32>();
    let span_bytes =
        (fixture.case.lhs.span_elements() + fixture.case.rhs.span_elements() + fixture.len()) * size_of::<f32>();
    // Logical accesses, unique useful values and addressed spans are separate;
    // none of these is a claim about measured cache-line or DRAM traffic.
    println!(
        "BINARY_TIMING {:?} case={} recipe={:?} resident_ms={times:?} speedup={:.4} logical_bytes={logical_bytes} unique_bytes={unique_bytes} span_bytes={span_bytes} rounds=3 repeats=16 boundary=prepared-mapper",
        runtime.gpu().backend,
        fixture.case.name,
        winner.recipe(),
        times[0] / times[1]
    );
    Ok(())
}

macro_rules! native_tests {
    ($feature:literal, $device:ty, $correctness:ident, $timing:ident) => {
        #[cfg(feature = $feature)]
        #[test]
        #[ignore = "requires exact BINARY images in CLUMSY_TEST_KERNEL_IMAGES"]
        fn $correctness() -> Result<()> {
            let device = <$device>::with_images(0, images()?)?;
            device.with_module(&BINARY, |runtime| correctness(runtime, device.stream()))?;
            device.context().check_err()?;
            Ok(())
        }
        #[cfg(feature = $feature)]
        #[test]
        #[ignore = "requires qualified BINARY images and exclusive native timing"]
        fn $timing() -> Result<()> {
            anyhow::ensure!(
                std::env::var_os("CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR").is_none(),
                "unset the disk cache for a fresh measured comparison"
            );
            let device = <$device>::with_images(0, images()?)?;
            let cache = device.module_tuning(&BINARY)?.cache::<BinaryImpl<f32, Add>>();
            for case in [
                Case::dense("contiguous_1m", 1_048_576, [0; 3], true)?,
                Case::scalar("scalar_broadcast_1m", 1_048_576)?,
                Case::transpose("transpose_1024x1024", 1024, 1024)?,
                Case::stride2("stride2_1m", 1_048_576)?,
            ] {
                device.with_module(&BINARY, |runtime| timing(runtime, device.stream(), &cache, case))?;
            }
            device.context().check_err()?;
            Ok(())
        }
    };
}
native_tests!(
    "cuda",
    clumsy_tensor::CudaDevice,
    cuda_binary_forced_recipes,
    cuda_binary_resident_timing
);
native_tests!(
    "hip",
    clumsy_tensor::HipDevice,
    hip_binary_forced_recipes,
    hip_binary_resident_timing
);
