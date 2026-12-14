//! Compare the F32 activation-packing stage; no weight multiply is in this interval.
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_compute::{
    ParamAbi,
    TypedKernel,
    launch::{
        LaunchConfig,
        LaunchContext,
        LaunchDecision,
        LaunchPlan,
        PlanResult,
    },
    memory::Global,
};
use clumsy_ggml::abba;
use clumsy_kernels::{
    BackendKey,
    Module,
    catalogue::{
        with_module,
        with_variant,
    },
    ggml::{
        ProductArgs,
        clumsy_ggml_pack_vector_rows,
    },
};
use clumsy_tensor::CudaDevice;
use std::{
    mem::offset_of,
    time::Duration,
};

#[clumsy_kernels::module(default)]
fn ggml_reference() -> Module {
    clumsy_kernels::include_module!("ggml_bench")
}

const ROWS: usize = 64;
const K: usize = 4064;
const PAD: usize = K.next_multiple_of(512);
const BLOCK: u32 = 256;
const REPEATS: usize = 32;
const ROUNDS: usize = 5;
const NAME: &str = "_Z13quantize_q8_1PKfPvlllllj5uint3";

// Native signature of ggml/src/ggml-cuda/quantize.cu::quantize_q8_1 in llama.cpp b12556.
#[repr(C)]
struct Row {
    x: *const f32,
    dst: *mut u8,
    ne00: i64,
    s01: i64,
    s02: i64,
    s03: i64,
    ne0: i64,
    ne1: u32,
    ne2: [u32; 3],
}

fn upstream_plan(_: &Row, _: &(), _: &LaunchContext<'_>) -> PlanResult {
    Ok(LaunchDecision::Run(LaunchPlan {
        work_items: (ROWS * PAD) as u64,
        config: LaunchConfig {
            workgroup_count: [(PAD as u32).div_ceil(BLOCK), ROWS as u32, 1],
            workgroup_size: [BLOCK, 1, 1],
            dynamic_shared_bytes: 0,
            cooperative: false,
        },
    }))
}
impl Row {
    // The benchmark launches one (z=1) plane. s02 and s03 are inactive.
    fn vector_args(&self, dst: *mut u8) -> ProductArgs {
        ProductArgs {
            lhs: Global::new(self.x.cast()),
            rhs: Global::dangling(),
            output: Global::dangling(),
            axes: Global::dangling(),
            packed: Global::new_mut(dst),
            len: u64::from(self.ne1),
            m: u64::from(self.ne1),
            n: 1,
            k: self.ne00 as u64,
            lhs_strides: [self.s01 as u64, 1],
            rhs_strides: [1, self.ne00 as u64],
            batch_rank: 0,
            rhs_offset: 0,
            extent: self.ne0 as u64,
            workgroup_count: (self.ne1 * self.ne0 as u32).div_ceil(BLOCK),
            workgroup_size: BLOCK,
            shared: 0,
            bf16: 0,
            parts: 1,
        }
    }
}

unsafe extern "C" fn host_pack(row: Row) {
    // Host dispatch supplies host pointers; the shared packer implements the same Q8_1 layout.
    unsafe { clumsy_ggml_pack_vector_rows::TYPED.dispatch(row.vector_args(row.dst)) };
}
macro_rules! field {
    ($name:ident,$ty:ty) => {
        ParamAbi::at::<$ty>(offset_of!(Row, $name))
    };
}
const UPSTREAM: TypedKernel<Row> = unsafe {
    TypedKernel::from_cuda_parameters(
        NAME,
        host_pack,
        upstream_plan,
        &[
            field!(x, *const f32),
            field!(dst, *mut u8),
            field!(ne00, i64),
            field!(s01, i64),
            field!(s02, i64),
            field!(s03, i64),
            field!(ne0, i64),
            field!(ne1, u32),
            field!(ne2, [u32; 3]),
        ],
    )
};

fn batch(launch: &impl Fn() -> Result<()>) -> Result<()> {
    for _ in 0..REPEATS {
        launch()?;
    }
    Ok(())
}

fn interval(d: &CudaDevice, launch: &impl Fn() -> Result<()>) -> Result<Duration> {
    let stream = d.stream();
    let mut start = stream.context().timing_event()?;
    let mut end = stream.context().timing_event()?;
    start.record(stream)?;
    batch(launch)?;
    end.record(stream)?;
    Ok(Duration::try_from_secs_f64(f64::from(start.elapsed_ms(&end)?) / 1e3)?)
}

fn measure(d: &CudaDevice, launch_a: impl Fn() -> Result<()>, launch_b: impl Fn() -> Result<()>) -> Result<()> {
    batch(&launch_a)?;
    batch(&launch_b)?;
    d.stream().synchronize()?;

    let mut brackets = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        brackets.push(abba(|| interval(d, &launch_a), || interval(d, &launch_b))?);
    }

    let mut ratios = [0.0; ROUNDS];
    let us = |elapsed: Duration| elapsed.as_secs_f64() * 1e6 / REPEATS as f64;
    for (i, bracket) in brackets.iter().enumerate() {
        let [a1, a2] = bracket.clumsy.map(us);
        let [b1, b2] = bracket.ggml.map(us);
        ratios[i] = bracket.ratio().context("zero reference interval")?;
        println!(
            "PACK_ABBA round={} repeats_per_slot={REPEATS} stream_us_per_launch=[{a1:.3},{b1:.3},{b2:.3},{a2:.3}] clumsy_over_ggml={:.3}",
            i + 1,
            ratios[i]
        );
    }
    ratios.sort_by(f64::total_cmp);
    println!(
        "PACK_SUMMARY warmup_launches_per_kernel={REPEATS} rounds={ROUNDS} median_clumsy_over_ggml={:.3} range=[{:.3},{:.3}]",
        ratios[ROUNDS / 2],
        ratios[0],
        ratios[ROUNDS - 1]
    );
    Ok(())
}

fn compare(reference: &Module) -> Result<()> {
    ensure!(
        with_variant(reference, BackendKey::CUDA, |_, variant| variant
            .is_some_and(|variant| variant.symbol(NAME).is_some())),
        "set GGML_BENCH_PTX to the upstream quantize.cu PTX and rebuild (missing {NAME})"
    );
    let d = CudaDevice::new(0)?;
    let stream = d.stream();
    let data: Vec<f32> = (0..ROWS * K)
        .map(|i| {
            if i % K < 32 {
                0.
            } else {
                ((i * 53 % 247) as f32 - 123.) * (1. + ((i / 32) % 7) as f32 / 8.)
            }
        })
        .collect();
    let x = stream.clone_htod(&data)?;
    let bytes = ROWS * (PAD / 32) * 36;
    let mut a = stream.clone_htod(&vec![0xa5_u8; bytes])?;
    let mut b = stream.clone_htod(&vec![0x5a_u8; bytes])?;
    let (src, _x) = x.device_ptr(stream)?;
    for timed in [false, true] {
        {
            let (ap, _ag) = a.device_ptr_mut(stream)?;
            let (bp, _bg) = b.device_ptr_mut(stream)?;
            let theirs = Row {
                x: src as _,
                dst: bp as _,
                ne00: K as i64,
                s01: K as i64,
                s02: (K * ROWS) as i64,
                s03: (K * ROWS) as i64,
                ne0: PAD as i64,
                ne1: ROWS as u32,
                ne2: [1, 0, 1],
            };
            let ours = theirs.vector_args(ap as _);
            // Both outputs fit ROWS padded Q8_1 rows, do not alias the input, and remain
            // guarded until every launch on this stream has been submitted.
            let launch_a = || -> Result<()> {
                unsafe { d.launch(&clumsy_kernels::GGML, &clumsy_ggml_pack_vector_rows::TYPED, &ours, &())? };
                Ok(())
            };
            let launch_b = || -> Result<()> {
                unsafe { d.launch(reference, &UPSTREAM, &theirs, &())? };
                Ok(())
            };
            if timed {
                measure(&d, launch_a, launch_b)?;
            } else {
                launch_a()?;
                launch_b()?;
            }
        }
        if !timed {
            let lhs = stream.clone_dtoh(&a)?;
            let rhs = stream.clone_dtoh(&b)?;
            if let Some(i) = lhs.iter().zip(&rhs).position(|(x, y)| x != y) {
                anyhow::bail!(
                    "Q8_1 byte {i}: Clumsy={:#04x}, upstream={:#04x}; refusing to time",
                    lhs[i],
                    rhs[i]
                );
            }
            println!(
                "PACK_PARITY rows={ROWS} k={K} padded_k={PAD} matched_bytes={bytes} compute_capability={:?} clumsy={} ggml={NAME}",
                d.gpu().compute_capability,
                clumsy_ggml_pack_vector_rows::TYPED.name()
            );
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    with_module("ggml_bench", |_, module| compare(module)).context("GGML reference module not registered")?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_descriptor_packs_signed_values_and_zero_padding() {
        use clumsy_compute::nn::quantized::ggml::OperandLayout;
        const BYTES: usize = 576;
        #[repr(align(16))]
        struct Packed([u8; BYTES]);
        let mut dst = Packed([0xa5; BYTES]);
        let mut input = [0.0; 32];
        let layout = OperandLayout::Vector;
        assert_eq!(layout.bytes(1, input.len(), 1), Some(dst.0.len()));
        input[..2].copy_from_slice(&[127., -127.]);
        let row = Row {
            x: input.as_ptr(),
            dst: dst.0.as_mut_ptr(),
            ne00: 32,
            s01: 32,
            s02: 32,
            s03: 32,
            ne0: layout.extent(input.len()).unwrap() as i64,
            ne1: 1,
            ne2: [1, 0, 1],
        };
        unsafe { UPSTREAM.dispatch(row) };
        let mut expected = [0; BYTES];
        expected[..6].copy_from_slice(&[0, 0x3c, 0, 0, 127, (-127_i8) as u8]);
        assert_eq!(dst.0, expected);
    }
}
