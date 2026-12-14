//! Data's ScaledF8E4M3FN codec entries on the native image, held against the CPU
//! dispatch of the same entries.
use super::*;
use clumsy_compute::element::packet::Dividers;
use clumsy_compute::encoding::codec::{
    DecodeArgs,
    DecodeAxes,
    DecodeKernel,
    EncodeArgs,
    EncodeKernel,
};
use clumsy_compute::{
    Cast,
    CastImpl,
    encoding::{
        Fp8Header,
        ScaledF8E4M3FN,
    },
    memory::{
        Global,
        MemoryValue,
    },
};
use clumsy_kernels_data::block_codec::Codecs;

const HEADER: Fp8Header = Fp8Header {
    scale: 0.75,
    reserved: [0; 12],
};

fn values<X: MemoryValue + Copy>(len: usize, seed: f32) -> Vec<X>
where
    f32: CastImpl<X>,
{
    (0..len)
        .map(|i| ((((i * 37 + 11) % 101) as f32 - 50.) * 0.37 + seed).conv::<X>())
        .collect()
}
fn encode_on_host<X: MemoryValue + Copy + EncodeKernel<ScaledF8E4M3FN, Codecs>>(
    source: &[X],
) -> (Vec<ScaledF8E4M3FN>, u32) {
    let blocks = source.len();
    let mut output = vec![ScaledF8E4M3FN::default(); blocks];
    let mut status = 0u32;
    let args = EncodeArgs {
        source: Global::new(source.as_ptr()),
        parameters: Global::new(&HEADER),
        output: Global::new_mut(output.as_mut_ptr()),
        status: Global::new_mut(&raw mut status),
        blocks: blocks as u64,
    };
    // Host vectors of exactly the extents the entry reads and writes.
    unsafe {
        X::ENCODE.dispatch(args);
    }
    (output, status)
}
/// Encoded storage as a tensor holds it: the header, then the blocks.
fn storage(blocks: &[ScaledF8E4M3FN]) -> Vec<u8> {
    let mut storage = bytes(&[HEADER]);
    storage.extend(bytes(blocks));
    storage
}
/// A view's dimensions and strides behind `table`, or inside the packet.
fn layout(axes: &[u64], table: Option<*const u64>) -> DecodeAxes {
    let rank = axes.len() / 2;
    let narrow = |words: &[u64]| words.iter().map(|&word| word as u32).collect::<Vec<_>>();
    match table {
        _ if rank == 0 => DecodeAxes::flat(),
        Some(table) => DecodeAxes::external(Global::new(table), rank),
        None => DecodeAxes::inline::<1>(&narrow(&axes[..rank]), [&narrow(&axes[rank..])], Dividers::None),
    }
}
fn decode_on_host<X: MemoryValue + Copy + DecodeKernel<ScaledF8E4M3FN, Codecs>>(
    blocks: &[ScaledF8E4M3FN],
    len: usize,
    origin: usize,
    axes: &[u64],
) -> Vec<u8> {
    let storage = storage(blocks);
    // Words keep the header's alignment.
    let mut aligned = vec![0u64; storage.len().div_ceil(8)];
    // SAFETY: the words cover at least `storage.len()` bytes and the two do not overlap.
    unsafe { core::ptr::copy_nonoverlapping(storage.as_ptr(), aligned.as_mut_ptr().cast::<u8>(), storage.len()) };
    let decode = |layout: DecodeAxes| {
        let mut output = vec![0u8; len * size_of::<X>()];
        let args =
            DecodeArgs::<X, ScaledF8E4M3FN>::new(aligned.as_ptr().cast(), output.as_mut_ptr().cast::<X>(), origin, len)
                .with_layout(layout);
        // Every selected block index lies inside `blocks`; the output covers len values.
        unsafe {
            X::DECODE.dispatch(args);
        }
        output
    };
    let output = decode(layout(axes, Some(axes.as_ptr())));
    assert_eq!(
        output,
        decode(layout(axes, None)),
        "a view decodes alike from a table and from the packet"
    );
    output
}
fn encode_on_device<X: MemoryValue + Copy + EncodeKernel<ScaledF8E4M3FN, Codecs>>(
    runner: &mut Runner,
    source: &[X],
) -> Result<(Vec<u8>, Vec<u8>)> {
    let blocks = source.len();
    let buffers = [
        (0u32, bytes(source)),
        (1, bytes(&[HEADER])),
        (2, vec![0u8; blocks * size_of::<ScaledF8E4M3FN>()]),
        (3, vec![0u8; 4]),
    ];
    let mut output = runner.dispatch(
        &clumsy_kernels::DATA,
        X::ENCODE,
        &buffers,
        &[],
        &[Step { work: blocks as u64 }],
        |_, p, _| EncodeArgs {
            source: Global::new(p[0] as *const X),
            parameters: Global::new(p[1] as *const Fp8Header),
            output: Global::new_mut(p[2] as *mut ScaledF8E4M3FN),
            status: Global::new_mut(p[3] as *mut u32),
            blocks: blocks as u64,
        },
    )?;
    let status = output.pop().unwrap();
    let encoded = output.pop().unwrap();
    Ok((encoded, status))
}
fn decode_on_device<X: MemoryValue + Copy + DecodeKernel<ScaledF8E4M3FN, Codecs>>(
    runner: &mut Runner,
    blocks: &[ScaledF8E4M3FN],
    len: usize,
    origin: usize,
    axes: &[u64],
    inline: bool,
) -> Result<Vec<u8>> {
    let buffers = [(0u32, storage(blocks)), (1, vec![0u8; len * size_of::<X>()])];
    let mut output = runner.dispatch(
        &clumsy_kernels::DATA,
        X::DECODE,
        &buffers,
        &bytes(axes),
        &[Step { work: len as u64 }],
        |_, p, table| {
            DecodeArgs::<X, ScaledF8E4M3FN>::new(p[0] as *const u8, p[1] as *mut X, origin, len)
                .with_layout(layout(axes, (!inline).then_some(table as *const u64)))
        },
    )?;
    Ok(output.pop().unwrap())
}
fn codec<X: MemoryValue + Copy + EncodeKernel<ScaledF8E4M3FN, Codecs> + DecodeKernel<ScaledF8E4M3FN, Codecs>>(
    runner: &mut Runner,
    label: &str,
) -> Result<()>
where
    f32: CastImpl<X>,
{
    for len in [32usize, 96, 8224] {
        let source: Vec<X> = values(len, (len / 32) as f32);
        let (expected, status) = encode_on_host(&source);
        assert_eq!(status, 0, "{label}: host encode of finite values");
        let (encoded, device_status) = encode_on_device(runner, &source)?;
        runner.bytes(&encoded, &bytes(&expected), &format!("{label}: encode {len} values"));
        runner.bytes(
            &device_status,
            &status.to_ne_bytes(),
            &format!("{label}: encode status, {len} values"),
        );
        // Contiguous, offset and transposed views all use the same tensor-wide scale.
        let mut cases = vec![
            (len, 0usize, Vec::<u64>::new()),
            (len, 0, vec![len as u64 / 4, 4, 1, len as u64 / 4]),
        ];
        if len > 32 {
            cases.push((len - 32, 32, Vec::new()));
            cases.push((40, 5, Vec::new()));
        }
        for (count, origin, axes) in cases {
            let host = decode_on_host::<X>(&expected, count, origin, &axes);
            // A view's axes reach the device in a table and inside the packet.
            for inline in [false, true] {
                if inline && axes.is_empty() {
                    continue;
                }
                let decoded = decode_on_device::<X>(runner, &expected, count, origin, &axes, inline)?;
                runner.bytes(
                    &decoded,
                    &host,
                    &format!(
                        "{label}: decode {count} values from origin {origin}, rank {}, {} axes",
                        axes.len() / 2,
                        if inline { "inline" } else { "external" }
                    ),
                );
            }
        }
    }
    // A non-finite value fails the block and raises the status bit; the payload is unspecified.
    let mut source: Vec<X> = values(64, 0.5);
    source[7] = f32::INFINITY.conv::<X>();
    let (_, status) = encode_on_host(&source);
    assert_ne!(status, 0, "{label}: host encode rejects a non-finite value");
    let (_, device_status) = encode_on_device(runner, &source)?;
    runner.bytes(
        &device_status,
        &status.to_ne_bytes(),
        &format!("{label}: non-finite encode status"),
    );
    Ok(())
}
pub fn run(runner: &mut Runner) -> Result<()> {
    codec::<f32>(runner, "f32")?;
    codec::<F16>(runner, "f16")?;
    codec::<BF16>(runner, "bf16")?;
    eprintln!("codec fixture: {} dispatches so far", runner.dispatches);
    Ok(())
}
