//! Stable byte radix sort on any owner. The CPU dispatches the same passes
//! that GPU owners launch on their stream.
use anyhow::ensure;
use clumsy_compute::memory::Global;
use clumsy_compute::sort::pairs::PairArgs;
pub use clumsy_compute::sort::pairs::count_words;
use clumsy_kernels::data::sort::passes;
use clumsy_tensor::{
    Device,
    Result,
};

/// Reorder `values` by their `keys`, stably, comparing the low `key_bits` bits of
/// each key rounded up to whole four-bit digits; both come back in sorted order.
/// Up to eight key bits per pass. At most `u32::MAX` pairs: the counts are 32-bit.
pub fn sort_pairs(device: &Device, keys: &[u32], values: &[u32], key_bits: u32) -> Result<(Vec<u32>, Vec<u32>)> {
    ensure!(
        keys.len() == values.len(),
        "{} keys but {} values",
        keys.len(),
        values.len()
    );
    ensure!(
        (1..=u32::BITS).contains(&key_bits),
        "key bits must be between 1 and 32, not {key_bits}"
    );
    ensure!(
        keys.len() <= u32::MAX as usize,
        "{} pairs exceed the sort's 32-bit counts",
        keys.len()
    );
    let len = keys.len();
    if len == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    match device {
        Device::Cpu => {
            let mut from = (keys.to_vec(), values.to_vec());
            let mut to = (vec![0u32; len], vec![0u32; len]);
            let mut counts = vec![0u32; count_words(len)];
            sort_host(&mut from, &mut to, &mut counts, key_bits)?;
            Ok(from)
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        device => {
            use crate::buffer::Buffer;
            let words = size_of_val(keys);
            let mut from = (
                Buffer::upload(device, bytes(keys))?,
                Buffer::upload(device, bytes(values))?,
            );
            let mut to = (Buffer::new(device, words)?, Buffer::new(device, words)?);
            let mut counts = Buffer::new(device, count_words(len) * size_of::<u32>())?;
            sort_device(device, &mut from, &mut to, &mut counts, len, key_bits)?;
            // The last scatter wrote every pair of `from`.
            Ok((
                words_of(&unsafe { from.0.download()? }, len)?,
                words_of(&unsafe { from.1.download()? }, len)?,
            ))
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        other => crate::words::unsupported(other),
    }
}

fn validate(len: usize, key_bits: u32) -> Result<()> {
    ensure!(
        len == 0 || (1..=u32::BITS).contains(&key_bits),
        "key bits must be between 1 and 32, not {key_bits}"
    );
    ensure!(
        len <= u32::MAX as usize,
        "{len} pairs exceed the 32-bit positions of a sort"
    );
    Ok(())
}

/// Sort host pairs in place by dispatching the entries: `from` holds the input
/// and receives the output, `to` is a pair of the same length and `counts`
/// `count_words` of scratch.
pub fn sort_host(
    from: &mut (Vec<u32>, Vec<u32>),
    to: &mut (Vec<u32>, Vec<u32>),
    counts: &mut [u32],
    key_bits: u32,
) -> Result<()> {
    let len = from.0.len();
    ensure!(
        from.1.len() == len && to.0.len() == len && to.1.len() == len,
        "sort buffers differ in length"
    );
    ensure!(
        counts.len() >= count_words(len),
        "sort scratch holds {} words, {} needed",
        counts.len(),
        count_words(len)
    );
    validate(len, key_bits)?;
    for (shift, kernels) in passes(len, key_bits, None) {
        let args = PairArgs {
            keys: Global::from(&from.0[..]),
            values: Global::from(&from.1[..]),
            out_keys: Global::from(&mut to.0[..]),
            out_values: Global::from(&mut to.1[..]),
            counts: Global::from(&mut counts[..]),
            len: len as u64,
            shift,
            key_bits,
        };
        // Every pointee is one of the live vectors above, of at least the extents the entries use.
        for kernel in kernels {
            unsafe { kernel.dispatch(args) };
        }
        core::mem::swap(from, to);
    }
    Ok(())
}

/// Sort `len` device pairs in place on `device`'s stream: `from` holds the input
/// and receives the output, `to` a pair of buffers of the same size and `counts`
/// at least `count_words` words. Nothing waits for the stream.
#[cfg(any(feature = "cuda", feature = "hip"))]
pub fn sort_device(
    device: &Device,
    from: &mut (crate::buffer::Buffer, crate::buffer::Buffer),
    to: &mut (crate::buffer::Buffer, crate::buffer::Buffer),
    counts: &mut crate::buffer::Buffer,
    len: usize,
    key_bits: u32,
) -> Result<()> {
    let words = len * size_of::<u32>();
    ensure!(
        from.0.len() >= words && from.1.len() >= words && to.0.len() >= words && to.1.len() >= words,
        "sort buffers are too small for {len} pairs"
    );
    ensure!(
        counts.len() >= count_words(len) * size_of::<u32>(),
        "sort scratch is too small for {len} pairs"
    );
    validate(len, key_bits)?;
    let backend = device.as_ref().native_gpu().map(|gpu| gpu.backend);
    for (shift, kernels) in passes(len, key_bits, backend) {
        {
            let (keys, _keys) = from.0.read();
            let (values, _values) = from.1.read();
            let (out_keys, _out_keys) = to.0.write();
            let (out_values, _out_values) = to.1.write();
            let (counts, _counts) = counts.write();
            let args = PairArgs {
                keys: Global::new(keys as *const u32),
                values: Global::new(values as *const u32),
                out_keys: Global::new_mut(out_keys as *mut u32),
                out_values: Global::new_mut(out_values as *mut u32),
                counts: Global::new_mut(counts as *mut u32),
                len: len as u64,
                shift,
                key_bits,
            };
            for kernel in kernels {
                // The addresses belong to `device` and their guards live through this pass's submissions.
                let decision = unsafe { device.launch(&crate::MISC, kernel, &args, &())? };
                ensure!(
                    matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)),
                    "{} was skipped for {len} pairs",
                    kernel.name()
                );
            }
        }
        core::mem::swap(from, to);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) fn bytes(words: &[u32]) -> &[u8] {
    // Every u32 bit pattern is valid as bytes; the slice covers exactly the words.
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast::<u8>(), size_of_val(words)) }
}
#[cfg(any(feature = "cuda", feature = "hip"))]
pub(crate) fn words_of(bytes: &[u8], len: usize) -> Result<Vec<u32>> {
    let (words, rest) = bytes.as_chunks::<{ size_of::<u32>() }>();
    ensure!(
        rest.is_empty() && words.len() == len,
        "the download has {} bytes for {len} words",
        bytes.len()
    );
    Ok(words.iter().map(|word| u32::from_ne_bytes(*word)).collect())
}
