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
            // All five views live for exactly one sort. Sharing their allocation
            // lets a synchronous owner drain and free it just once.
            let words = len
                .checked_mul(4)
                .and_then(|n| n.checked_add(count_words(len)))
                .ok_or_else(|| anyhow::anyhow!("sort workspace size overflow"))?;
            macro_rules! on_stream {
                ($stream:expr) => {{
                    let stream = $stream;
                    // SAFETY: upload both inputs before use. The passes initialize
                    // their scratch and write every pair of the final output.
                    let storage = unsafe { stream.alloc::<u32>(words)? };
                    let mut from = (storage.slice(0..len)?, storage.slice(len..2 * len)?);
                    let mut to = (storage.slice(2 * len..3 * len)?, storage.slice(3 * len..4 * len)?);
                    let mut counts = storage.slice(4 * len..words)?;
                    stream.memcpy_htod(&mut from.0, keys)?;
                    stream.memcpy_htod(&mut from.1, values)?;
                    let swapped = {
                        let (keys, _keys) = from.0.device_ptr_mut(stream)?;
                        let (values, _values) = from.1.device_ptr_mut(stream)?;
                        let (out_keys, _out_keys) = to.0.device_ptr_mut(stream)?;
                        let (out_values, _out_values) = to.1.device_ptr_mut(stream)?;
                        let (counts, _counts) = counts.device_ptr_mut(stream)?;
                        // SAFETY: all disjoint views stay guarded on this stream through submission.
                        unsafe {
                            launch_pairs(
                                device,
                                (keys, values),
                                (out_keys, out_values),
                                counts,
                                len,
                                key_bits,
                            )?
                        }
                    };
                    let result = if swapped { to } else { from };
                    Ok((stream.clone_dtoh(&result.0)?, stream.clone_dtoh(&result.1)?))
                }};
            }
            match device {
                #[cfg(feature = "cuda")]
                Device::Cuda(cuda) => on_stream!(cuda.stream()),
                #[cfg(feature = "hip")]
                Device::Hip(hip) => on_stream!(hip.stream()),
                other => crate::words::unsupported(other),
            }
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
/// at least `count_words` words. All five buffers must belong to the same
/// execution owner as `device`, not just the same GPU. Nothing waits for the stream.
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
    for buffer in [&from.0, &from.1, &to.0, &to.1, counts] {
        ensure!(
            buffer.device() == device.as_ref(),
            "sort buffers must belong to the launch owner"
        );
    }
    let swapped = {
        let (keys, _keys) = from.0.write();
        let (values, _values) = from.1.write();
        let (out_keys, _out_keys) = to.0.write();
        let (out_values, _out_values) = to.1.write();
        let (counts, _counts) = counts.write();
        // SAFETY: all five disjoint buffers are guarded on the launch stream through submission.
        unsafe { launch_pairs(device, (keys, values), (out_keys, out_values), counts, len, key_bits)? }
    };
    if swapped {
        core::mem::swap(from, to);
    }
    Ok(())
}

/// Return whether the last pass wrote the alternate pair.
/// # Safety
/// Both pairs must be disjoint, writable for `len` words on `device` and guarded
/// through submission. `from` is initialized; `counts` has `count_words(len)`
/// separate writable words. Both pairs may serve as outputs as the passes alternate.
#[cfg(any(feature = "cuda", feature = "hip"))]
unsafe fn launch_pairs(
    device: &Device,
    mut from: (u64, u64),
    mut to: (u64, u64),
    counts: u64,
    len: usize,
    key_bits: u32,
) -> Result<bool> {
    let mut swapped = false;
    let backend = device.as_ref().native_gpu().map(|gpu| gpu.backend);
    for (shift, kernels) in passes(len, key_bits, backend) {
        let args = PairArgs {
            keys: Global::new(from.0 as *const u32),
            values: Global::new(from.1 as *const u32),
            out_keys: Global::new_mut(to.0 as *mut u32),
            out_values: Global::new_mut(to.1 as *mut u32),
            counts: Global::new_mut(counts as *mut u32),
            len: len as u64,
            shift,
            key_bits,
        };
        for kernel in kernels {
            let decision = unsafe { device.launch(&crate::MISC, kernel, &args, &())? };
            ensure!(
                matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)),
                "{} was skipped for {len} pairs",
                kernel.name()
            );
        }
        core::mem::swap(&mut from, &mut to);
        swapped = !swapped;
    }
    Ok(swapped)
}
