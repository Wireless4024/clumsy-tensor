//! Exclusive prefix sums on any owner: the three `scan` entries in order over
//! words that stay on the owner, with the total read back.
use crate::words::{
    Words,
    run,
};
use clumsy_compute::memory::Global;
use clumsy_kernels::data::sort::{
    clumsy_scan_apply,
    clumsy_scan_sums,
    clumsy_scan_tiles,
};
use clumsy_misc_kernels::scan::ScanArgs;
use clumsy_tensor::{
    Device,
    Result,
};

/// Replace the first `len` of `words` by the sum of the words before each,
/// and return the sum of them all, which the caller keeps within 32 bits.
pub(crate) fn exclusive_scan(device: &Device, words: &mut Words, len: usize) -> Result<u32> {
    anyhow::ensure!(
        len <= words.len() && len <= u32::MAX as usize,
        "{len} words to scan in {} words",
        words.len()
    );
    let args = ScanArgs {
        words: Global::new_mut(core::ptr::null_mut()),
        sums: Global::new_mut(core::ptr::null_mut()),
        len: len as u64,
    };
    let mut sums = Words::new(device, args.sum_words() as usize)?;
    {
        let (words, _words) = words.write();
        let (sums, _sums) = sums.write();
        let args = ScanArgs { words, sums, ..args };
        // The buffers hold the extents the entries read and write, on `device`.
        unsafe {
            run(device, &clumsy_scan_sums::TYPED, args)?;
            run(device, &clumsy_scan_tiles::TYPED, args)?;
            run(device, &clumsy_scan_apply::TYPED, args)?;
        }
    }
    // The tile entry wrote the total after the tile sums.
    let sums = unsafe { sums.download()? };
    Ok(sums[args.tiles() as usize])
}

/// The exclusive prefix sums of `words` and their total, computed on `device`.
pub fn exclusive_scan_of(device: &Device, words: &[u32]) -> Result<(Vec<u32>, u32)> {
    let mut on_device = Words::upload(device, words)?;
    let total = exclusive_scan(device, &mut on_device, words.len())?;
    // Every word was uploaded, then rewritten by the apply entry.
    Ok((unsafe { on_device.download()? }, total))
}
