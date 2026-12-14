//! The device clock, read by a launch on the device's stream and returned to
//! the host: what `clumsy_compute::execution::clock` reads there, for holding
//! the rate it assumes against the host's clock.
use clumsy_compute::memory::Global;
use clumsy_misc_kernels::clock::{
    ClockArgs,
    clumsy_clock,
};
use clumsy_tensor::{
    Device,
    Result,
};

/// Nanoseconds of `device`'s clock once its stream reaches the launch; the CPU
/// owner reads zero.
pub fn read_clock(device: &Device) -> Result<u64> {
    match device {
        Device::Cpu => {
            let mut word = 0u64;
            // The word outlives the dispatch, which stores into it once.
            unsafe {
                clumsy_clock::TYPED.dispatch(ClockArgs {
                    out: Global::new_mut(&raw mut word),
                });
            }
            Ok(word)
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        device => {
            let mut buffer = crate::buffer::Buffer::new(device, size_of::<u64>())?;
            {
                let (out, _out) = buffer.write();
                // The address belongs to `device` and its guard lives through the submission.
                let decision = unsafe {
                    device.launch(
                        &crate::MISC,
                        &clumsy_clock::TYPED,
                        &ClockArgs {
                            out: Global::new_mut(out as *mut u64),
                        },
                        &(),
                    )?
                };
                anyhow::ensure!(
                    matches!(decision, clumsy_compute::launch::LaunchDecision::Run(_)),
                    "the clock launch was skipped"
                );
            }
            // The launch stored the word.
            let bytes = unsafe { buffer.download()? };
            Ok(u64::from_ne_bytes(bytes[..].try_into()?))
        }
        #[cfg(not(any(feature = "cuda", feature = "hip")))]
        other => crate::words::unsupported(other),
    }
}
