//! Scatter a compact uploaded packet into separately owned byte regions.
//! The native entry takes one pointer; the region count used for launch planning
//! stays in host work metadata. CPU uses the same traversal with one worker.
#[cfg(clumsy_host)]
use clumsy_compute::launch::{
    LaunchContext,
    LaunchDecision,
    LaunchError,
    LaunchPlan,
    PlanResult,
};
use clumsy_compute::{
    Simd128,
    execution,
    memory::{
        Global,
        Memory,
        MemoryInfo,
        ReadWrite,
    },
};

pub const ALIGNMENT: u32 = 16;
pub const HEADER_BYTES: u32 = 16;
pub const REGION_BYTES: u32 = 16;
pub const MAX_REGIONS: u64 = ((u32::MAX - HEADER_BYTES) / REGION_BYTES) as u64;

/// A little-endian packet starts with count:U64 and reserved:U64, followed by
/// count descriptors (source byte offset:U32, byte length:U32, destination:U64).
/// Offsets are relative to packet. The host builder aligns each payload to 16;
/// the copy also supports unaligned payloads and destinations through byte IO.
#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct UploadManyArgs {
    pub packet: Global<u8>,
}

/// Checked host planning facts, excluded from the native argument ABI.
#[derive(Clone, Copy)]
pub struct UploadManyWork {
    pub regions: u64,
}

#[clumsy_compute::kernel(plan)]
pub fn plan(_: &UploadManyArgs, work: &UploadManyWork, context: &LaunchContext<'_>) -> PlanResult {
    if work.regions == 0 {
        return Ok(LaunchDecision::Skip);
    }
    if work.regions > MAX_REGIONS {
        return Err(LaunchError::ArithmeticOverflow);
    }
    LaunchPlan::subgroups(work.regions, 256 / context.gpu.lanes()?.get(), work.regions, 0, context)
}

// Called only with index < end and a nonzero stride. Test remaining work before
// advancing so even a byte extent near U32::MAX cannot wrap at termination.
#[inline(always)]
fn next(index: u32, end: u32, stride: u32) -> Option<u32> {
    if end - index <= stride {
        None
    } else {
        Some(index + stride)
    }
}

/// # Safety
/// Packet is 16-byte aligned, initialized and readable through completion. Its
/// extent fits U32; the descriptor table and every source range fit that extent.
/// Count is at most MAX_REGIONS and equals the host work count. Nonempty
/// destinations are live writable regions on this execution owner, disjoint
/// from packet and each other, and retained with exclusive access through
/// completion. The launch has unit Y/Z dimensions and nonzero X dimensions.
/// CPU dispatch invokes the body once, without a Share-based parallel launcher.
#[clumsy_compute::kernel(launch = plan, work = UploadManyWork)]
pub unsafe fn clumsy_upload_many(args: UploadManyArgs) {
    let count = u64::from_le(args.packet.cast::<u64>().load()) as u32;
    let mut region = execution::workgroup_id_x();
    let regions_per_step = execution::num_workgroups_x();
    let local_id = execution::local_id_x();
    let workgroup_size = execution::workgroup_size_x();
    while region < count {
        let descriptor = args
            .packet
            .offset_elements((HEADER_BYTES + region * REGION_BYTES) as usize);
        let offset = u32::from_le(descriptor.cast::<u32>().load());
        let len = u32::from_le(descriptor.cast::<u32>().get(1usize));
        let address = u64::from_le(descriptor.offset_elements(8).cast::<u64>().load());
        let source = args.packet.offset_elements(offset as usize);
        let destination = Global::<u8, ReadWrite>::new_mut(address as *mut u8);
        if source.is_aligned_by(16) && destination.is_aligned_by(16) {
            let packets = len / 16;
            let mut index = local_id;
            while index < packets {
                destination
                    .cast::<Simd128<u8>>()
                    .set(index as usize, source.cast::<Simd128<u8>>().get(index as usize));
                let Some(at) = next(index, packets, workgroup_size) else {
                    break;
                };
                index = at;
            }
            let mut tail = local_id;
            while tail < len % 16 {
                let index = (len & !15) + tail;
                destination.set(index as usize, source.get(index as usize));
                let Some(at) = next(tail, len % 16, workgroup_size) else {
                    break;
                };
                tail = at;
            }
        } else {
            let mut index = local_id;
            while index < len {
                destination.set(index as usize, source.get(index as usize));
                let Some(at) = next(index, len, workgroup_size) else {
                    break;
                };
                index = at;
            }
        }
        let Some(at) = next(region, count, regions_per_step) else {
            break;
        };
        region = at;
    }
}

#[cfg(test)]
mod tests {
    use super::next;

    #[test]
    fn terminal_steps_near_u32_limit_do_not_wrap() {
        assert_eq!(next(u32::MAX - 1, u32::MAX, 256), None);
        assert_eq!(next(u32::MAX - 256, u32::MAX, 256), None);
        assert_eq!(next(u32::MAX - 257, u32::MAX, 256), Some(u32::MAX - 1));
        assert_eq!(next(0, 1, u32::MAX), None);
    }
}
