//! Packet encoding, resource admission and retained native command submission.
mod tuning;
use crate::{
    artifact::{
        self,
        Loaded,
        Pipeline,
    },
    device::{
        Buffer,
        Device,
    },
};
use anyhow::{
    Context,
    Result,
    ensure,
};
#[cfg(feature = "fastrace")]
use clumsy_kernels::profiling::fastrace::local::LocalSpan;
use clumsy_kernels::{
    TuningPolicy,
    backend::{
        Initialization,
        KernelOperation,
        Operation,
        PrepareOptions,
        TypedResource,
    },
    profiling::DeviceTiming,
};
use std::rc::Rc;
pub(crate) use tuning::RowGrids;
use wgpu::util::DeviceExt as _;

/// A view's byte offset plus its accessed span stays below 2^31, the shader
/// donor's `isize` limit (see `clumsy_compute::shader_arg`).
const MAX_EXTENT: usize = i32::MAX as usize;
/// Packets are small `repr(C)` structs; this bounds a kernel launch's upload.
pub(crate) const MAX_PACKET: usize = 4096;
// BF16 prefill and ten decode steps used at most 100 + 115 distinct packets.
// Bound retained keys and buffer contents to 1 MiB each even as positions change.
const MAX_CACHED_PACKETS: usize = 256;

pub(crate) struct Dispatch {
    pipeline: Rc<Pipeline>,
    group: wgpu::BindGroup,
    workgroups: u32,
}

/// Ordinary launches let the loaded module explain an incompatible record
/// at preparation. A dependent pass must fit before its producer commits.
pub(crate) fn supports(device: &Device, operation: &Operation<'_>) -> Result<bool> {
    let Operation::Kernel(call) = operation else {
        return Ok(false);
    };
    let Some(module) = call.module else { return Ok(false) };
    let Some((format, entry)) = artifact::published(device, module, call.entry)? else {
        return Ok(false);
    };
    let Some(bytes) = call.required_output_bytes else {
        return Ok(true);
    };
    let limits = device.raw.limits();
    if bytes > MAX_EXTENT || crate::device::storage_size(bytes, &limits).is_err() || !call.decodes(call.packet) {
        return Ok(false);
    }
    Ok(format.eligible(
        entry,
        &limits,
        &device.grants,
        device.subgroup_order(entry.workgroup).unwrap_or(false),
    ))
}

/// Called only after SDK owner/type/format recovery and caller access admission.
pub(crate) async unsafe fn prepare(
    device: &Rc<Device>,
    operation: &Operation<'_>,
    resources: &[TypedResource<Buffer>],
    module: Option<&Rc<Loaded>>,
    options: PrepareOptions,
) -> Result<Dispatch> {
    device.check_error()?;
    let Operation::Kernel(call) = operation else {
        return Err(crate::unsupported(operation.name()));
    };
    let module = module.context("a WGPU kernel launch requires its loaded module")?;
    let pipeline = module.entry(device, call.entry).await?;
    #[cfg(feature = "fastrace")]
    let validate = LocalSpan::enter_with_local_parent("wgpu.validate");
    let (selected, packet) = kernel(resources, call)?;
    let work_items = call.work_items;
    ensure!(
        selected.len() == pipeline.writable.len(),
        "WGPU entry {} takes {} views, not {}",
        pipeline.entry,
        pipeline.writable.len(),
        selected.len()
    );
    for (index, (resource, &writable)) in selected.iter().zip(&pipeline.writable).enumerate() {
        if writable {
            ensure!(resource.access.writes(), "WGPU view {index} requires write access");
            // WebGPU forbids one buffer in a writable and another binding of a dispatch.
            ensure!(
                selected
                    .iter()
                    .enumerate()
                    .all(|(other, peer)| other == index || !peer.allocation.same(&resource.allocation)),
                "WGPU writable view {index} shares its root allocation with another view"
            );
        } else {
            ensure!(resource.access.reads(), "WGPU view {index} requires read access");
            ensure!(
                resource.initialization == Initialization::Initialized || work_items == 0,
                "WGPU input bytes must be initialized"
            );
        }
    }
    let buffers: Vec<_> = selected.iter().map(|resource| &resource.buffer.raw).collect();
    #[cfg(feature = "fastrace")]
    drop(validate);
    let mut dispatch = Dispatch::new(device, pipeline, &buffers, &packet, work_items).await?;
    if let TuningPolicy::Enabled(level) = options.tuning {
        // SAFETY: the same grants cover every trial; the recipe admits only complete overwrites.
        unsafe { tuning::select(device, call, module, &mut dispatch, packet, level)? };
    }
    Ok(dispatch)
}

/// The physical byte origin of a view `relative` bytes into `resource` whose
/// kernel accesses `bytes` bytes, checked against the view and the extent limit.
fn origin(resource: &TypedResource<Buffer>, relative: usize, bytes: usize) -> Result<usize> {
    checked_origin(resource.offset, resource.bytes, relative, bytes)
}

fn checked_origin(offset: usize, available: usize, relative: usize, bytes: usize) -> Result<usize> {
    ensure!(
        relative.checked_add(bytes).is_some_and(|end| end <= available),
        "WGPU shader byte footprint exceeds resource view"
    );
    let origin = offset.checked_add(relative).context("WGPU byte origin overflows")?;
    ensure!(
        origin.checked_add(bytes).is_some_and(|end| end <= MAX_EXTENT),
        "WGPU view extent reaches 2^31 bytes"
    );
    Ok(origin)
}

/// A kernel launch's views in binding order, and its packet with each view
/// rebased onto its physical origin in the root buffer its binding names.
/// The provider cannot see what a kernel accesses, so a view's resource must
/// end below the extent limit, and the rebased packet must be one the entry
/// rebuilds.
fn kernel<'a>(
    resources: &'a [TypedResource<Buffer>],
    call: &KernelOperation<'_>,
) -> Result<(Vec<&'a TypedResource<Buffer>>, Vec<u8>)> {
    ensure!(
        !call.packet.is_empty() && call.packet.len() <= MAX_PACKET,
        "WGPU kernel packet must hold 1 to {MAX_PACKET} bytes"
    );
    let mut selected = Vec::with_capacity(call.views.len());
    let packet = call.rebased(|view, relative| {
        let resource = resources
            .get(view.resource)
            .context("WGPU kernel view names a missing resource")?;
        let relative = usize::try_from(relative)?;
        let rest = resource
            .bytes
            .checked_sub(relative)
            .context("WGPU kernel view starts outside its resource")?;
        selected.push(resource);
        Ok(origin(resource, relative, rest)? as u64)
    })?;
    // An entry that cannot rebuild its packet returns without running.
    ensure!(
        call.decodes(&packet),
        "WGPU entry {} cannot take this packet: a view is misaligned for its element, a value is outside the \
         shader profile's range or its axes are external metadata",
        call.entry
    );
    Ok((selected, packet))
}

impl Dispatch {
    /// Buffer handles are whole roots, bound in view order; all byte origins
    /// live in the packet, which takes the binding after the views.
    pub(crate) async fn new(
        device: &Device,
        pipeline: Rc<Pipeline>,
        buffers: &[&wgpu::Buffer],
        packet: &[u8],
        work_items: u64,
    ) -> Result<Self> {
        ensure!(
            buffers.len() == pipeline.writable.len() && !packet.is_empty() && packet.len() % 4 == 0,
            "WGPU dispatch disagrees with its entry's bindings"
        );
        // Entries cover their work with a grid-stride loop, so a capped grid
        // still reaches every item.
        let limit = device.raw.limits().max_compute_workgroups_per_dimension.min(65535);
        let workgroups = work_items.div_ceil(u64::from(pipeline.workgroup)).min(u64::from(limit)) as u32;
        let mut fresh = None;
        let group = device
            .checked(|| {
                #[cfg(feature = "fastrace")]
                let packet_buffer = LocalSpan::enter_with_local_parent("wgpu.packet_buffer");
                // Only the last, read-only binding is shared. The entry and data
                // buffers can differ: all origins are already in the packet.
                let packets = device.packets.borrow();
                let cached = packets.get(packet);
                let metadata = cached.unwrap_or_else(|| {
                    fresh.insert(device.raw.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("clumsy packet"),
                        contents: packet,
                        usage: wgpu::BufferUsages::STORAGE,
                    }))
                });
                #[cfg(feature = "fastrace")]
                drop(
                    packet_buffer.with_property(|| ("wgpu.packet", if cached.is_some() { "reuse" } else { "create" })),
                );
                #[cfg(feature = "fastrace")]
                let _bind_group = LocalSpan::enter_with_local_parent("wgpu.bind_group");
                let mut entries: Vec<_> = buffers
                    .iter()
                    .enumerate()
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: binding as u32,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                entries.push(wgpu::BindGroupEntry {
                    binding: buffers.len() as u32,
                    resource: metadata.as_entire_binding(),
                });
                device.raw.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(pipeline.entry),
                    layout: &pipeline.raw.get_bind_group_layout(0),
                    entries: &entries,
                })
            })
            .await?;
        // Publish only after the error scopes succeed. Eviction drops handles,
        // never rewrites bytes still held by a pending or replayable bind group.
        if device.passthrough
            && let Some(buffer) = fresh
        {
            let mut packets = device.packets.borrow_mut();
            if packets.len() == MAX_CACHED_PACKETS {
                packets.clear();
            }
            packets.insert(packet.into(), buffer);
        }
        Ok(Self {
            pipeline,
            group,
            workgroups,
        })
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        repetitions: usize,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.pipeline.entry),
            timestamp_writes,
        });
        self.record(&mut pass, repetitions);
    }

    fn record(&self, pass: &mut wgpu::ComputePass<'_>, repetitions: usize) {
        pass.set_pipeline(&self.pipeline.raw);
        pass.set_bind_group(0, &self.group, &[]);
        for _ in 0..repetitions {
            pass.dispatch_workgroups(self.workgroups, 1, 1);
        }
    }

    /// Untimed warmups and byte copies for unaligned writes submit immediately.
    pub(crate) fn enqueue(&self, device: &Device) -> Result<()> {
        device.check_error()?;
        ensure!(self.workgroups != 0, "empty WGPU dispatch");
        let mut encoder = device.raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(self.pipeline.entry),
        });
        self.encode(&mut encoder, 1, None);
        device.submit([encoder.finish()]);
        device.check_error()
    }

    /// Replay reuses the pipeline, bindings and packet. Only ordinary runs
    /// participate in sampled device timing, never tuning or unaligned writes.
    pub(crate) fn run(&self, device: &Device) -> Result<()> {
        device.check_error()?;
        if self.workgroups == 0 {
            return Ok(());
        }
        device.encode(self.pipeline.entry, |pass| self.record(pass, 1));
        device.check_error()
    }

    pub(crate) async fn time(&self, device: &Device, repetitions: usize) -> Result<Option<DeviceTiming>> {
        device.check_error()?;
        ensure!(repetitions != 0 && self.workgroups != 0, "empty WGPU timing batch");
        if !device.grants.features.contains(crate::TIMESTAMP_QUERY) {
            return Ok(None);
        }
        let period = device.queue.get_timestamp_period();
        ensure!(period.is_finite() && period > 0., "invalid WGPU timestamp period");
        const BYTES: usize = size_of::<[u64; 2]>();
        let (queries, resolved) = device
            .checked(|| {
                let queries = device.raw.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("clumsy pass timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                });
                let resolved = device.raw.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("clumsy resolved timestamps"),
                    size: BYTES as u64,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                (queries, resolved)
            })
            .await?;
        // One pass bounds the whole device batch without timing host enqueue gaps.
        let writes = wgpu::ComputePassTimestampWrites {
            query_set: &queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        };
        let mut encoder = device.raw.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(self.pipeline.entry),
        });
        self.encode(&mut encoder, repetitions, Some(writes));
        encoder.resolve_query_set(&queries, 0..2, &resolved, 0);
        let bytes = crate::transfer::readback(device, encoder, &resolved, 0..BYTES).await?;
        let start = u64::from_le_bytes(bytes[..8].try_into()?);
        let end = u64::from_le_bytes(bytes[8..].try_into()?);
        Ok(Some(DeviceTiming {
            elapsed_ms: elapsed_ns(start, end, period)? / 1_000_000.,
            repetitions,
            method: "wgpu_pass_timestamps",
        }))
    }
}

pub(crate) fn elapsed_ns(start: u64, end: u64, period_ns: f32) -> clumsy_gpu_driver::Result<f64> {
    // Subtract before converting: even a short interval can start beyond f64's exact integer range.
    if end <= start || !period_ns.is_finite() || period_ns <= 0. {
        return Err(clumsy_gpu_driver::Error::Invalid(
            "invalid WGPU timestamp interval or period",
        ));
    }
    Ok((end - start) as f64 * f64::from(period_ns))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a reserved hardware adapter"]
    fn native_replay_keeps_its_packet_after_eviction() -> Result<()> {
        use crate::transfer;
        use clumsy_compute::DType;
        use clumsy_kernels::backend::{
            BufferSpec,
            Format,
        };

        clumsy_runtime::block_on_bare(async {
            let device = Rc::new(Device::open(&crate::device::tests::selected("")?)?);
            let bytes = |n| BufferSpec::new(Format::Dense(DType::U8), n, 1);
            let input = Rc::new(device.allocate(bytes(2)?).await?);
            let output = Rc::new(device.allocate(bytes(MAX_CACHED_PACKETS)?).await?);
            // SAFETY: the buffers are private and all accesses use the same queue.
            unsafe { transfer::write(device.clone(), input.clone(), 0, vec![1, 2]).await? };
            let first = transfer::byte_copy(&device, &input.raw, &output.raw, 1, 0, 0).await?;
            first.run(&device)?;
            // Change only the offsets, filling every byte (including the first) with 2.
            for dst in 0..MAX_CACHED_PACKETS {
                transfer::byte_copy(&device, &input.raw, &output.raw, 1, 1, dst)
                    .await?
                    .run(&device)?;
            }
            assert!(device.packets.borrow().len() <= MAX_CACHED_PACKETS);
            first.run(&device)?;
            // SAFETY: readback follows all writes to this private allocation.
            let result = unsafe { transfer::read(device, output, 0..MAX_CACHED_PACKETS).await? };
            assert_eq!(result[0], 1);
            assert_eq!(result[1..], [2; MAX_CACHED_PACKETS - 1]);
            Ok(())
        })
    }

    #[test]
    fn timestamp_interval_uses_device_ticks_before_scaling() -> Result<()> {
        let start = 1 << 60;
        assert_eq!(elapsed_ns(start, start + 125, 2.5)?, 312.5);
        assert!(elapsed_ns(start, start, 1.).is_err());
        assert!(elapsed_ns(u64::MAX, 1, 1.).is_err());
        assert!(elapsed_ns(1, 2, f32::NAN).is_err());
        Ok(())
    }

    #[test]
    fn origins_respect_view_bounds_and_the_extent_limit() -> Result<()> {
        // The view begins at physical byte 7; the kernel starts 1 byte into it.
        assert_eq!(checked_origin(7, 34, 1, 33)?, 8);
        assert!(checked_origin(7, 33, 1, 33).is_err());
        assert!(checked_origin(0, usize::MAX, usize::MAX, 1).is_err());
        assert!(checked_origin(MAX_EXTENT - 4, 8, 0, 4).is_ok());
        assert!(checked_origin(MAX_EXTENT - 4, 8, 0, 5).is_err());
        Ok(())
    }
}
