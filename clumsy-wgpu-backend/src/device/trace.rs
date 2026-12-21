//! Queue-local pass timestamps. Only the readback and owned spans cross into WGPU callbacks.
use super::{
    Completion,
    Device,
};
use clumsy_gpu_driver::{
    Error,
    profiling::{
        GpuSample,
        GpuTraceQueue,
    },
};
use std::cell::RefCell;

// Bound the cost of a producer that never waits. Don't force a wait to make space.
const PASSES: usize = 1024;

struct Batch {
    queries: wgpu::QuerySet,
    samples: Vec<GpuSample>,
}

pub(super) struct Trace {
    queue: GpuTraceQueue,
    batch: RefCell<Option<Batch>>,
}

impl Trace {
    pub(super) fn new(ordinal: usize) -> Self {
        Self {
            queue: GpuTraceQueue::new("wgpu", ordinal),
            batch: RefCell::new(None),
        }
    }
}

impl Device {
    pub(super) fn trace_pass(
        &self,
        entry: &'static str,
        encode: impl FnOnce(Option<wgpu::ComputePassTimestampWrites<'_>>),
    ) {
        let mut pending = self.completion.trace.batch.borrow_mut();
        if !self.grants.features.contains(crate::TIMESTAMP_QUERY)
            || pending.as_ref().is_some_and(|batch| batch.samples.len() == PASSES)
        {
            return encode(None);
        }
        let Some(sample) = GpuSample::kernel(entry) else {
            return encode(None);
        };
        let batch = pending.get_or_insert_with(|| Batch {
            queries: self.raw.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("clumsy trace"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * PASSES as u32,
            }),
            samples: Vec::new(),
        });
        let first = 2 * batch.samples.len() as u32;
        batch.samples.push(sample);
        encode(Some(wgpu::ComputePassTimestampWrites {
            query_set: &batch.queries,
            beginning_of_pass_write_index: Some(first),
            end_of_pass_write_index: Some(first + 1),
        }))
    }
}

impl Completion {
    /// Register the mapping before the ordinary completion marker. Neither cancelling
    /// its waiter nor dropping a prepared dispatch can discard the sampled parents.
    pub(super) fn resolve_trace(&self) {
        let Some(Batch { queries, samples }) = self.trace.batch.take() else {
            return;
        };
        let _span =
            clumsy_kernels::profiling::fastrace::local::LocalSpan::enter_with_local_parent("wgpu.trace.resolve");
        let native = self.native.as_ref().unwrap();
        let label = Some("clumsy trace");
        let size = samples.len() as u64 * 16;
        let buffer = |usage| {
            native.raw.create_buffer(&wgpu::BufferDescriptor {
                label,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolved = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        let mut encoder = native
            .raw
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
        encoder.resolve_query_set(&queries, 0..2 * samples.len() as u32, &resolved, 0);
        encoder.copy_buffer_to_buffer(&resolved, 0, &readback, 0, size);
        native.queue.submit([encoder.finish()]);
        self.clean.set(false);

        let period = native.queue.get_timestamp_period();
        let queue = self.trace.queue;
        let fault = self.fault.clone();
        readback
            .clone()
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let failed = fault
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_some();
                let Some(bytes) = result
                    .ok()
                    .filter(|_| !failed)
                    .and_then(|_| readback.slice(..).get_mapped_range().ok())
                else {
                    for sample in samples {
                        sample.finish(queue, Err(Error::Invalid("WGPU trace submission or mapping failed")));
                    }
                    return;
                };
                for (sample, pair) in samples.into_iter().zip(bytes.as_chunks::<16>().0) {
                    let start = u64::from_le_bytes(pair[..8].try_into().unwrap());
                    let end = u64::from_le_bytes(pair[8..].try_into().unwrap());
                    let ns = crate::dispatch::elapsed_ns(start, end, period);
                    sample.finish(queue, ns.map(|ns| ns.round() as u64));
                }
                drop(bytes);
                readback.unmap();
            });
    }
}
