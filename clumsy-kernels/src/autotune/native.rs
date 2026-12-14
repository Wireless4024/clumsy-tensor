//! Concrete native adapters for the backend-independent selection core.
use super::{
    AutotunableImpl,
    Measurement,
    ModuleTuning,
    TuningNamespace,
};
use anyhow::Result;
use clumsy_compute::launch::Gpu;
use clumsy_gpu_driver::{
    Event,
    GpuBackend,
    Stream,
};
use sha2::{
    Digest,
    Sha256,
};
use std::rc::Rc;

/// A loader slot can serve several logical module names. Only the image digest
/// belongs to the slot; the requested name selects its tuning namespace.
#[derive(Default)]
pub(crate) struct ImageFingerprint(Option<[u8; 32]>);
impl ImageFingerprint {
    pub(crate) fn tuning(&mut self, gpu: Gpu, module: &'static str, image: &[u8]) -> ModuleTuning {
        let image_hash = self.0.get_or_insert_with(|| {
            crate::profiling::tuning_fingerprinted();
            Sha256::digest(image).into()
        });
        let backend = gpu.backend.into();
        let compatibility = serde_json::to_vec(&(1u32, gpu)).expect("native GPU facts contain only primitive values");
        ModuleTuning::for_namespace(TuningNamespace::new(backend, module, &compatibility, image_hash))
    }
}

/// Native event timing on one execution stream. Events are created only for a
/// measured batch; resource recording and command capture disable measurement.
pub struct NativeMeasurement<B: GpuBackend> {
    stream: Rc<Stream<B>>,
    events: Option<(Event<B>, Event<B>)>,
}
impl<B: GpuBackend> NativeMeasurement<B> {
    pub fn new(stream: Rc<Stream<B>>) -> Self {
        Self { stream, events: None }
    }
}
impl<I: AutotunableImpl, B: GpuBackend> Measurement<I> for NativeMeasurement<B> {
    fn is_available(&mut self) -> Result<bool> {
        Ok(!self.stream.has_capture_frame() && !self.stream.is_capturing()?)
    }

    unsafe fn measure(
        &mut self,
        runtime: &mut I::Runtime<'_>,
        choice: &I,
        prepared: &mut I::Prepared,
        repeats: usize,
    ) -> Result<f32> {
        // Extra profiling events would become part of the measured batch.
        #[cfg(feature = "fastrace")]
        let _trace = clumsy_gpu_driver::profiling::suppress_gpu();
        if self.events.is_none() {
            self.events = Some((
                self.stream.context().new_event(true)?,
                self.stream.context().new_event(true)?,
            ));
            crate::profiling::tuning_timer_created();
        }
        let (start, end) = self.events.as_mut().expect("measurement events initialized");
        start.record(&self.stream)?;
        for _ in 0..repeats {
            // SAFETY: the measurement caller supplies a valid prepared invocation
            // and its execution runtime on this stream for every repetition.
            unsafe { choice.run(runtime, prepared)? };
        }
        end.record(&self.stream)?;
        Ok(start.elapsed_ms(end)? / repeats as f32)
    }
}
