//! Native execution graphs, distinct from Tensor's metadata-only forward capture.
//! Arithmetic stays in ordinary operators. This scope only prepares their resources.
use crate::{
    Device,
    Result,
};
use clumsy_gpu_driver::{
    CaptureFrame,
    CapturedGraph,
};

enum Frame {
    #[cfg(feature = "cuda")]
    Cuda(CaptureFrame<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(CaptureFrame<clumsy_gpu_driver::Hip>),
}
enum Replay {
    #[cfg(feature = "cuda")]
    Cuda(CapturedGraph<clumsy_gpu_driver::Cuda>),
    #[cfg(feature = "hip")]
    Hip(
        CapturedGraph<clumsy_gpu_driver::Hip>,
        clumsy_gpu_driver::Event<clumsy_gpu_driver::Hip>,
    ),
}
/// Exclusive preparation scope on one native device's execution stream.
/// Warm the exact operations first, record one ordinary forward, then execute the
/// same forward between `begin_capture` and `finish`. All first-use tuning, uploads
/// of changing inputs, placement and readback must remain outside capture.
pub struct NativeGraphCapture {
    frame: Frame,
    owner: Device,
}
/// Fixed-address graph plus its buffers and loaded modules. Destruction drains the
/// executable before releasing storage or the device's module/vendor owners.
pub struct NativeGraph {
    replay: Replay,
    owner: Device,
}
impl NativeGraphCapture {
    pub fn record(owner: &Device) -> Result<Self> {
        let frame = match owner {
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => Frame::Cuda(CaptureFrame::record(device.stream())?),
            #[cfg(feature = "hip")]
            Device::Hip(device) => Frame::Hip(CaptureFrame::record(device.stream())?),
            _ => anyhow::bail!("native graph preparation requires CUDA or HIP"),
        };
        Ok(Self {
            frame,
            owner: owner.clone(),
        })
    }
    /// # Safety
    /// The recorded allocation sequence is rebound, not copied. Its provisional
    /// outputs must not be published or accessed by another operation. Do not
    /// interleave unrelated work on this device's stream while the scope is active.
    pub unsafe fn begin_capture(&mut self) -> Result<()> {
        match &mut self.frame {
            #[cfg(feature = "cuda")]
            // SAFETY: this function's `# Safety` contract supplies the frame's rebinding and
            // exclusive-stream requirements.
            Frame::Cuda(frame) => unsafe {
                frame.begin_capture()?;
            },
            #[cfg(feature = "hip")]
            // SAFETY: this function's `# Safety` contract supplies the frame's rebinding and
            // exclusive-stream requirements.
            Frame::Hip(frame) => unsafe {
                frame.begin_capture()?;
            },
        }
        Ok(())
    }
    pub fn finish(self) -> Result<NativeGraph> {
        let replay = match self.frame {
            #[cfg(feature = "cuda")]
            Frame::Cuda(frame) => Replay::Cuda(frame.finish()?),
            #[cfg(feature = "hip")]
            Frame::Hip(frame) => {
                let Device::Hip(device) = &self.owner else {
                    unreachable!()
                };
                Replay::Hip(frame.finish()?, device.context().new_event(false)?)
            }
        };
        Ok(NativeGraph {
            replay,
            owner: self.owner,
        })
    }
}
impl NativeGraph {
    /// Launch on the owning stream. Captured checked operations validate their
    /// device statuses before returning success; failed outputs stay provisional.
    /// # Safety
    /// Keep input contents valid for the captured kernels and serialize conflicting
    /// mutations with the owning stream. Raw non-Buffer addresses remain external.
    /// Returned aliases of captured outputs are overwritten by subsequent launches.
    pub unsafe fn launch(&mut self) -> Result<()> {
        match &mut self.replay {
            #[cfg(feature = "cuda")]
            // SAFETY: the caller's `# Safety` contract keeps inputs valid and serializes conflicting
            // access; the graph retains its recorded allocations and `self.owner` the loaded modules.
            Replay::Cuda(graph) => unsafe {
                graph.launch()?;
            },
            #[cfg(feature = "hip")]
            Replay::Hip(graph, marker) => {
                // SAFETY: the caller's `# Safety` contract keeps inputs valid and serializes conflicting
                // access; the graph retains its recorded allocations and `self.owner` the loaded modules.
                unsafe {
                    graph.launch()?;
                }
                let Device::Hip(device) = &self.owner else {
                    unreachable!()
                };
                marker.record(device.stream())?;
            }
        }
        Ok(())
    }
    pub fn device(&self) -> &Device {
        &self.owner
    }
}
