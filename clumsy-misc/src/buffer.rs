//! Exact device byte buffers for module launches without a tensor: one owner per
//! backend's allocation type, selected by the `Device` that launches on them.
use clumsy_tensor::{
    Device,
    Result,
};

/// Device bytes owned on one execution owner. Addresses are device-only; keep
/// the guard `read`/`write` returns alive until the launch using the address has
/// been submitted, which orders the access on the owner's stream.
pub struct Buffer(Backing);
enum Backing {
    #[cfg(feature = "cuda")]
    Cuda(clumsy_tensor::CudaAllocation),
    #[cfg(feature = "hip")]
    Hip(clumsy_tensor::HipAllocation),
}
/// Keeps an allocation borrowed until submission; all GPU uses stay on the retained stream.
pub struct Guard<'a> {
    _record: Record<'a>,
}
// Held for its drop, never read.
enum Record<'a> {
    #[cfg(feature = "cuda")]
    Cuda { _guard: clumsy_kernels::cuda::UseGuard<'a> },
    #[cfg(feature = "hip")]
    Hip { _guard: clumsy_kernels::hip::UseGuard<'a> },
}
impl Buffer {
    /// Uninitialized bytes on `device`; a launch must write them all before `download`.
    pub fn new(device: &Device, bytes: usize) -> Result<Self> {
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda) => Ok(Self(Backing::Cuda(clumsy_tensor::CudaAllocation::new(bytes, cuda)?))),
            #[cfg(feature = "hip")]
            Device::Hip(hip) => Ok(Self(Backing::Hip(clumsy_tensor::HipAllocation::new(bytes, hip)?))),
            other => Self::unsupported(other),
        }
    }
    /// A copy of `bytes` on `device`; the host slice may be released on return.
    pub fn upload(device: &Device, bytes: &[u8]) -> Result<Self> {
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(cuda) => Ok(Self(Backing::Cuda(clumsy_tensor::CudaAllocation::copy(bytes, cuda)?))),
            #[cfg(feature = "hip")]
            Device::Hip(hip) => Ok(Self(Backing::Hip(clumsy_tensor::HipAllocation::copy(bytes, hip)?))),
            other => Self::unsupported(other),
        }
    }
    fn unsupported(device: &Device) -> Result<Self> {
        anyhow::bail!("{device:?} owns no device buffers for module launches")
    }
    pub fn len(&self) -> usize {
        match &self.0 {
            #[cfg(feature = "cuda")]
            Backing::Cuda(allocation) => allocation.num_bytes(),
            #[cfg(feature = "hip")]
            Backing::Hip(allocation) => allocation.num_bytes(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Address for reads; empty buffers report zero, which no entry may dereference.
    pub fn read(&self) -> (u64, Guard<'_>) {
        match &self.0 {
            #[cfg(feature = "cuda")]
            Backing::Cuda(allocation) => {
                let (address, guard) = allocation.read();
                (
                    address,
                    Guard {
                        _record: Record::Cuda { _guard: guard },
                    },
                )
            }
            #[cfg(feature = "hip")]
            Backing::Hip(allocation) => {
                let (address, guard) = allocation.read();
                (
                    address,
                    Guard {
                        _record: Record::Hip { _guard: guard },
                    },
                )
            }
        }
    }
    /// Address for writes; this records ordering, it is not a host wait.
    pub fn write(&mut self) -> (u64, Guard<'_>) {
        match &mut self.0 {
            #[cfg(feature = "cuda")]
            Backing::Cuda(allocation) => {
                let (address, guard) = allocation.write();
                (
                    address,
                    Guard {
                        _record: Record::Cuda { _guard: guard },
                    },
                )
            }
            #[cfg(feature = "hip")]
            Backing::Hip(allocation) => {
                let (address, guard) = allocation.write();
                (
                    address,
                    Guard {
                        _record: Record::Hip { _guard: guard },
                    },
                )
            }
        }
    }
    /// Copy every byte back to the host, waiting for the stream to reach the copy.
    /// # Safety
    /// Every byte has a successfully submitted initialization.
    pub unsafe fn download(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; self.len()];
        // This synchronous byte-buffer API uses the driver's blocking readback.
        match &self.0 {
            #[cfg(feature = "cuda")]
            Backing::Cuda(allocation) => {
                let (address, _guard) = allocation.read();
                unsafe {
                    allocation
                        .device()
                        .stream()
                        .download_raw(address, bytes.as_mut_ptr(), bytes.len())?;
                }
            }
            #[cfg(feature = "hip")]
            Backing::Hip(allocation) => {
                let (address, _guard) = allocation.read();
                unsafe {
                    allocation
                        .device()
                        .stream()
                        .download_raw(address, bytes.as_mut_ptr(), bytes.len())?;
                }
            }
        }
        Ok(bytes)
    }
}
