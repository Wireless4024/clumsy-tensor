//! Exact device byte buffers for module launches without a tensor: one owner per
//! backend's allocation type, selected by the `Device` that launches on them.
use clumsy_compute::memory::MemoryValue;
use clumsy_tensor::{
    Device,
    DeviceRef,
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
    /// Initialize the entire allocation on its own stream, without a host upload.
    #[cfg(feature = "zstd")]
    pub(crate) fn zeroed(device: &Device, bytes: usize) -> Result<Self> {
        let mut buffer = Self::new(device, bytes)?;
        // SAFETY: the write guard covers exactly `bytes` through submission.
        // The allocation's stream orders later uses and the eventual free.
        match &mut buffer.0 {
            #[cfg(feature = "cuda")]
            Backing::Cuda(allocation) => {
                let stream = allocation.device().stream().clone();
                let (address, _guard) = allocation.write();
                unsafe { stream.memset_d8(address, 0, bytes)? };
            }
            #[cfg(feature = "hip")]
            Backing::Hip(allocation) => {
                let stream = allocation.device().stream().clone();
                let (address, _guard) = allocation.write();
                unsafe { stream.memset_d8(address, 0, bytes)? };
            }
        }
        Ok(buffer)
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
    pub(crate) fn device(&self) -> DeviceRef<'_> {
        match &self.0 {
            #[cfg(feature = "cuda")]
            Backing::Cuda(allocation) => DeviceRef::Cuda(allocation.device()),
            #[cfg(feature = "hip")]
            Backing::Hip(allocation) => DeviceRef::Hip(allocation.device()),
        }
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
        unsafe { self.download_values(self.len()) }
    }
    /// Read exactly `len` native words into their final, aligned storage.
    /// # Safety
    /// Every word has a successfully submitted initialization.
    pub(crate) unsafe fn download_words(&self, len: usize) -> Result<Vec<u32>> {
        anyhow::ensure!(
            len.checked_mul(size_of::<u32>()) == Some(self.len()),
            "the download has {} bytes for {len} words",
            self.len()
        );
        unsafe { self.download_values(len) }
    }
    /// # Safety
    /// The buffer holds exactly `len` initialized values with valid `T` encodings.
    unsafe fn download_values<T: MemoryValue>(&self, len: usize) -> Result<Vec<T>> {
        match &self.0 {
            #[cfg(feature = "cuda")]
            Backing::Cuda(allocation) => {
                let (address, _guard) = allocation.read();
                Ok(unsafe { allocation.device().stream().download_vec(address, len)? })
            }
            #[cfg(feature = "hip")]
            Backing::Hip(allocation) => {
                let (address, _guard) = allocation.read();
                Ok(unsafe { allocation.device().stream().download_vec(address, len)? })
            }
        }
    }
}
