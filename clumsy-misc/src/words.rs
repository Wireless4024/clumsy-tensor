//! Word and byte buffers on whichever owner a pipeline runs on, and one way to
//! run an entry there: the CPU owner dispatches it over host vectors, a GPU
//! owner launches it over device buffers. Pipelines that keep their data on
//! the owner between many small launches are written once against these.
use clumsy_compute::TypedKernel;
use clumsy_compute::memory::{
    Global,
    Memory,
    MemoryValue,
    ReadWrite,
};
use clumsy_tensor::{
    Device,
    Result,
};

/// Words on the owner.
pub(crate) enum Words {
    Host(Vec<u32>),
    #[cfg(any(feature = "cuda", feature = "hip"))]
    Device(crate::buffer::Buffer),
}
/// Bytes on the owner; the host's are in eight-byte words, so values of any
/// width the entries store sit at their alignment, as on a device.
pub(crate) enum Bytes {
    Host {
        words: Vec<u64>,
        len: usize,
    },
    #[cfg(any(feature = "cuda", feature = "hip"))]
    Device(crate::buffer::Buffer),
}
/// What keeps an address valid until its launch is submitted: nothing on the
/// host, the buffer's stream-ordering guard on a device.
pub(crate) enum Hold<'a> {
    Host(core::marker::PhantomData<&'a ()>),
    // Held for its drop, never read.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    Device {
        _guard: crate::buffer::Guard<'a>,
    },
}

/// The error for an owner this build has no backend for.
pub(crate) fn unsupported<T>(device: &Device) -> Result<T> {
    anyhow::bail!("{device:?} is not an enabled backend of clumsy-misc")
}
/// The bytes of values that have no padding.
pub(crate) fn bytes_of<T: MemoryValue>(values: &[T]) -> &[u8] {
    // A memory value has no padding or uninitialized bytes; the slice covers exactly the values.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) }
}
/// The values whose bytes these are, however the bytes are aligned.
pub(crate) fn values_of<T: MemoryValue>(bytes: &[u8]) -> Result<Vec<T>> {
    anyhow::ensure!(
        bytes.len().is_multiple_of(size_of::<T>()),
        "{} bytes are not whole values of {} bytes",
        bytes.len(),
        size_of::<T>()
    );
    // Every byte pattern of the download is a value the entries stored.
    Ok(bytes
        .chunks_exact(size_of::<T>())
        .map(|chunk| unsafe { chunk.as_ptr().cast::<T>().read_unaligned() })
        .collect())
}

impl Words {
    /// `words` the entries write before they read; zero on the host.
    pub(crate) fn new(device: &Device, words: usize) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Host(vec![0; words])),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            device => Ok(Self::Device(crate::buffer::Buffer::new(
                device,
                words * size_of::<u32>(),
            )?)),
            #[allow(unreachable_patterns)]
            other => unsupported(other),
        }
    }
    /// A copy of `words` on the owner.
    pub(crate) fn upload(device: &Device, words: &[u32]) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Host(words.to_vec())),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            device => Ok(Self::Device(crate::buffer::Buffer::upload(device, bytes_of(words))?)),
            #[allow(unreachable_patterns)]
            other => unsupported(other),
        }
    }
    /// `words` copies of `word` on the owner.
    pub(crate) fn filled(device: &Device, word: u32, words: usize) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Host(vec![word; words])),
            other => Self::upload(other, &vec![word; words]),
        }
    }
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Host(words) => words.len(),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Device(buffer) => buffer.len() / size_of::<u32>(),
        }
    }
    /// Address for reads, with what keeps it valid.
    pub(crate) fn read(&self) -> (Global<u32>, Hold<'_>) {
        match self {
            Self::Host(words) => (Global::from(words.as_slice()), Hold::Host(core::marker::PhantomData)),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Device(buffer) => {
                let (address, guard) = buffer.read();
                (Global::new(address as *const u32), Hold::Device { _guard: guard })
            }
        }
    }
    /// Address for writes, with what keeps it valid.
    pub(crate) fn write(&mut self) -> (Global<u32, ReadWrite>, Hold<'_>) {
        match self {
            Self::Host(words) => (
                Global::from(words.as_mut_slice()),
                Hold::Host(core::marker::PhantomData),
            ),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Device(buffer) => {
                let (address, guard) = buffer.write();
                (Global::new_mut(address as *mut u32), Hold::Device { _guard: guard })
            }
        }
    }
    /// Every word, waiting for the owner's earlier work.
    /// # Safety
    /// Every word has a successfully submitted initialization.
    pub(crate) unsafe fn download(&self) -> Result<Vec<u32>> {
        match self {
            Self::Host(words) => Ok(words.clone()),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Device(buffer) => crate::sort::words_of(&unsafe { buffer.download()? }, self.len()),
        }
    }
}
impl Bytes {
    /// `bytes` the entries write before they read; zero on the host.
    pub(crate) fn new(device: &Device, bytes: usize) -> Result<Self> {
        match device {
            Device::Cpu => Ok(Self::Host {
                words: vec![0; bytes.div_ceil(size_of::<u64>())],
                len: bytes,
            }),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            device => Ok(Self::Device(crate::buffer::Buffer::new(device, bytes)?)),
            #[allow(unreachable_patterns)]
            other => unsupported(other),
        }
    }
    /// A copy of `bytes` on the owner.
    pub(crate) fn upload(device: &Device, bytes: &[u8]) -> Result<Self> {
        match device {
            Device::Cpu => {
                let mut host = Self::new(device, bytes.len())?;
                {
                    let (target, _hold) = host.write();
                    // The words hold at least `bytes.len()` bytes and nothing else refers to them yet.
                    unsafe {
                        core::ptr::copy_nonoverlapping(bytes.as_ptr(), target.as_mut_ptr(), bytes.len());
                    }
                }
                Ok(host)
            }
            #[cfg(any(feature = "cuda", feature = "hip"))]
            device => Ok(Self::Device(crate::buffer::Buffer::upload(device, bytes)?)),
            #[allow(unreachable_patterns)]
            other => unsupported(other),
        }
    }
    /// A copy of `values` on the owner, as their bytes.
    pub(crate) fn upload_values<T: MemoryValue>(device: &Device, values: &[T]) -> Result<Self> {
        Self::upload(device, bytes_of(values))
    }
    /// Address for reads, with what keeps it valid.
    pub(crate) fn read(&self) -> (Global<u8>, Hold<'_>) {
        match self {
            Self::Host { words, .. } => (
                Global::from(words.as_slice()).cast::<u8>(),
                Hold::Host(core::marker::PhantomData),
            ),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Device(buffer) => {
                let (address, guard) = buffer.read();
                (Global::new(address as *const u8), Hold::Device { _guard: guard })
            }
        }
    }
    /// Address for writes, with what keeps it valid.
    pub(crate) fn write(&mut self) -> (Global<u8, ReadWrite>, Hold<'_>) {
        match self {
            Self::Host { words, .. } => (
                Global::from(words.as_mut_slice()).cast::<u8>(),
                Hold::Host(core::marker::PhantomData),
            ),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Device(buffer) => {
                let (address, guard) = buffer.write();
                (Global::new_mut(address as *mut u8), Hold::Device { _guard: guard })
            }
        }
    }
    /// Every byte, waiting for the owner's earlier work.
    /// # Safety
    /// Every byte has a successfully submitted initialization.
    pub(crate) unsafe fn download(&self) -> Result<Vec<u8>> {
        match self {
            Self::Host { words, len } => Ok(bytes_of(words)[..*len].to_vec()),
            #[cfg(any(feature = "cuda", feature = "hip"))]
            Self::Device(buffer) => unsafe { buffer.download() },
        }
    }
    /// Every value, waiting for the owner's earlier work.
    /// # Safety
    /// Every byte has a successfully submitted initialization.
    pub(crate) unsafe fn download_values<T: MemoryValue>(&self) -> Result<Vec<T>> {
        values_of(&unsafe { self.download()? })
    }
}

/// Run `kernel` over `args` on `device`: dispatched on the CPU owner, launched
/// on a GPU owner (a plan that skips is no work, not a failure).
/// # Safety
/// The entry's contract holds for the addresses in `args`, which belong to
/// `device`, and their holds live through this call.
pub(crate) unsafe fn run<A: Copy>(device: &Device, kernel: &TypedKernel<A, ()>, args: A) -> Result<()> {
    match device {
        Device::Cpu => {
            unsafe { kernel.dispatch(args) };
            Ok(())
        }
        #[cfg(any(feature = "cuda", feature = "hip"))]
        device => {
            let _decision = unsafe { device.launch(&crate::MISC, kernel, &args, &())? };
            Ok(())
        }
        #[allow(unreachable_patterns)]
        other => unsupported(other),
    }
}
