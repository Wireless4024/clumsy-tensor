//! Device discovery does not construct an execution owner or load kernels.
use super::Device;
use crate::Result;
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_gpu_driver::DeviceOptions;
use std::{
    fmt,
    str::FromStr,
};

/// A native physical-device selection, independent of an execution owner's identity.
/// GPU ordinals accept `cuda:0` or `cuda(0)` (likewise for `hip`).
/// Bare GPU names select ordinal zero; Display uses the parenthesized form.
/// Registered providers use [`Device::from_str`] and keep their opaque arguments
/// outside this native hardware-discovery descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceSelector {
    Cpu,
    Cuda(usize),
    Hip(usize),
}
impl fmt::Display for DeviceSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(ordinal) => write!(f, "cuda({ordinal})"),
            Self::Hip(ordinal) => write!(f, "hip({ordinal})"),
        }
    }
}
impl FromStr for DeviceSelector {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        let value = value.trim();
        if value == "cpu" {
            return Ok(Self::Cpu);
        }
        let indexed = if let Some((backend, number)) = value.split_once('(') {
            Some((
                backend,
                number
                    .strip_suffix(')')
                    .context("device selector requires a closing ')'")?,
            ))
        } else {
            value.split_once(':')
        };
        let (backend, ordinal) = if let Some((backend, number)) = indexed {
            ensure!(
                !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()),
                "device ordinal must be a nonnegative decimal integer"
            );
            (
                backend,
                number.parse::<usize>().context("device ordinal is out of range")?,
            )
        } else {
            (value, 0)
        };
        match backend {
            "cuda" => Ok(Self::Cuda(ordinal)),
            "hip" => Ok(Self::Hip(ordinal)),
            _ => bail!("unknown device selector {value:?}; expected cpu, cuda:N or hip:N (or a parenthesized ordinal)"),
        }
    }
}
impl DeviceSelector {
    /// Whether this backend was compiled into Tensor. This does not check driver
    /// or device availability, validate an ordinal, or construct an owner.
    pub const fn is_compiled(self) -> bool {
        match self {
            Self::Cpu => true,
            Self::Cuda(_) => cfg!(feature = "cuda"),
            Self::Hip(_) => cfg!(feature = "hip"),
        }
    }

    /// Explicit startup selection using the optional CLUMSY_KERNEL_IMAGES
    /// directory. Ordinary open/parse constructors do not read that variable;
    /// GPU constructors read `CLUMSY_GPU_COMPLETION` once.
    pub fn open_with_env_images(self) -> Result<Device> {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if matches!(self, Self::Cuda(_) | Self::Hip(_))
            && let Some(directory) = std::env::var_os("CLUMSY_KERNEL_IMAGES")
        {
            let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))
                .context("read CLUMSY_KERNEL_IMAGES")?;
            return self.open_with_images(images);
        }
        self.open()
    }
    /// Read the optional CLUMSY_KERNEL_IMAGES directory while using explicit
    /// completion options. This never reads `CLUMSY_GPU_COMPLETION`.
    pub fn open_with_env_images_and_options(self, options: DeviceOptions) -> Result<Device> {
        #[cfg(any(feature = "cuda", feature = "hip"))]
        if matches!(self, Self::Cuda(_) | Self::Hip(_))
            && let Some(directory) = std::env::var_os("CLUMSY_KERNEL_IMAGES")
        {
            let images = clumsy_kernels::Image::from_directory(std::path::Path::new(&directory))
                .context("read CLUMSY_KERNEL_IMAGES")?;
            return self.open_with_images_and_options(images, options);
        }
        self.open_with_options(options)
    }
    /// Construct a fresh execution owner. Clone its Device to share queued work.
    /// GPU owners read `CLUMSY_GPU_COMPLETION` once; CPU ignores it.
    pub fn open(self) -> Result<Device> {
        match self {
            Self::Cpu => Ok(Device::Cpu),
            Self::Cuda(ordinal) => {
                #[cfg(feature = "cuda")]
                {
                    Device::cuda(ordinal)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = ordinal;
                    bail!("CUDA backend is disabled; enable the clumsy-tensor cuda feature")
                }
            }
            Self::Hip(ordinal) => {
                #[cfg(feature = "hip")]
                {
                    Device::hip(ordinal)
                }
                #[cfg(not(feature = "hip"))]
                {
                    let _ = ordinal;
                    bail!("HIP backend is disabled; enable the clumsy-tensor hip feature")
                }
            }
        }
    }
    /// Construct a fresh owner with immutable GPU options, bypassing the completion
    /// environment setting. CPU ignores these options and retains no GPU state.
    pub fn open_with_options(self, options: DeviceOptions) -> Result<Device> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ordinal) => Device::cuda_with_options(ordinal, options),
            #[cfg(feature = "hip")]
            Self::Hip(ordinal) => Device::hip_with_options(ordinal, options),
            other => {
                let _ = options;
                other.open()
            }
        }
    }
    /// Construct a lazy GPU owner that prefers these prebuilt images for its exact
    /// target; CPU ignores them.
    /// GPU owners read `CLUMSY_GPU_COMPLETION` once; CPU ignores it.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub fn open_with_images(self, images: Vec<clumsy_kernels::Image>) -> Result<Device> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ordinal) => Device::cuda_with_images(ordinal, images),
            #[cfg(feature = "hip")]
            Self::Hip(ordinal) => Device::hip_with_images(ordinal, images),
            other => other.open(),
        }
    }
    /// Prefer prebuilt images while using explicit completion options. CPU
    /// ignores the images and retains no GPU completion state.
    #[cfg(any(feature = "cuda", feature = "hip"))]
    pub fn open_with_images_and_options(
        self,
        images: Vec<clumsy_kernels::Image>,
        options: DeviceOptions,
    ) -> Result<Device> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(ordinal) => Device::cuda_with_images_and_options(ordinal, images, options),
            #[cfg(feature = "hip")]
            Self::Hip(ordinal) => Device::hip_with_images_and_options(ordinal, images, options),
            other => other.open_with_options(options),
        }
    }
}
/// Shared discovery infrastructure; Tensor supplies its CPU and native selectors.
pub type DeviceInfo = clumsy_gpu_driver::DeviceInfo<DeviceSelector>;
pub type DeviceListing = clumsy_gpu_driver::DeviceListing<DeviceSelector>;
impl Device {
    /// Enumerate CPU and each enabled GPU backend without constructing execution
    /// owners. A missing driver is reported alongside other available devices.
    pub fn list() -> DeviceListing {
        #[allow(unused_mut)]
        let mut listing = DeviceListing {
            devices: vec![DeviceInfo {
                selector: DeviceSelector::Cpu,
                name: format!("CPU ({})", std::env::consts::ARCH),
                target: None,
                total_memory_bytes: None,
                sensor: None,
                integrated: false,
            }],
            unavailable: Vec::new(),
        };
        #[cfg(feature = "cuda")]
        listing.append("cuda", super::CudaDevice::list());
        #[cfg(feature = "hip")]
        listing.append("hip", super::HipDevice::list());
        listing
    }
    /// Select CLUMSY_DEVICE (cpu by default). GPU names accept an optional
    /// decimal ordinal: cuda, cuda(0), hip(0). On native `dynamic` builds, linked
    /// provider names accept opaque parenthesized arguments, passed unchanged.
    /// A semicolon-separated list such as `cuda(0);hip(0);cpu` tries candidates
    /// in order and stops at the first successful open. Semicolons inside
    /// balanced provider parentheses are not separators. A value with unmatched
    /// parentheses stays one selector, preserving opaque provider arguments.
    /// A top-level semicolon in balanced text selects list syntax, even when
    /// direct parsing could also treat that text as one provider's arguments.
    /// CPU fallback must be explicit;
    /// exhaustion reports every attempted candidate and its error chain.
    /// Quote lists in shell assignments. Later loading/execution failures do
    /// not trigger fallback.
    ///
    /// This explicit startup helper prints discovery and exits successfully
    /// when CLUMSY_DEVICE_LIST=1,
    /// before parsing CLUMSY_DEVICE or constructing an execution owner.
    /// CLUMSY_AUTO_TRANSFER=1 arms the calling thread's permission through
    /// [`crate::transfer::auto_transfer_from_env`] before the owner is opened.
    /// Explicit constructors and ordinary tensor operations do not read these
    /// environment variables or exit the process.
    pub fn from_env() -> Result<Self> {
        if std::env::var_os("CLUMSY_DEVICE_LIST").is_some_and(|value| value == "1") {
            use std::io::Write;
            let mut stdout = std::io::stdout().lock();
            write!(stdout, "{}", Self::list())?;
            stdout.flush()?;
            std::process::exit(0);
        }
        crate::transfer::auto_transfer_from_env()?;
        let value = match std::env::var("CLUMSY_DEVICE") {
            Ok(value) => value,
            Err(std::env::VarError::NotPresent) => "cpu".into(),
            Err(error) => return Err(error).context("read CLUMSY_DEVICE"),
        };
        open_environment_selection(&value).context("open CLUMSY_DEVICE")
    }
}
impl FromStr for Device {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        open_selection(value, false)
    }
}

fn open_environment_selection(value: &str) -> Result<Device> {
    // Opaque provider arguments can contain unmatched parentheses. Only balanced
    // text uses list syntax; otherwise the ordinary opener receives it unchanged.
    let mut depth = 0usize;
    let mut start = 0;
    let mut candidates = Vec::new();
    for (index, character) in value.char_indices() {
        match character {
            '(' => depth += 1,
            ')' => {
                let Some(parent) = depth.checked_sub(1) else {
                    return open_selection(value, true);
                };
                depth = parent;
            }
            ';' if depth == 0 => {
                candidates.push(&value[start..index]);
                start = index + 1;
            }
            _ => {}
        }
    }
    if depth != 0 || candidates.is_empty() {
        return open_selection(value, true);
    }
    candidates.push(&value[start..]);
    let mut failures = String::new();
    for candidate in candidates {
        match open_selection(candidate, true) {
            Ok(device) => return Ok(device),
            Err(error) => {
                use std::fmt::Write;
                writeln!(failures, "  {:?}: {error:#}", candidate.trim())?;
            }
        }
    }
    bail!("no requested device could be opened:\n{failures}")
}

fn open_selection(value: &str, env_images: bool) -> Result<Device> {
    let value = value.trim();
    let name = value.split(['(', ':']).next().unwrap_or(value).trim();
    // Preserve native parse/disabled-driver errors and avoid constructing the
    // dynamic registry for any built-in selection, including malformed ones.
    if matches!(name, "cpu" | "cuda" | "hip") {
        let selector = value.parse::<DeviceSelector>()?;
        return if env_images {
            selector.open_with_env_images()
        } else {
            selector.open()
        };
    }
    #[cfg(all(feature = "dynamic", not(target_arch = "wasm32")))]
    {
        let (name, arguments) = if let Some((name, tail)) = value.split_once('(') {
            (
                name,
                tail.strip_suffix(')')
                    .context("device selector requires a closing ')'")?,
            )
        } else {
            (value, "")
        };
        Device::dynamic(name, arguments)
    }
    #[cfg(any(not(feature = "dynamic"), target_arch = "wasm32"))]
    value.parse::<DeviceSelector>()?.open()
}
