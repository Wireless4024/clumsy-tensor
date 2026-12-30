//! Forward-only F32 real transforms and configurable short-time framing.
//! Results have a final `[real, imaginary]` F32 axis. [`Tensor::view_as_complex`]
//! exposes the same bins as C64 without copying.
//! Vulkan SPIR-V transforms need 128 invocations and 16 KiB of shared storage
//! per workgroup. Magnitude and power also require shader Float64 for hypot.
use crate::operation::{
    creation,
    kernel::Kernel,
};
use crate::{
    DType,
    Device,
    DeviceRef,
    LayoutError,
    Result,
    Tensor,
    TensorError,
    ValueSpec,
};
use anyhow::ensure;
use clumsy_compute::{
    memory::Global,
    spectral::{
        self,
        MAX_STAGES,
    },
};
use clumsy_kernels::nn::spectral::{
    PowerArgs,
    TransformArgs,
    clumsy_complex_power_f32,
    clumsy_rfft_stft_f32,
};

/// Padding applies only to centered STFT. Reflection excludes the edge value;
/// constant padding inserts zeros. No padding allocation is materialized.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PadMode {
    Reflect,
    Constant,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StftConfig {
    pub hop_length: usize,
    pub center: bool,
    pub pad_mode: PadMode,
}

/// A bounded unnormalized transform plan, retaining its F32 twiddle table on
/// one execution owner. Lengths 2..=1024 composed of factors two and five are
/// supported; unsupported factors return an error rather than a direct DFT.
pub struct RfftPlan {
    n_fft: usize,
    radices: [u32; MAX_STAGES],
    stages: usize,
    twiddles: Tensor,
}

impl RfftPlan {
    pub async fn new(n_fft: usize, device: &Device) -> Result<Self> {
        crate::capture::reject("spectral plan construction during capture is not implemented")?;
        let (radices, stages) = spectral::factors(n_fft)
            .ok_or_else(|| anyhow::anyhow!("RFFT length must be 2..=1024 with only factors two and five"))?;
        let mut values = vec![0.0f32; 2 * n_fft];
        values[0] = 1.0;
        for k in 1..=n_fft / 2 {
            let angle = -core::f64::consts::TAU * k as f64 / n_fft as f64;
            let (sin, cos) = angle.sin_cos();
            let (real, imag) = if n_fft.is_multiple_of(2) && k == n_fft / 2 {
                (-1.0, 0.0)
            } else if n_fft.is_multiple_of(4) && k == n_fft / 4 {
                (0.0, -1.0)
            } else {
                (cos as f32, sin as f32)
            };
            values[2 * k] = real;
            values[2 * k + 1] = imag;
            if n_fft - k != k {
                values[2 * (n_fft - k)] = real;
                values[2 * (n_fft - k) + 1] = -imag;
            }
        }
        let twiddles = Tensor::from_vec(values, &[n_fft, 2])?.to_device(device).await?;
        Ok(Self {
            n_fft,
            radices,
            stages,
            twiddles,
        })
    }

    pub fn n_fft(&self) -> usize {
        self.n_fft
    }
    pub fn device(&self) -> DeviceRef<'_> {
        self.twiddles.device()
    }

    /// Transform F32 `[N]` or `[batch,N]`, retaining `N/2+1` complex bins in
    /// a dense final size-two axis. Reads strides/origins without packing. Input
    /// and plan must share an owner. No normalization, VJP, JVP or capture.
    pub async fn rfft(&self, input: &Tensor) -> Result<Tensor> {
        validate(input, "rfft")?;
        ensure!((1..=2).contains(&input.rank()), "rfft input must have rank one or two");
        ensure!(
            input.layout().dim(input.rank() - 1) == self.n_fft,
            "rfft input length differs from plan"
        );
        let output = self
            .transform(
                input,
                None,
                StftConfig {
                    hop_length: self.n_fft,
                    center: false,
                    pad_mode: PadMode::Constant,
                },
            )
            .await?;
        let mut shape = input.shape();
        *shape.last_mut().expect("checked rank") = self.n_fft / 2 + 1;
        shape.push(2);
        output.reshape(&shape)
    }

    /// STFT of F32 `[samples]` or `[batch,samples]` with a F32 `[N]` window.
    /// Returns dense `[bins,frames,2]` or `[batch,bins,frames,2]`, including the
    /// last complete frame. The window has exactly N values, with no implicit
    /// extension. Centering adds N/2 positions per side; reflection requires
    /// that padding be shorter than the source. All inputs share the plan owner.
    pub async fn stft(&self, audio: &Tensor, window: &Tensor, config: StftConfig) -> Result<Tensor> {
        validate(window, "stft")?;
        ensure!(
            window.shape() == [self.n_fft],
            "STFT window must have exactly n_fft values"
        );
        ensure!(
            window.device().same_device(&self.device()),
            "STFT window and plan must share an owner"
        );
        self.transform(audio, Some(window), config).await
    }

    async fn transform(&self, audio: &Tensor, window: Option<&Tensor>, config: StftConfig) -> Result<Tensor> {
        validate(audio, "stft")?;
        ensure!((1..=2).contains(&audio.rank()), "STFT audio must have rank one or two");
        ensure!(
            audio.device().same_device(&self.device()),
            "STFT input and plan must share an owner"
        );
        ensure!(config.hop_length != 0, "STFT hop length must be positive");
        let batched = audio.rank() == 2;
        let samples = audio.layout().dim(audio.rank() - 1);
        let batches = if batched { audio.layout().dim(0) } else { 1 };
        let padding = if config.center { self.n_fft / 2 } else { 0 };
        let reflect = config.center && config.pad_mode == PadMode::Reflect;
        ensure!(samples != 0, "STFT requires a nonempty sample axis");
        ensure!(
            !reflect || padding < samples,
            "STFT reflection padding must be shorter than the signal"
        );
        let padded = samples
            .checked_add(padding)
            .and_then(|v| v.checked_add(padding))
            .ok_or(LayoutError::ArithmeticOverflow)?;
        ensure!(padded >= self.n_fft, "STFT input is shorter than an unpadded frame");
        let frames = (padded - self.n_fft) / config.hop_length + 1;
        let bins = self.n_fft / 2 + 1;
        let shape = if batched {
            vec![batches, bins, frames, 2]
        } else {
            vec![bins, frames, 2]
        };
        let owner = self.device().to_owned();
        let kernel = Kernel::new(&owner, &clumsy_kernels::NN, &clumsy_rfft_stft_f32::TYPED);
        let source_strides = if batches == 0 {
            [0, 0]
        } else {
            [
                if batched { audio.layout().stride(0) as u64 } else { 0 },
                audio.layout().stride(audio.rank() - 1) as u64,
            ]
        };
        // SAFETY: validated frames read the strided signal, N window values
        // and 2*N twiddle scalars. Each writes both components of every bin.
        // RFFT never reads its window, but shaders still need a bound view.
        let [output] = unsafe {
            kernel
                .allocate(
                    &[audio, window.unwrap_or(audio), &self.twiddles],
                    [ValueSpec::dense::<f32>(&shape, owner.clone())?],
                    &[],
                    &(),
                    |inputs, outputs, _| {
                        Ok(TransformArgs {
                            source: Global::new(inputs[0].dense::<f32>()?),
                            window: Global::new(inputs[1].dense::<f32>()?),
                            twiddles: Global::new(inputs[2].dense::<f32>()?),
                            output: Global::new_mut(outputs[0].dense::<f32>()?),
                            n_fft: self.n_fft as u64,
                            batches: batches as u64,
                            samples: samples as u64,
                            frames: frames as u64,
                            hop: config.hop_length as u64,
                            padding: padding as u64,
                            source_strides,
                            window_stride: window.map_or(0, |w| w.layout().stride(0) as u64),
                            radices: self.radices,
                            stages: self.stages as u32,
                            reflect: u32::from(reflect),
                            windowed: u32::from(window.is_some()),
                        })
                    },
                )
                .await?
        };
        Ok(output)
    }
}

fn validate(input: &Tensor, operation: &'static str) -> Result<()> {
    input.storage().require_dense(operation)?;
    if input.dtype() != DType::F32 {
        return Err(TensorError::UnsupportedOperation {
            operation,
            dtype: input.dtype(),
        }
        .into());
    }
    if crate::autograd::recording() && input.requires_grad() {
        return Err(TensorError::BackwardNotSupported { operation }.into());
    }
    crate::capture::reject("spectral capture is not implemented")?;
    Ok(())
}

/// Complex absolute value using the ordinary F32 hypot leaf. Input rank is
/// two through four and its final dimension is two. Output is dense and removes
/// that final dimension, preserving every preceding extent. Forward only.
pub async fn magnitude(spectrum: &Tensor) -> Result<Tensor> {
    complex_values(spectrum, false).await
}

/// Complex abs followed by a F32 square. Unlike re²+im², this preserves the
/// magnitude's intermediate rounding. Shape/layout contract matches magnitude.
pub async fn power(spectrum: &Tensor) -> Result<Tensor> {
    complex_values(spectrum, true).await
}

async fn complex_values(input: &Tensor, squared: bool) -> Result<Tensor> {
    validate(input, "complex magnitude")?;
    ensure!(
        (2..=4).contains(&input.rank()) && input.layout().dim(input.rank() - 1) == 2,
        "complex magnitude needs rank two through four with final dimension two"
    );
    let mut shape = input.shape();
    shape.pop();
    let mut dims = [1usize; 3];
    let mut strides = [0u64; 4];
    let lead = 4 - input.rank();
    for axis in 0..input.rank() {
        strides[lead + axis] = if input.numel() == 0 {
            0
        } else {
            input.layout().stride(axis) as u64
        };
        if axis + 1 < input.rank() {
            dims[lead + axis] = input.layout().dim(axis);
        }
    }
    let owner = input.device().to_owned();
    let kernel = Kernel::new(&owner, &clumsy_kernels::NN, &clumsy_complex_power_f32::TYPED);
    // SAFETY: the checked complex view covers both strided components of
    // each pair. The kernel writes one scalar per pair to the fresh output.
    let [output] = unsafe {
        kernel
            .allocate(
                &[input],
                [ValueSpec::dense::<f32>(&shape, owner.clone())?],
                &[],
                &(),
                |inputs, outputs, _| {
                    Ok(PowerArgs {
                        source: Global::new(inputs[0].dense::<f32>()?),
                        output: Global::new_mut(outputs[0].dense::<f32>()?),
                        batches: dims[0] as u64,
                        bins: dims[1] as u64,
                        frames: dims[2] as u64,
                        source_strides: strides,
                        squared: u32::from(squared),
                    })
                },
            )
            .await?
    };
    Ok(output)
}

/// Periodic or symmetric F32 Hann window. The arithmetic sequence is arange,
/// multiply by 2*pi/denominator, cos, multiply by -0.5, add 0.5 on the selected
/// owner. Length one is unity; no endpoint is duplicated for a periodic window.
pub async fn hann_window(length: usize, periodic: bool, device: &Device) -> Result<Tensor> {
    ensure!(
        length != 0 && length <= spectral::MAX_FFT_LEN,
        "Hann length must be 1..=1024"
    );
    if length == 1 {
        return creation::full(1f32, &[1], device).await;
    }
    let denominator = if periodic { length } else { length - 1 };
    creation::arange(0.0f32, length as f32, 1.0, device)
        .await?
        .mul_scalar((core::f64::consts::TAU / denominator as f64) as f32)
        .await?
        .cos()
        .await?
        .mul_scalar(-0.5f32)
        .await?
        .add_scalar(0.5f32)
        .await
}
