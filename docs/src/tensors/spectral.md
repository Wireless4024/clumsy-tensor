# Real Fourier transforms and audio framing

`clumsy_tensor::spectral` implements bounded F32 real FFT and short-time Fourier
transform operations with one shared CPU/CUDA/HIP algorithm. Complex values are
interleaved real/imaginary pairs in a final size-two F32 axis; this does not add a
complex dtype. `clumsy_nn::spectral` re-exports the same API.

```rust,ignore
use clumsy_tensor::spectral::{RfftPlan, StftConfig, PadMode, hann_window, power};

let plan = RfftPlan::new(400, &device).await?;
let window = hann_window(400, true, &device).await?;
let spectrum = plan.stft(&waveform, &window, StftConfig {
    hop_length: 160,
    center: true,
    pad_mode: PadMode::Reflect,
}).await?;
let power_spectrum = power(&spectrum).await?;
```

## Shapes and checked limits

| Operation | Shape |
| --- | --- |
| `plan.rfft` | `[N]` → `[N/2+1,2]`; `[B,N]` → `[B,N/2+1,2]` |
| `plan.stft` | `[L]` → `[N/2+1,T,2]`; `[B,L]` → `[B,N/2+1,T,2]` |
| `magnitude` / `power` | Final size-two complex axis is removed; result is dense F32 |
| `hann_window(N, periodic, device)` | F32 `[N]`, generated on the selected owner |

FFT lengths must be 2–1024 and factor entirely into twos and fives. Radix four
combines pairs of twos; length 400 uses `[4,4,5,5]`. Unsupported primes are
rejected without a quadratic fallback. Window length is 1–1024; length one is
unity. A periodic window does not repeat the final endpoint.

STFT hop must be positive. With centered framing, padding is `N/2` on each
side. Reflection requires more source samples than that padding, and excludes
the boundary sample when reflecting. Constant padding supplies zeros. The
generic transform retains every complete frame, including the final frame used
by standard centered STFT; model-specific frame removal belongs to its processor.
Inputs may have checked strides/nonzero origins, and all operands must share
the same device owner. Shape/stride products and allocation extents are checked
before dispatch. Capture and recorded-gradient paths are unsupported.

The plan owns host-constructed twiddle constants transferred once to its owner.
Waveforms are not copied to the host for FFT execution. CPU and native entries
call the same Stockham stages. Each native block uses 128 threads and `4*N` F32
scratch values; a 400-point transform therefore needs 6400 shared bytes.
DC and even-length Nyquist imaginary outputs are zero.

`magnitude` uses the selected F32 hypot leaf. `power` performs that rounded
magnitude then square, matching the intended complex-absolute power contract.
The Whisper frontend exposes those two boundaries separately. F32 `log10`
has a direct scalar/native leaf; it is not implemented as `ln(x)/ln(10)`.

The transforms are forward-only and unnormalized. They do not provide inverse
transforms, arbitrary primes, complex-input FFT, streaming overlap state, audio
resampling or codec decoding. `clumsy-tensor/tests/spectral.rs` checks the same
reference contract on the CPU and, as ignored tests that need rebuilt NN and
unary images, on CUDA and HIP; shared source alone does not qualify HIP.
