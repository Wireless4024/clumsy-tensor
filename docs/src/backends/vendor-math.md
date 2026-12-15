# Opt-in GPU vendor math

`vendor-math` selects ordinary CUDA libdevice or HIP OCML implementations for
F32/F64 `exp`, `expm1`, `log`, `sin`, `cos`, `tanh`, `erf`, `erfc`, real-exponent
`pow`, and `rsqrt`, plus default Full F64 `sqrt`. General unary operations,
native activations, normal CDF, ELU, and compound kernels such as softmax reuse
the shared selection. Their formulas, working dtype, and narrowing do not change.

This feature is off by default. Without vendor math, the native F32 activation
exponential uses the built-in libm adapter on CUDA/HIP. General CUDA F32
exp/sin/cos/tanh keep their dedicated evaluators; see the
[operation routing table](../features/clumsy-compute.md#routing).
No vendor implementation or extracted coefficient table is reproduced in Rust.
The installed SDK supplies vendor code through bitcode linking only.

Narrow operations inherit their existing F32 working-precision evaluator and conversion policy.
The public `clumsy_compute::math::erf_f32(f32) -> f32` entrypoint hides the
CUDA `__nv_erff` / AMD `__ocml_erf_f32` symbols behind ordinary Rust wrappers.
F32 normal CDF and full GELU retain their `erfc` formulas, now using vendor erfc.
ELU still uses `alpha * expm1(x)`, not `alpha * (exp(x)-1)`, and shares the vendor
leaf with public `math::expm1_f32`. Native Tanh uses vendor tanh rather than the
separate hardware approximation. Accurate activation formulas are retained;
their general exp/tanh calls share vendor selection, while explicitly bounded
compensated evaluators remain separate.

CPU, bounded RNG helpers, basic arithmetic, rounding, and division
policies retain their existing behavior. F32 Full sqrt already uses the native
sqrt intrinsic. Explicit approximate sqrt/reciprocal policies and an explicit
F64 sqrt `Software`/`Native` execution override remain authoritative. Default
`Rsqrt(Policy::Full)` uses the actual vendor reciprocal-square-root function,
not `1 / sqrt(x)`. `Rsqrt(Policy::Approx)` explicitly selects CUDA's hardware
seed; unsupported approximate backends retain Full. Normalization pins Full.
Native GELU/QuickGELU retain their existing logistic evaluation formulas; vendor
selection alone is not a promise of ATen operation-sequence or bitwise parity.
Enabling it on a host-only build does not require either GPU SDK. It is available
on `clumsy-compute`, the ten built-in device-family packages, `clumsy-kernels`,
`clumsy-tensor`, `clumsy-nn`, `clumsy-transformer`, `clumsy-inference`, and
`clumsy-tensor-benchmark`. Selecting `cuda`, `hip` or both on the transformer
or inference crate does not enable vendor math.

## CUDA

The compute fixture script below uses the prebuilt
[device flag query](../kernels/build-configuration.md#device-compiler-flags).
Prepare it once with `cargo build --release --locked -p xtask --target-dir target`.

```sh
CLUMSY_CUDA_PORTABLE_MATH=0 cargo test --locked -p clumsy-tensor --features cuda,vendor-math \
  --test unary_math --test activation_unswitch -- --ignored
CLUMSY_CUDA_PORTABLE_MATH=0 python3 clumsy-compute/tests/build_activations.py --vendor-math
```

The compute-only build checks pre-link LLVM calls through the production unary
owners, then links and assembles them. Run it without `--vendor-math` to check
the fallback selection. Tensor tests exercise the built-in device images;
default-only polynomial/one-ULP tests are not vendor-library contracts.

The CUDA SDK location uses the first nonempty [SDK root alias](../getting-started/environment.md#visibility-and-sdk-roots),
defaulting to `/usr/local/cuda`; `CLUMSY_LIBDEVICE` overrides the exact `libdevice.10.bc` file. Missing
or unreadable bitcode fails the enabled device build rather than falling back.
The compute build script tracks the selected file as a Cargo rebuild input.

Set `CLUMSY_CUDA_PORTABLE_MATH=1` at build time to keep the portable NVPTX
leaves and skip linking libdevice even if the Cargo feature is enabled. HIP's
OCML selection and receipt checks are independent. Unset or `0` retains the
normal feature selection. This is a kernel build setting, not a server option.

The device calls ordinary `__nv_*` functions. These are library functions, not
new LLVM intrinsics: their implementations contain the vendor's NVVM operations.
Rust's existing NVPTX bitcode linker links and optimizes the installed library
with the Rust kernels. The transitive `link-arg` attribute carries the library
from compute into the final device image. No runtime library loading, compiler
wrapper, added LLVM plugin, or per-element dispatch is used.

## HIP

HIP's corresponding device math library is OCML. Build a vendor-math image
explicitly, then enable the matching host feature:

```sh
cargo xtask amdgpu --gfx gfx1201 --all-families --vendor-math
cargo test --locked -p clumsy-tensor --features hip,vendor-math \
  --test unary_math --test activation_unswitch -- --ignored
```

Use the processor for the intended device. A `hip` host build embeds every
built-in family, so the vendor-math set is built whole; `--family unary
--vendor-math` afterwards rebuilds one image of it. Vendor images
are published to `target/kernels/vendor-math/images/`. The matching host feature
selects this store; ordinary builds use `target/kernels/images/`. Building one mode does not overwrite
the other's conventional images. Existing explicit `CLUMSY_AMDGPU_<FAMILY>` and
`CLUMSY_KERNEL_BUNDLE` overrides remain authoritative: select matching images
when using them. A missing conventional image fails the host build; no
default-math image or CPU fallback takes its place.

For a downstream device package that forwards the `vendor-math` feature:

```sh
clumsy-kernels-artifact amdgpu --manifest-path kernels/Cargo.toml \
  --gfx gfx1201 --features vendor-math --out-dir artifacts/vendor-math
```

The shared HSA builder enables linker LTO for this feature. Rust and OCML bitcode
are optimized together by LLD, allowing vendor calls to inline. The existing
LLVM lowering plugin is independent: vendor math does not require its atomic
memory assumptions. Kernel `.kd` exports are synthesized during LTO, so the
link allows those late version-script definitions while retaining
`--no-undefined` and final HSA target/entry/wave validation.

The ROCm SDK location uses the first nonempty [SDK root alias](../getting-started/environment.md#visibility-and-sdk-roots),
defaulting to `/opt/rocm`; `CLUMSY_ROCM_BITCODE` overrides its `amdgcn/bitcode`
directory. The build links `ocml.bc`, finite-only **off**,
unsafe-math **off**, and the ISA control matching the explicit `gfx` target.
These are the external controls used by ROCm 7.2.4 OCML. No OCKL, wave/ABI-control
library, or host HIP library is needed by these leaves. A different SDK
with additional unresolved requirements fails linking; it is not silently
accepted. Direct custom AMD builds must supply the same linker-LTO settings;
the shared builder is the supported command for this path.

## Numerical and performance scope

This is a library selection, not permission for compiler fast-math, finite-only
assumptions, FP32 conversion, or a new FTZ mode. The enabled functions follow
the installed vendor's documented accuracy and special-value contract. They are
not promised bit-identical to the default Rust/libm path, and the default donor's
one-ULP targets must not be read as a universal vendor guarantee. GPU vendor math
uses each operation/dtype's reference budget. With the feature disabled,
built-in math is accepted as portable rather than required to reproduce vendor
rounding; affected comparisons use documented operation/dtype-specific portable
tolerances. This does not weaken primitive accuracy or special-value contracts.
See [portable math and vendor-reference compatibility](../kernels/math-functions.md#portable-math-and-vendor-reference-compatibility)
for the policy and the bounded BF16 SDPA allowance. Other reference thresholds,
including full-model and gradient checks, remain unchanged.

FP64 exponential retains the default evaluator in the subnormal/zero-output
tail. For example, CUDA 13.3 libdevice returns zero for `exp(-745)`, whereas
Clumsy's existing contract requires the smallest positive subnormal there.
Ordinary-range exponential still uses the vendor implementation.

Performance depends on the function, input range, device, toolkit, and compiler.
Linking vendor code enables the vendor implementation; it does not establish
that every operation becomes faster or matches an entire CUDA framework.
Forward-kernel timing and algorithm/derivative correctness remain separate.

References: [NVIDIA libdevice](https://docs.nvidia.com/cuda/libdevice-users-guide/),
[LLVM NVPTX/libdevice linking](https://llvm.org/docs/NVPTXUsage.html),
[ROCm device libraries](https://github.com/ROCm/llvm-project/tree/rocm-7.2.4/amd/device-libs),
and [Rust transitive link arguments](https://doc.rust-lang.org/unstable-book/language-features/link-arg-attribute.html).
