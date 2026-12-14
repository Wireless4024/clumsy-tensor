# Tensor vendor GEMM integration

## Scope and selection

The Tensor GEMM route supports optional cuBLASLt and hipBLASLt adapters.
The custom implementation is selected at build time by
`clumsy.gemm.mode=Alu|Mma`, with `Mma` as the default.

Selection order:

1. The existing FP32 bit-exact override selects the historical FP32 arithmetic.
2. An enabled vendor feature tries the matching storage/accumulator combination.
3. Unsupported vendor dtype, layout, alignment or algorithm uses the custom
   selector. `Mma` prefers a qualified native matrix kernel and otherwise uses
   ALU; `Alu` selects the storage-specific ALU kernel.

`Mma` does not enable reduced input precision. Full FP32 remains full FP32.
TF32 requires `Gemm { reduced_precision: true, ..Gemm::default() }`.
On AMD, that flag permits the existing full-FP32 fallback; it does not imply
gfx1201 TF32 hardware. Explicit low-level kernel exports retain their own
contracts and are not redirected by this setting.

```sh
# Custom implementations; omit vendor features for a direct comparison.
CLUMSY_CONFIG_SET='clumsy.gemm.mode=Alu' cargo build -p clumsy-tensor --features cuda,hip
CLUMSY_CONFIG_SET='clumsy.gemm.mode=Mma' cargo build -p clumsy-tensor --features cuda,hip

# Prefer the corresponding vendor library, retaining custom fallback.
cargo build -p clumsy-tensor --features cublaslt
cargo build -p clumsy-tensor --features hipblaslt
cargo build -p clumsy-tensor --features cublaslt,hipblaslt
```

Both features are also forwarded by `clumsy-tensor-benchmark`.
The setting is compile-time, not a runtime environment switch after compilation.
The existing configuration file and `CLUMSY_CONFIG_SET` mechanisms both apply.

## Scratch ownership

Operation `scalar_with_scratch`, packet scratch entry points, bound operations,
and FloatExpansion normalization now take the Memory handle by value:

```rust
unsafe fn scalar_with_scratch<M: Memory<Self::Scratch, Access = ReadWrite>>(
    &self, lhs: T, rhs: T, scratch: M,
) -> Self::Output;
```

Move the handle for one use; clone it when the same backing is reused.
No Copy bound was added. Primitive scratch remains zero-sized; local
MaybeUninit pointers are passed directly. Packet fallback clones the descriptor
for each scalar evaluation and reuses one backing region. Expansion scalar
operations consume the descriptor into their typed subregions.
The API continues to use Memory load/store/cast operations, including descriptors
that cannot expose a raw pointer. This change does not turn arbitrary large
expansions into hardware SIMD values.

## Supported routing

Ordinary `matmul_with` retains the same input/output storage dtype. The table
describes that route; explicit scaled-FP8 weight computation is described below.

| Storage / requested accumulator | NVIDIA cuBLASLt, SM89 | AMD hipBLASLt, gfx1201 |
| --- | --- | --- |
| FP64 / FP64 | Pedantic FP64 | Custom |
| FP32 / FP32 | Pedantic FP32 | Full FP32 |
| FP32 with TF32 permission / FP32 | Native FAST_TF32 | Full FP32 |
| FP16 / FP32 | Vendor | Vendor |
| FP16 / FP16 | Vendor only with matching accumulator metadata | Custom |
| BF16 / FP32 | Vendor | Vendor |
| E4M3 / FP32 | Vendor for qualified TN/aligned geometry | Vendor |
| E5M2 / FP32 | Custom for E5M2 x E5M2 | Vendor |
| Either FP8 / FP16 | Custom | Custom |

CUDA E4M3 currently requires the normalized vendor TN layout and 16-compatible
dimensions, leading dimensions and pointers. A row-major A and transposed B
view satisfies that layout in the current Tensor convention. CUDA provides a
separate valid FP16 C buffer with beta=0 and FP8 D. The C buffer is not read.
FAST_ACCUM remains disabled; it is not used as a half-accumulator selector.

CUDA algorithm selection checks numerical accumulator flags and rejects
split-K counts above one, preventing output-precision partial reductions from
silently changing the requested accumulation policy. FP8 accumulator flags
are checked independently of the known CUDA 13.6 input-type metadata quirk.

HIP uses its own vendor ABI types, standard gfx12 E4M3/E5M2 encodings,
and conservative 16-byte pointer alignment qualification. The current adapter
does not qualify half accumulation or FP64 Lt on gfx1201; this is not a claim
that every hipBLASLt version or AMD architecture lacks those combinations.

### Scaled-FP8 weight computation

`Tensor::matmul_fp8` quantizes dense F32/F16/BF16 activations at the matrix
boundary and keeps that dense output dtype. Its optional vendor route uses FP8
A/B descriptors and dense C/D descriptors with F32 accumulation. Eligible CUDA
E4M3FN and HIP standard E4M3FN/E5M2 products use Lt; CUDA E5M2-by-E5M2 and
unsupported geometry use the shared custom FP8 kernel. Standard HIP FP8 routing
is limited to gfx12/gfx950, without substituting gfx942 FNUZ encodings.

Each payload cursor advances by the fixed 16-byte header plus its logical view
offset. The scale pointer remains at the allocation base. Row-major adaptation
swaps the A/B operands and their corresponding scale pointers together. Cached
descriptors rebind both scale pointers on every enqueue; scale addresses are
not cache keys. Supported views need no repacking. Uniform strided batches are
submitted together; irregular broadcasts use the custom kernel.

The custom epilogue multiplies the raw dot by the activation scale, then by the
weight scale. Vendor scaling/reduction can differ, including underflow or
overflow when extreme scale values are combined. See
[scaled FP8](../docs/src/tensors/scaled-fp8.md#fp8-weight-computation) for the
explicit API, precision and inference boundaries. Ordinary encoded `matmul`
retains its weight-only arithmetic.

Source references:
[cuBLAS compute types, supported combinations and numerical flags](https://docs.nvidia.com/cuda/cublas/index.html),
[hipBLASLt API combinations](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/reference/api-reference.html),
[hipBLASLt precision/architecture support](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/reference/data-type-support.html).

## Ownership, caching and failures

Each execution owner has one lazy handle on its existing stream. A bounded
64-entry cache stores descriptors and the first qualifying result from up to
16 heuristic candidates, including negative results. Keys include input/output
dtype and scaled-FP8 mode,
resolved precision mode, dimensions, physical layouts/leading dimensions,
transpose flags and pointer alignment. Device, stream and loaded library
identity are implicit in the owning handle. Operand addresses are supplied on
every call and are not captured in the cache.

The vendor workspace is allocated lazily and can grow to 32 MiB. FP8 unit scales,
CUDA's FP16 C buffer and TF32 staging are separate allocations; the workspace
limit is not a total temporary-memory limit. Buffers retain their stream owners,
and free/reuse follows the driver's existing allocation ordering. No handle or
workspace is shared concurrently across streams.

Row/column-major and pitched views are normalized as D-transpose = B-transpose
times A-transpose, without copying. Ordinary batch broadcasting traverses host metadata;
custom fallback always receives uploaded device metadata. If a later batch
cannot use Lt, the custom kernel overwrites the entire result on the same
stream, after any earlier vendor writes.

Empty/K=0 work uses the existing custom handling. Unsupported qualified modes
or missing algorithms return to custom dispatch. Allocation, malformed
arguments, library loading and execution failures are reported as errors.
Enabling a vendor feature requires that library at runtime; loading failure is
not silently hidden. Native capture is rejected by the adapter. Existing
forward-only narrow-mode autograd/capture restrictions remain in force.

hipBLASLt uses selected ABI declarations on Linux and Windows x86-64 by default.
Opt-in `vendor-header` regenerates them from the matching hipBLASLt development
headers. cuBLASLt bindings are generated from the installed `cublasLt.h` in
every build. See
[native setup](../clumsy-gpu-driver/README.md#native-setup).
Runtime library overrides:

- `CLUMSY_CUBLASLT_LIBRARY`
- `CLUMSY_HIPBLASLT_LIBRARY`

## TF32 halfway rounding

The Tensor adapter submits the original operands directly to cuBLASLt. Vendor
TF32 uses its native conversion; custom TF32 follows the
[image's rounding policy](../docs/src/kernels/alu-gemm.md#native-mma-policy-and-launch-tuning). A TF32 permission
can retain full F32 when the selected backend or geometry requires it. There
are no separate parity-only packing launches, copies or temporary matrices.

## Reproduction and acceptance

Runnable source: [`vendor_gemm.rs`](../clumsy-tensor/examples/vendor_gemm.rs).

```sh
cargo xtask cuda --family nn --sm 89 --ptx 8.8 --release --line-info
cargo xtask amdgpu --family nn --gfx gfx1201 --wave 32

mkdir -p target/vendor-gemm/images
cp target/kernels/nn/sm_89-ptx88/release-line-info/nn.cubin target/vendor-gemm/images/nn.sm_89.cubin
cp target/kernels/nn/gfx1201/release/nn.gfx1201.hsaco target/vendor-gemm/images/nn.gfx1201.hsaco
export CLUMSY_GEMM_IMAGES="$PWD/target/vendor-gemm/images"

cargo test -p clumsy-compute --features alloc --test operation_scratch
cargo test -p clumsy-kernels-nn --features std,alloc --test mma_gemm
cargo test -p clumsy-gpu-driver --features cublaslt,hipblaslt --lib blaslt::tests
cargo test -p clumsy-tensor --no-default-features --test gemm_policy

cargo test --release -p clumsy-tensor --no-default-features \
  --features cublaslt,hipblaslt \
  --test mma_gemm --test vendor_gemm -- --include-ignored --test-threads=1 --nocapture

CLUMSY_CONFIG_SET='clumsy.gemm.mode=Alu' cargo test --release \
  -p clumsy-tensor --no-default-features --features cuda,hip \
  --test mma_gemm -- --include-ignored --test-threads=1

cargo run --release -p clumsy-tensor --no-default-features \
  --features cublaslt,hipblaslt --example vendor_gemm -- cuda tf32 2048 1
cargo run --release -p clumsy-tensor --no-default-features \
  --features cublaslt,hipblaslt --example vendor_gemm -- hip e4m3 2048 1
```

The acceptance suite covers all storage/precision modes, row-major/transposed
views, changing allocations with cached plans, broadcasting, unsupported strides,
a later-batch alignment fallback, empty/K=0 work, TF32 conversion error, output
guards and unsupported capture modes. Dense first-order autograd follows the
[dense GEMM backward contract](dense-gemm-backward.md). Scratch coverage
includes uninitialized/dirty external storage, a non-Copy descriptor whose raw
pointer method panics, packet reuse and 128-limb scalar loops.
CUDA FP64 preflight also permits implicit input transfer in a vendor-only build
without custom NN images; its dedicated regression case enables transfer only
around the operation and restores the thread's previous permission afterward.
