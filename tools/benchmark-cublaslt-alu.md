# cuBLASLt FP32 ALU baseline

This benchmark uses FP32 inputs, accumulation and output, with alpha=1, beta=0
and the default epilogue. It uses the same deterministic input values and
row-major layouts as `benchmark-alu-gemm.cpp`.

## Selection contract

[`benchmark-cublaslt-alu.cpp`](benchmark-cublaslt-alu.cpp) creates a
`CUBLAS_COMPUTE_32F_PEDANTIC` descriptor and excludes tensor operations with
`CUBLASLT_MATMUL_PREF_IMPL_MASK`. It independently checks each returned algorithm's
`CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS`: operation must be FMA, input must be FP32,
and accumulator must be FP32. Unsupported or unverified configurations fail.

Up to 64 heuristic results are requested. Eligible algorithms pass
`cublasLtMatmulAlgoCheck` and correctness checks before and after a short timing
trial. Output is restored to a sentinel before each candidate's first validation
and before the selected algorithm's final run, outside all timing intervals;
previous candidates cannot supply stale answers. The winner is measured again. Logs include the algorithm index, ID, tile,
stages, split-K, swizzle, custom option, reduction scheme, numerical flags and
workspace. This is the fastest passing heuristic candidate in the search,
not an exhaustive search over every library configuration.

The default budget is **zero workspace**. The optional workspace argument
makes any larger budget explicit. This benchmark does not substitute pre-widened matrices or tensor
operations for narrow-storage ALU kernels; it currently implements only FP32.

The existing Rust cuBLASLt F32 route already requests pedantic computation and
zero workspace. This tool adds independent implementation filtering, candidate
timing, output checks and a profiling boundary without changing Tensor dispatch.

Reference: [NVIDIA cuBLAS documentation](https://docs.nvidia.com/cuda/archive/13.3.0/cublas/index.html),
Tensor Core Usage, compute types, numerical implementation flags and matmul
preferences. Use the installed headers to check the exact API version.

## Reproduce

Run from the checkout root; keep builds and GPU measurements serial.

```bash
mkdir -p target/alu-gemm/vendor-baseline
nvcc -std=c++17 -O3 tools/benchmark-cublaslt-alu.cpp -lcublasLt -lcuda \
  -o target/alu-gemm/vendor-baseline/bench-cublaslt

target/alu-gemm/vendor-baseline/bench-cublaslt 1024 1024 1024 0 0 9 10
target/alu-gemm/vendor-baseline/bench-cublaslt 2048 2048 2048 0 0 7 5

ncu --target-processes all --profile-from-start off --launch-count 1 \
  --set full --clock-control none --cache-control none --force-overwrite \
  --export target/alu-gemm/vendor-baseline/cublaslt-1024 \
  target/alu-gemm/vendor-baseline/bench-cublaslt 1024 1024 1024 0 0 1 1
```

Arguments: `M N K [DEVICE [WORKSPACE_MIB [SAMPLES [LAUNCHES [HEURISTIC_INDEX]]]]]`.
Omit the last argument to tune all eligible returned candidates; a specified
index still passes every implementation and correctness gate. Heuristic indices
are not portable algorithm identities: compare the logged configuration and
library version. The profiling API boundary is after tuning, so the command above
captures only the selected algorithm. Allow all launches inside that boundary
if profiling a future split-K configuration that uses more than one kernel.
