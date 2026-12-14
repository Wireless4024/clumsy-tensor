# RDNA4 FP32 ALU dual issue (VOPD)

The standalone `tools/bench-rdna4-fp32-vopd.hip` benchmark compares FP32 vector
ALU instruction layouts on gfx1201 wave32. It measures register arithmetic;
WMMA, tensor cores and GEMM are outside this benchmark.

## Peak versus the clock-adjusted ceiling

For an RX 9070 XT, use the physical compute-unit count and the clock sampled
during the workload. The ceiling is `CUs × FLOPs/CU/clock × clock frequency`.
AMD defines single-issue FP32 FMA as 128 FLOPs/CU/clock and VOPD dual issue as
256. The advertised 64-CU, up-to-2.97-GHz dual-issue ceiling is therefore
48.66 TFLOP/s; a lower sustained clock lowers that ceiling proportionally.
Neither the advertised boost ceiling nor paired ISA is a promised application
throughput.

References: [AMD product specifications](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html)
and [ROCm peak definitions](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-7.14.1/conceptual/rdna/system-speed-of-light.html).

## Run the comparison

Run from the repository root with the ROCm compiler installed at `/opt/rocm`
(adjust that tool path for another installation).

```sh
mkdir -p target/perf_alu_gemm
/opt/rocm/bin/hipcc --offload-arch=gfx1201 -O3 -std=c++17 -ffp-contract=fast \
  tools/bench-rdna4-fp32-vopd.hip -o target/perf_alu_gemm/bench-rdna4-fp32-vopd
/opt/rocm/bin/hipcc --offload-arch=gfx1201 -O3 -std=c++17 -ffp-contract=fast \
  -mllvm -amdgpu-enable-vopd=false \
  tools/bench-rdna4-fp32-vopd.hip -o target/perf_alu_gemm/bench-rdna4-fp32-novopd
target/perf_alu_gemm/bench-rdna4-fp32-vopd   512 256 32768 5
target/perf_alu_gemm/bench-rdna4-fp32-novopd 512 256 32768 5
```

The command-line parameters are `[blocks] [threads per block] [FMA iterations per chain] [measured trials]`. Every timed kernel has two warmups; reported time is the median of five HIP event intervals. The FLOP count is `2 × threads × blocks × independent_chains × iterations`, using one multiply and one addition for each `fmaf` operation. Inputs and outputs are initialized; all timed arithmetic operates in registers. A separate CPU `std::fma` recurrence checks the first output, rejecting nonfinite or inaccurate results. The GPU device property `multiProcessorCount=32` is **not** a substitute for AMD's advertised **64 CUs**; the runtime count has WGP-related granularity.

### Compare operand layouts

Keep the grid, iteration count, inputs and compiler settings identical when
comparing VOPD-enabled and disabled builds. Inspect these operand layouts:

| FMA operands | What to inspect |
| --- | --- |
| Two varying VGPR inputs per chain | Pairing and VGPR-source issue pressure |
| One VGPR reused across chains | Whether shared register use inhibits pairing |
| Distinct VGPR inputs with an inline constant | Independent accumulators and actual paired FMA instructions |
| Distinct VGPR inputs with a wave-uniform SGPR | Proven wave uniformity and the generated SGPR/VGPR pairing |

The SGPR variant uses `__builtin_amdgcn_readfirstlane` on an operand that must
already be uniform within each complete wave32. Look for paired instructions
such as:

```asm
v_dual_fmac_f32 v32, s1, v33 :: v_dual_fmac_f32 v31, s1, v34
```

The literal variant uses `0.03125f`. An operand of `1.0f` can let the compiler
replace FMA with addition, invalidating an FMA-throughput comparison. Inspect
ISA from the actual compiled image and confirm that the disabled build removes
the pairs; source-level `fmaf` alone does not establish the instruction mix.

```sh
cd target/perf_alu_gemm
/opt/rocm/bin/hipcc --offload-arch=gfx1201 -O3 -std=c++17 -ffp-contract=fast \
  -save-temps -c ../../tools/bench-rdna4-fp32-vopd.hip -o bench-rdna4-fp32-isa.o
grep -n 'v_dual_fmac_f32' bench-rdna4-fp32-vopd-hip-amdgcn-amd-amdhsa-gfx1201.s | head
```

## Apply the result to GEMM

- Expose independent F32 accumulators, then measure VGPR occupancy, spills and
  register-source pressure as the number of chains changes.
- Compare coalesced VGPR operands with genuinely wave-uniform SGPR operands.
  A broadcast is valid only when every lane uses the same source at that step.
- Measure load reuse, arithmetic intensity, K-loop ordering and tail handling
  in the real GEMM. Register-only throughput does not predict GEMM throughput.
- Compare generated ISA and event timings using identical inputs. Record
  sustained clocks with timing and interpret the result against the adjusted
  ceiling. Preserve the user's clock and power settings.

See [dense GEMM architecture](alu-gemm.md) for the production workers, numerical
policies and scratch ownership.
