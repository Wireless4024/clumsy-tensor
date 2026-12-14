# PyTorch kernel-suite baselines

Keep the reusable source in Git. Keep **all run JSON/JSONL, binary tensor assets,
logs and retained baselines in the operator's owned scratchpad**, not in Git or
only in a disposable build directory. These tools do not install Python packages
or modify an existing environment. Every output directory must be new.

`pytorch-kernel-baseline.py` consumes the exact backings exported by
`clumsy-tensor-benchmark`. It invokes real eager PyTorch operations: no extracted
cubin, copied kernel ABI, replacement CUDA/HIP driver, or duplicate input RNG.
The older `benchmark-pytorch-parity.py` remains the separate tensor-call benchmark
whose scope includes output allocation; its timings are not interchangeable.

## Current coverage

The reference recipe is **F32/F64 add**, matching the suite's contiguous,
transpose, stride-2-with-offset and row-broadcast cases. Both Clumsy entry variants
on the same contiguous inputs share one reference workload. At `4Ki,1Mi`, 20
Clumsy cases therefore need 16 PyTorch workloads. Four exported entries are mapped;
all other inventory exports remain visibly `pending`. This is not full-export,
full-size, backward, other-dtype or mathematical-accuracy qualification.

A workload key contains the operation/reference recipe version, dtype, actual
input layouts and backing hashes, output shape and numerical contract. It excludes
the Clumsy binary, export variant and output bits. Consequently a Clumsy rebuild
can reuse a reference, but changed input bits or semantics cannot silently match.
The current recipe requires bit-exact output parity; it does not invent a generic
tolerance for future operations.

## Collect and compare

Run from the repository root. `P` must name the intended existing PyTorch
interpreter; do not assume the system Python has the same packages. `S` must be
an owned scratchpad directory with room for the selected backing allocations.
The CUDA benchmark build is described in `clumsy-tensor-benchmark/README.md`.

```sh
P=/absolute/path/to/pytorch-environment/bin/python
S=/absolute/path/to/owned/scratchpad/kernel-baselines/add-cuda
B=target/debug/clumsy-tensor-benchmark

# Separate runs from the same executable. Export happens only during correctness.
$B run --backend cuda --mode correctness --export-assets --sizes 4Ki,1Mi \
  --output "$S/clumsy-correctness"
$B run --backend cuda --mode timing --sizes 4Ki,1Mi \
  --output "$S/clumsy-timing"

$P tools/pytorch-kernel-baseline.py collect "$S/clumsy-correctness" \
  --backend cuda --mode correctness --output "$S/torch-correctness"
$P tools/pytorch-kernel-baseline.py collect "$S/clumsy-correctness" \
  --backend cuda --mode timing --output "$S/torch-timing"

# This command needs only the Python standard library, not PyTorch or a live GPU.
python3 tools/pytorch-kernel-baseline.py compare \
  --timing "$S/clumsy-timing" --correctness "$S/clumsy-correctness" \
  --baseline "$S/torch-timing" --baseline "$S/torch-correctness" \
  --output "$S/comparison"
```

For RX 9070 XT use a working **ROCm PyTorch environment** and `--backend hip` for
collection and the Clumsy runs. PyTorch still uses its `torch.cuda` API and
`cuda:<ordinal>` device spelling; the collector checks `torch.version.hip` so a
CUDA build cannot be mislabeled HIP. CUDA/ROCm baselines are separate reference
identities, even for identical input assets. `--ordinal` selects the reference
device independently of the source run: exported inputs are portable data.
Backend implementation is not evidence of a completed live run on that backend.

Reserve the physical GPU externally; do not overlap measurements with another
process, correctness, transfers, or another alias for the same device. Timing
uses preallocated resident tensors, warmup, a retained graph with the requested
number of invocations, one priming batch, and native events around graph replay.
The CPU waits for the end event before reading elapsed time. Allocation, binding,
loading, graph construction and numerical readback are outside the measured
interval; device dispatch scheduling and queue gaps remain inside it. This is
batch device time, not end-to-end API time or isolated-dispatch latency.

The collector defaults to the source run's warmup/repetitions/samples. It retains
all samples, versions, device facts, precision policy, relevant environment,
source-manifest hash and collector-source hash. CUDA driver inventory is recorded
when `nvidia-smi` is available. The reference identity excludes timing mode,
protocol and collector file hash; `torch-add-out-v1` names the invocation contract.
Bump that recipe version when its semantics change, not when adding another recipe.

The comparison requires matching Clumsy execution/validation identities, workload
identity, native graph timing method and batch size, GPU backend/name, and actual
PyTorch output bits. `pytorch_over_clumsy > 1` means Clumsy's recorded median is
smaller. Missing evidence or mismatches receive no ratio and make comparison exit
nonzero. **Device-name matching is not UUID or driver attestation:** the Clumsy
manifest does not currently record those fields. Inspect provenance before
cross-machine or driver-upgrade claims. Raw samples are retained for interpreting
noise; a ratio is not a statistical-significance claim.

## Retention and incremental additions

- Keep each complete run directory immutable, including its `run.json`.
- The suite's `assets/` contains content-addressed, little-endian initialized
  F32/F64 backings and output. JSON records retain shapes, element strides and
  origins, so views are reconstructed without materializing a different layout.
- A PyTorch correctness run saves its actual output assets. `status: generated`
  means a reference was produced; `source_comparison` separately states whether
  the selected source Clumsy case matched it. Timing does no numerical readback.
- `inventory.jsonl` keeps every export and its mapped reference workloads; a
  mapped recipe is not itself a measured or passing result.
- `collect --reuse <prior-run>` skips completed workloads with the same reference
  identity/mode. Repeat `--reuse` for incremental baseline directories. Reused
  rows are **not** copied under a new run's manifest; the new manifest links them.
  Pass the original and new measurement directories to repeated `compare
  --baseline` options. Multiple measurements of the same workload/identity are
  rejected as ambiguous; select the intended baseline rather than silently
  choosing the newest or fastest result.
- To add workloads, export their selected suite cases and collect into new
  scratchpad directories. Add an explicit recipe and its replay/state contract
  before claiming a new operation is supported. Never infer equivalence from a
  symbol name or substitute a complete operator for a partial exported kernel.
- `--max-allocation-bytes` records over-budget reference cases as blocked without
  reducing their size. The suite has its own limit. Large full sweeps also need
  host/scratchpad capacity; the small example is not authorization to ignore the
  workspace storage budget.

Offline tests (set `TMPDIR` to owned scratchpad space):

```sh
PYTHONDONTWRITEBYTECODE=1 python3 tools/test-pytorch-kernel-baseline.py
```
