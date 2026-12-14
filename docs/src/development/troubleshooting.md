# Troubleshooting

Identify the failing layer before changing arithmetic, allocation, or scheduling.
Keep the original failing input and compare one controlled change at a time.

| Symptom | First check |
| --- | --- |
| Owner mismatch | Reuse the same constructed device; cloning an owner differs from reopening its ordinal. |
| Missing kernel image or entry | Match host features, operation/dtype, target architecture, and loaded artifact. |
| Shape/dtype failure | Check metadata before attempting transfers or fallback execution. |
| `StorageBorrow` | Release live CPU slice/metadata guards before mutation. |
| Streaming capacity error | Count protected groups and escaped Tensor/lease owners, not just idle-cache entries. |
| Staging capacity error | Release completed slots or reduce in-flight jobs; forgetting an owner retains capacity. |
| Read-only shared-region value | Explicitly copy to writable storage. |
| Short/changed file read | Reject the generation; do not publish partial values or retry uncertain GPU writes. |
| HIP grid timeout | Check concurrent GPU workloads and the [known cooperative-grid issue](#known-hip-issue-cooperative-grids-under-contention). |

## HIP allocation policy

Ordinary HIP owners use `hipMalloc` / `hipFree` even when memory pools are reported
as supported. `CLUMSY_HIP_FORCE_STREAM_ORDERED=1` is an explicit diagnostic override,
not the default. It is read at owner creation; invalid values or unsupported forced
allocation return errors. Do not infer allocator safety from a tiny passing copy.

The asynchronous pool path has a known corruption failure on gfx1201 with
ROCm 7.2.4. Passing small allocation/copy tests does not qualify the larger
two-stream path. Ordinary allocation therefore remains synchronous; disabling
VM-heap behavior is not an automatic workaround.

See [rocm-systems issue #11693](https://github.com/ROCm/rocm-systems/issues/11693)
for the external reproducer and upstream investigation. The Clumsy churn test
below is smaller and is not an equivalent reproduction. Reserve the GPU before
running an allocator diagnostic, which can fault or reset the device.

This allocation policy does not disable HIP graphs. Preparing allocations before
capture and retaining them across replay does not require `hipMallocAsync`.
CUDA allocation policy is separate.

The smaller Clumsy churn test is ignored by default:

```sh
CLUMSY_HIP_FORCE_STREAM_ORDERED=0 cargo test --locked -p clumsy-kernels \
  --features hip --test hip_allocation allocation_churn_round_trips_selected_policy \
  -- --exact --ignored --nocapture --test-threads=1
CLUMSY_HIP_FORCE_STREAM_ORDERED=1 cargo test --locked -p clumsy-kernels \
  --features hip --test hip_allocation allocation_churn_round_trips_selected_policy \
  -- --exact --ignored --nocapture --test-threads=1
```

## Known HIP issue: cooperative grids under contention

Observed on `gfx1201` with ROCm 7.2.4: a grid launched through
`hipModuleLaunchCooperativeKernel` can stall at a software grid barrier while other
processes run heavy GPU workloads, despite the occupancy query admitting the grid.
Some workgroups can remain unscheduled while resident workgroups wait at the
barrier. A native HIP control reproduces the behavior without Rust or the Zstd
kernel, so the failure is not specific to those implementations.

This is a known HIP cooperative-execution limitation under the observed contention,
not an established defect in static shared-memory lowering or evidence of a
physically faulty GPU. Scheduling/resource residency is the leading explanation;
the responsible runtime, driver, compiler, or firmware component and a fix remain
unconfirmed. Idle or lighter-load passes do not establish safety under contention.

Avoid overlapping resident cooperative work with heavy GPU jobs on the affected
configuration where possible. Workload isolation is an operational mitigation,
not a demonstrated fix. Do not hide the failure by increasing the timeout,
silently shrinking the grid, or substituting another backend. Preserve the exact
kernel image, workload code, and panic/progress evidence; see
[HIP debugging](hip-debugging.md) for capture and inspection.

## AMD idle-write workaround

The `gfx1036` idle-write workaround addresses lost trailing results when a queue
becomes idle. It is separate from the allocation issue. A passing allocator test
does not justify removing it. Inspect the current HIP backend policy before
changing host flags or scheduling.

## Numerical and artifact failures

Use [CUDA debugging](cuda-debugging.md) or [HIP debugging](hip-debugging.md) to
inspect native faults, argument metadata, and generated instructions. A compiler
or device fault is not evidence that CPU fallback will preserve valid state.
Do not weaken ABI validation or continue comparing kernels on a failed context.

CPU reference paths prioritize specified order and precision; compare appropriate
tolerances rather than interpreting every backend difference as corruption.
[Arithmetic policy](../kernels/arithmetic-policy.md) and
[narrow arithmetic](../kernels/narrow-arithmetic.md) state deliberate differences.

These limitations are operational guidance, not a full hardware support matrix.
Backend and provider documentation should be checked against the installed versions.
