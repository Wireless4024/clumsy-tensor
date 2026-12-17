# Raw tensors

`RawTensor` combines a memory handle and layout metadata for shared numerical
traversal. It is useful inside kernels and custom execution code; high-level
Tensor storage and model state remain separate.

## Ownership and access

Construction moves the handle and layout; it does not inspect or copy numerical
storage. `Memory` handles and `Layout` metadata are Copy, so RawTensor views are
Copy too. Copying a view does not retain or extend its backing storage's lifetime.
`into_parts` returns that handle and layout without conversion. `read_only`
removes this handle's write permission without revoking any other alias.

Construction is safe because it only describes memory and layout. Direct IO and
immediate mapping methods are unsafe. The deferred methods below safely construct
`LazyWork`; their memory access occurs under unsafe `LazyWork::execute`.
The `map*_work` methods safely classify host-readable metadata and handle alignment
facts without reading tensor values. A RawTensor does not certify lifetime, initialization,
shape agreement, alias freedom, the correct address space, or valid offsets.
There is no safe indexing facade that manufactures references from an arbitrary
descriptor. Explicit unsafe `indexed()`/`indexed_mut()` borrows opt into the
reference-access contract below. `read` returns an owned value; `write` never
reads the prior contents.

Memory's associated access permission gates writes. A read-only view cannot fill,
generate, write or serve as a mapping destination. Reads and writes use Memory's
`get/set` with the layout's element offset and retain the CPU/GPU access contracts.
CPU storage belongs to the caller; pointers carry no bounds or initialization
tracking. Reference indexing instead requires natural element alignment and
valid Rust references, in addition to the storage's lifetime and access rules.

## API

```rust
use clumsy_compute::{RawTensor, Contiguous, ops::Add, work::LazyWork};

let lhs_values = [1u32, 2, 3, 4, 5];
let rhs_values = [10u32; 5];
let mut result = [0u32; 5];
let lhs = RawTensor::from_raw_parts(lhs_values.as_ptr(), Contiguous::new(5));
let rhs = RawTensor::from_raw_parts(rhs_values.as_ptr(), Contiguous::new(5));
let output = RawTensor::from_raw_parts_mut(result.as_mut_ptr(), Contiguous::new(5));
let work = lhs.map2_contiguous(rhs, output, Add);
assert_eq!(result, [0; 5]);
// The arrays remain live, inputs are initialized, and output is disjoint.
unsafe { work.execute(); }
assert_eq!(result, [11, 12, 13, 14, 15]);
```

`new(memory, layout)` accepts any existing Memory implementation, not just a raw
pointer. `layout`, `memory`, `as_ptr`, `as_mut_ptr`, `numel` and `is_empty` expose
its descriptor facts. `as_mut_ptr` requires write permission.

| Method | Contract |
|---|---|
| `map` | UnaryOp with scalar and existing vector overrides |
| `map2` | BinaryOp over two independently laid-out, equal-shape inputs |
| `map3` | TernaryOp over three independently laid-out, equal-shape inputs |
| `map_scalar`, `map2_scalar`, `map3_scalar` | Explicit scalar closure mapping; no SIMD element bound |
| `map_into`, `map2_into`, `map3_into` | Named scalar_into operation with caller-owned scratch, reused per worker |
| `map2_contiguous` | Deferred scalar binary traversal of contiguous inputs, without layout projection or automatic packing |
| `map2_strided` | Deferred scalar binary traversal with `usize` logical indices and offsets |
| `map2_inline_strided` | Deferred binary traversal using prepared divisors and a selected `InlineSchedule` |
| `generate_inline_strided`, `generate_inline_strided_into` | Deferred generation receiving independently projected input offsets; the `_into` callback also receives its writable destination handle |
| `map_packets`, `map2_packets` | Unsafe qualified packet traversal; GPU execution requires the matching `map*_work` proof for the exact views and `PacketElement` input/output types |
| `select` | Conditional selection with independent mask/value types; only the selected value input is read |
| `copy_to` | Bit-preserving logical copy into contiguous output, using bounded Memory::copy_to transfers |
| `generate` | Output-only generation receiving a logical linear index |
| `generate_into` | Output-only callback receiving a logical index and its writable destination handle |
| `fill` | Constant generation, without reading output or a dummy input |
| `map_work`, `map2_work`, `map3_work` | Checked host-side GPU work classification |
| `indexed`, `indexed_mut` | Unsafe borrowed reference view, with chained fixed-rank indexing |

The deferred methods return `LazyWork`, which pairs execution with `launch_plan`.
Construction and planning do not read tensor values or run generation callbacks.
Unsafe execution retains each method's documented storage, metadata and
launch-geometry requirements. CPU execution maps the calling thread's share of
the domain, which is the whole domain outside a launch, without running a GPU
planning callback. The complete CPU example is
`clumsy-compute/examples/shared_map2.rs`.

On CUDA and HIP, `InlineSchedule::Tiles2` uses 128 work-items per tile, two
values each, and requires an uncapped coverage grid. On SPIR-V it uses
`GridStride2` with the shader's workgroup size. `GridStride1` and `GridStride2` process one or two values
per work-item per iteration and permit capped grids. A schedule is native launch
geometry: a CPU thread maps its share in index order whatever the schedule,
projecting the offsets once per row and adding the innermost strides inside it.
Pass the schedule as a constant
through the inlined call chain and execute with its matching geometry. Prepared
methods retain their documented rank, count, divisor and offset-arithmetic
requirements in `clumsy-compute/src/raw_tensor.rs`; schedule planning belongs to
`clumsy-compute/src/raw_tensor/mapping.rs`.

Mapping outputs are dense `Contiguous` views. Broadcasts must already be expressed
as zero strides on read-only logical inputs. The mapper does not infer broadcasting,
reshape the inputs, allocate output, or convert dtypes implicitly.

Copying retains the same layout traversal and CPU/GPU worker assignment, but
transfers each selected element through `Memory::copy_to` rather than a
value-returning identity callback. Large inline elements therefore use bounded
transfer temporaries. `clumsy_compute::data::copy` shares this implementation.

Scalar closures implement the existing operation traits with ordinary packet
fallbacks. Named operations retain vector128/256/512 overrides. Closures advertise
no built-in autograd identity. The immediate `map`/`map2`/`map3` families use one
common input element type; their output type may differ. The deferred binary
methods accept independently typed left and right inputs through `BinaryOp<T, B>`.
Inline generation callbacks own their input reads and can likewise combine
different input types.

`PacketElement` names the capabilities needed by `map_packets` and `map2_packets`
for their input and output elements. It is implemented automatically for
`MemoryValue` types with `VectorElement<16>` on native CUDA/HIP and `clumsy_spirv`,
and all three widths (16, 32 and 64 bytes) on host builds, independently of
`ACTIVE_SIMD_BYTES`. `select` uses the same bound for its value element; its mask
needs only `MemoryValue`. Ordinary `map`, `map2` and `map3` retain `MemoryValue` and
fall back to scalar traversal when packet support is absent.

Uninitialized output is allowed, subject to the unsafe writable extent contract:
pass a raw typed pointer into the backing, do not construct references to values
before initialization. No destination contents are loaded by map/copy/fill/generate.
Generation receives an index; the offsets helpers provide coordinate projection.

## Chained indexing and generated code

```rust
use clumsy_compute::{RawTensor, Strided};
let values: Vec<f32> = (0..100).map(|i| i as f32).collect();
let raw = RawTensor::from_raw_parts(values.as_ptr(), Strided::new([2,3,4], [40,9,2]));
let view = unsafe { raw.indexed() };
assert_eq!(view[1][2][3], values[64]);
let row = &view[1][2];
assert_eq!(row[3], values[64]);
assert_eq!(view[[1,2,3]], values[64]);
```

The implementation directly adapts the reference pointer.rs mechanism: children
borrow the same header, and metadata of a zero-sized slice carries the accumulated
element offset. No allocation or copied/recomputed header is needed for each
`[index]`. Chaining supports ranks one through four; full coordinate arrays support
any fixed rank. The borrowed child cannot outlive its root descriptor.

The unsafe borrow establishes that all subsequently used indices, offsets and
data references are valid. Mutable indexing requires exclusive data access for
each produced reference. RawTensor construction itself still establishes none of
these conditions. For uninitialized output, use `MaybeUninit<T>` and initialize
the selected slots without forming references to uninitialized T values.

`tools/check-raw-indexing.py` compiles shared fixtures without LTO against manual
pointer-offset controls. Use its generated-code comparison to inspect the selected
compiler and target; source-level inlining alone does not establish instruction
identity or performance. CPU and native evidence remain separate.

Built-in `BinaryOp` implementations own their packed arithmetic. F16
Add/Sub/Mul specialize `vector128` on CUDA with `target_feature="sm_70"` and on HIP,
whose pair leaves follow `FP16_NATIVE`, matching the existing native F16x2 implementation. Both FP8 formats take the pair path
with `target_feature="sm_89"`, including when their arithmetic widens to half;
the image's PTX level decides whether its pair conversions are
[instructions or lane-wise](conversions.md#compile-time-native-leaves).
F16x2 computes four pairs within one eight-half packet.
BF16 remains lane-wise F32 by design, and F16 division has no native pair path;
both retain scalar-backed packet defaults. Unsupported targets retain the same
fallback; a portable packed type alone does not enable a specialization.
There is no kernel-facing packed wrapper or automatic contiguous packing.
The packed types retain their numerical rules, including FP8 working conversions;
this adds no quantization/scaling policy or native-FP8 arithmetic assumption.

The blanket implementations retain output types and graph identities. Packet
methods use explicit `default fn vector128` specialization with nightly
`min_specialization`; the trait-provided fallback alone would not allow it.
Div's floating scalar adapters select `div_full` or `div_approx` by the
operation's policy. The bare leaves are source-level APIs, not extra kernel
roles; see [Division](division.md).
CPU vector256/512 keep the existing cascade and scalar-first packet defaults;
the CUDA pair policy is not applied to CPU just because it shares the trait.
Custom operations and scalar closures keep the ordinary trait defaults unless
they supply their own packet methods. RawTensor's IO/layout decisions do not change.
See <https://doc.rust-lang.org/unstable-book/language-features/min-specialization.html>
and <https://doc.rust-lang.org/error_codes/E0520.html>.

These are compile-target gates, not runtime GPU probes. SM80 PTX keeps its FP8
fallback even if a newer GPU later executes it. The gates match the existing
F16 arithmetic and FP8 conversion implementations; they do not enable BF16
native FMA; division mode is selected separately. Check the generated bodies on both
sides of the FP8 boundary with:

```sh
python3 tools/check-raw-indexing.py --arithmetic-only sm_70 sm_80 sm_89 sm_90
```

The checker records the actual compiler cfg and compares each built-in against
an independent scalar or packed control. SM70 source is assembled for SM89 when
the installed toolkit cannot assemble SM70; this is not native SM70 execution.

## One implementation, thin adapters

- `raw_tensor/mapping.rs` owns grid-stride work distribution, scalar/packet passes,
  multi-input projection, run selection, GPU alignment proofs and output writes.
- Binary's ordinary roles use contiguous, prepared inline-strided or full-width
  strided RawTensor work. Explicit binary recipes also expose capped inline
  schedules and packet traversal. Selected CPU execution uses the same ordinary
  roles; the source-level adaptive binary adapter uses `map2`.
- Unary grouped entries use `map_packets`. Prepared unary mapping and ternary
  FMA/selection use the shared inline-strided generation methods.
- Data constructs raw views and calls `copy_to` or `fill`.
- `RawTensor::{map,map2,map3}` map borrowed memory views through that same
  implementation; `data::{copy,fill}` provide borrowed-handle adapters for transfers.
- Existing element offsets, Memory IO, SIMD types and value math are not duplicated.
- Native binary entries take one `BinaryArgs` value. `BinaryLaunchWork` is
  host-only; selecting a recipe does not add a field to the native argument packet.

The pointwise core is not a reduction, scatter-add, or general in-place update
engine. Read-only inputs may alias each other. Output must be disjoint from
inputs and metadata. Exact self-copy may be recognized as a no-op by a higher
layer; arbitrary memmove overlap is not supplied here.

## CPU and CUDA policy

CPU retains the existing widest SIMD cascade, smaller-packet remainders and scalar
tails. Unaligned CPU Memory IO remains available. Jointly unit-stride non-last
axes can still vectorize their input reads and scatter output on CPU.

CUDA uses complete 128-bit input packets only when a whole-run proof establishes
aligned consecutive input groups (or scalar-broadcast splats), consecutive aligned
output, aligned outer pitches, and equal input/output element widths. A final
short tail is still supported when the complete groups satisfy the proof.
Scalar-broadcast operands need only their scalar alignment: a scalar load is
splatted into the operation's packet.

Otherwise CUDA uses individual scalar logical jobs. Neighboring threads therefore
handle adjacent logical elements, rather than each thread scalarizing an entire
packet and introducing an extra packet-width stride in every memory instruction.
The GPU scalar path also handles non-last-axis/scattered-output vector candidates
and changing element widths. Inherently strided inputs are still strided; the
mapper does not promise to coalesce every arbitrary layout.

The run scan accumulates the alignment proof as it classifies the layout. It does
not add a second per-thread metadata scan. Every thread-local loop/flag remains
private to that invocation: no atomics, shared flags or synchronization are added.

`map2_packets` is an unsafe qualified path for callers that have already proved
the shared packet contract for the exact effective addresses/layouts. On CUDA,
qualified non-flat groups use flat logical packet indices and only recover each
operand's unit/broadcast step, rather than rediscovering complete run extents.
Fully flat unit-stride inputs retain their constant-run implementation. Both paths
preserve the same scalar/vector operation methods; CPU retains its SIMD cascade.

The data family's fill/copy entries use scalar jobs with shared scheduling and
Memory IO. They impose no vector trait bounds and do not select driver
memcpy/memset operations.

### CPU launches

A CPU launch runs the same entry with the same arguments on several threads,
as a GPU launch runs it on every work-item. What differs per CPU thread is one
thread-local value, [`execution::Share`][share]: "this thread is share `index`
of `count`". Outside a launch every thread is share 0 of 1.

```rust,ignore
// On each participating thread, for index in 0..count:
unsafe { clumsy_compute::execution::with_share(index, count, || entry(&args)) };
```

`map`, `map2`, `map3`, their `_scalar`, `_packets`, `_contiguous`, `_strided`
and `_inline_strided` forms, `select`, `generate`, `generate_into`,
`generate_inline_strided`, `fill`, `copy_to` and the contiguous `encode_blocks`
and `decode_blocks` traversals divide their jobs by that value. A traversal
takes the share for itself: its own jobs run as the
whole domain, so an operation may start work of its own. Each loop gives a
share one consecutive block of `ceil(jobs / count)` jobs with a literal unit
stride, not every `count`-th job as a GPU work-item takes: neighbouring outputs
stay on one core and the element loop still vectorizes. Packet loops and their
scalar tail are divided separately, so any share count covers every output
exactly once.

`with_share` only sets the coordinates. The launcher supplies the threads, runs
every share before the outputs are read, and calls only entries whose work goes
through the traversals above: a loop written on `global_id_x` and
`global_size_x` still maps its whole domain on every call. Tensor
launches [large binary arithmetic](../design/async-execution.md#forked-cpu-arithmetic)
this way.

[share]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/execution.rs

## Work and launch planning

`MapWork` contains candidate packet/tail counts and the numerical layout proof.
`jobs()` counts packet jobs plus scalar tails. After the packet loop, each worker's
ending index minus the packet count determines its tail ordinal. Those ordinals
are a permutation of all workers, so every tail is visited once even on capped
grids, without forcing the first packet worker to execute the first tail too.
The binary family uses `MapWork` as its launch work. Its
`Prepared::work::<T>()` computes candidate work while metadata remains
host-readable; `work_for::<T, R, U>()` accounts for the input and output types.
Ordinary scalar roles use the element count. Explicit packet recipes resolve
the proof against effective addresses with `for_memories::<T, U>` and plan
packet-plus-tail jobs.

The RawTensor `map*_work` methods do both steps and validate input shape agreement
and the output count. They read only host layout metadata, never GPU data. They
return individual scalar job counts when alignment or output width prevents
packet execution. An arbitrary pointer must never be treated as host metadata:
compute the work description before rebinding external axes to device addresses.

`map*_work` describes the adaptive GPU maps. Explicit scalar maps always use one
job per output element; use `MapWork::scalar` when planning those. Data already
uses that scalar count. CPU execution never runs a GPU planning callback.

The work summary does not authorize unsafe IO or prove allocation lifetimes. Keep
it paired with the layouts from which it was computed. Packet qualification
applies to the exact effective pointers, layouts and dtypes; it must not be reused
after those facts change. The caller retains matching metadata, guards and
allocation owners through submission.
