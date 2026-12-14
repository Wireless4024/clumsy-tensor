# Debugging HIP kernels

Inspect the actual code object and native execution layer. Argument layout,
register use, device calls, and stream faults require different checks.

What to look at, in the order that has found the issues so far. Paths are
relative to the repository root; `gfx1036` stands for the processor at hand.

## Build, publish, gate

- `cargo xtask amdgpu --gfx gfx1036 --package clumsy-misc-kernels [--test]`
  builds the package's code object through the LLVM plugin and publishes it to
  `target/kernels/images/<module>.gfx1036.hsaco`. Building another processor
  (`--gfx gfx1201`) adds its qualified image without replacing gfx1036.
  `<module>.<gfx>.receipt.json` beside each image records its configuration.
- `--test` runs the package's own HIP suite single-threaded; it is the gate.
  The host test binary embeds the image at build time, so a changed image
  needs the host crate rebuilt (Cargo notices the selected files).

## Wave64 frame-index compilation failure

A compiler using LLVM 23.1.5 can report
`Cannot scavenge register in FI elimination!` while compiling the concrete
`BigDecimal<15>` logarithm's 33-limb guard helper, `atanh_log<33>`, for gfx1201
wave64. This is an LLVM machine-code failure before any GPU execution.

The reproduced failure reaches `SIRegisterInfo::eliminateFrameIndex` with a
scalar `S_MOV_B32`, no scavenged temporary SGPR, and an existing frame register.
The old guard enters the failure branch instead of reusing that frame register.
[LLVM PR #215182](https://github.com/llvm/llvm-project/pull/215182) corrects the
guard; the tested Rust LLVM lacks that change. The `$noreg` seen at the failure
is introduced by the failed lowering, rather than supplied by Clumsy's IR.
The gfx1036 wave-shuffle issue in [subgroup collectives](../kernels/subgroup.md) is
separate.

`clumsy-compute` always compiles its decimal routines, including for AMDGPU, and
an eager (non-LTO) gfx1201 build of the crate alone reproduces this diagnostic.
Every AMDGPU build here therefore passes `-Clinker-plugin-lto` (the Cargo config,
the production builder and the check scripts), which defers lowering to the link:
an image lowers only what its exported entries reach, so an ordinary wave64 build
emits no decimal code. Experimental builds that export decimal entries reproduce the
diagnostic at both wave widths; switching wave size alone is not a workaround.
LTO does not fix LLVM or qualify decimal GPU execution. The production family
catalogues do not export decimal entries.

For a bounded production build with the required HIP plugin:

```sh
cargo run --locked -p xtask -- amdgpu --family unary --gfx gfx1201 --wave 64 \
  --features kernel-udiv,dtype-f64 --plugin require
```

The production builder already uses linker-plugin LTO, which can also remove
unused dependency routines before machine-code generation. A successful LTO
image therefore does not establish that eager compilation of every decimal
routine works. To diagnose that case, retain the failing dependency bitcode and
use the `llc` shipped with the same Rust toolchain. A full-pipeline
`-print-before=prolog-epilog -filter-print-funcs=<symbol>` dump preserves the
actual failure context; extracting only the IR function changed register
allocation enough to make this particular reproducer pass.

## Scalar loads before aliasing stores

LLVM 23.1.5 has a reproduced correctness failure on gfx1201 wave32 when a
scalarized global load precedes a vector/global store through a distinct pointer
that aliases it at runtime. The first read can observe the later write's value,
even in a single-thread kernel whose LLVM IR retains the correct order:

```text
before = load(p)       // p and q refer to the same location
store(q, new_value)
after = load(p)
```

`before` must contain the old value and `after` the new value. In the failing
case both contain the new value. This does not require a cross-thread race;
issuing an SMEM read before a VMEM write does not ensure the read completes first.

[LLVM issue #203610](https://github.com/llvm/llvm-project/issues/203610) identifies
the gap in `SIInsertWaitcnts`: its existing conflict tracking recognizes identical
IR pointer values, rather than all accesses that may alias.
[LLVM PR #206569](https://github.com/llvm/llvm-project/pull/206569) proposes checking
the memory operations with alias analysis. The reproduced compiler lacks that
fix; other processors and compiler versions need their own qualification.

Inspect the actual code object when the LLVM order is correct but native values
are wrong. In the GFX12 reproduction, an `s_load_b32` precedes a
`global_store_b32`, but the next `s_wait_kmcnt 0` is only after the store. Check
for the scalar-memory completion wait before the potentially aliasing writer;
the relevant wait counter depends on the GPU generation. An unrelated early use
of a scalar result can introduce a wait and hide the defect.

The ordinary-alias case fails with NoAlias lowering disabled. A passing
NoAlias-enabled variant can merely demand an earlier wait; it does not establish
a compiler fix. Disabling global-load scalarization with
`-amdgpu-scalarize-global-loads=false` makes the frozen-input diagnostic pass,
but is a diagnostic control, not an enabled backend workaround. Validate an
updated compiler with the ordinary distinct-pointer alias case, inspect its
loaded native instructions, and measure any additional waits before claiming
the fix has no performance cost.

## Read the kernel metadata first

```sh
llvm-readobj-23 --notes target/kernels/images/misc.gfx1036.hsaco \
  | grep -E "\.name:|\.vgpr_count|\.vgpr_spill_count|\.sgpr_spill_count|\.private_segment_fixed_size|\.max_flat_workgroup_size|\.uses_dynamic_stack|\.wavefront_size" \
  | paste - - - - - - - -
```

- `.vgpr_count` at 128 with `.max_flat_workgroup_size` 1024 is the budget cap,
  not the demand: without `amdgpu-flat-work-group-size` LLVM assumes 1024-lane
  workgroups (gfx10 wave32: 1024 VGPRs per SIMD over 8 waves). The plugin sets
  the attribute from `--flat-work-group-size`; 256 lanes allow 256 VGPRs.
- `.vgpr_spill_count` and `.sgpr_spill_count` describe register spills, not
  private-frame bytes. Stack arrays are not register spills; they contribute to
  `.private_segment_fixed_size`, scratch bytes per lane, together with padding
  and private spill storage. Attribute the frame rather than converting spill
  counts directly into bytes.
- `.uses_dynamic_stack: true` means a call with unknown stack depth: core's
  panic helpers (bounds checks) do this, nothing else should.
- `.wavefront_size` records the selected native width. In wave32 mode a
  workgroup of 64 work-items is two waves; explicit wave64 builds use one.

## Find real calls

```sh
llvm-objdump-23 -d --mcpu=gfx1036 target/kernels/images/misc.gfx1036.hsaco \
  | awk '/^[0-9a-f]+ <.*>:/{f=$2} /s_swappc_b64/{c[f]++} END{for (n in c) print n, c[n]}'
```

Symbols named `<_RNv...>` are outlined device functions. In a normal `misc.hsaco`
only core's panic helpers should remain; diagnostic builds also contain the
out-of-line panic reporter and formatter. Everything on the zstd entries' path is
`#[inline(always)]` because out-of-line calls produced wrong Huffman streams in
the fused frame entry ([Troubleshooting](troubleshooting.md)). Other modules make their
own choice; `clumsy-compute` has plain `#[inline]` functions too.

## Attribute scratch traffic or spills to source

- Disassembly with line info needs full DWARF: build with `-Cdebuginfo=2`
  (`line-tables-only` leaves the amdgcn ELF without `.debug_line`) and read
  `llvm-objdump-23 -d -l`. `buffer_store`/`buffer_load` with `offen` address an
  array through a VGPR; the `off` form with an immediate is either a spill or a
  constant-index array access, and unrolled table initializations look exactly
  like spills, so counting by instruction form misleads.
- Alternatively, dump the machine IR after register allocation for one entry,
  `-Cllvm-args=-print-after=greedy -Cllvm-args=-filter-print-funcs=clumsy_zstd_body`
  (stderr, about 100 MB). Spills are `SI_SPILL_V32_SAVE` / `_RESTORE` (VGPR)
  and `SI_SPILL_S*_SAVE` (SGPR). They carry no location, but every neighbouring
  instruction ends in `debug-location !N; file.rs:line:col @[ inlined at ]`,
  so attribute each spill to the nearest preceding one and sum per file and
  line; twenty lines of Python do it. For the zstd body entry that pointed at
  `fse::Encoder::try_new`'s per-symbol loop ([large private tables](amdgpu-optimization.md#large-private-tables)).
- Cheaper than the dump: rustc emits non-verbose assembly, so `--emit=asm`
  alone shows no spill comments, but with `-Zverbose-asm` (and `-Cdebuginfo=2`
  for `.loc` lines) LLVM's `; 4-byte Folded Spill` / `Folded Reload` comments
  appear on every spill instruction, and a count per preceding `.loc` is the
  same attribution in a 16 MB text file. The assembly lands beside the object
  under `<target-dir>/amdgcn-amd-amdhsa/release/build/clumsy-misc-kernels/<hash>/out/clumsy_misc_kernels.s`.
- For addressable state, also inspect optimized IR for private `alloca`s,
  dynamic `getelementptr`s and private-pointer null comparisons. In LLVM 23,
  `llc-23 -stop-after=prolog-epilog` exposes the finalized machine frame; the
  pass name is `prolog-epilog`, not `prologepilog`. Match the production target
  and lowering options, and check the probe's frame size against the actual
  code object before treating its byte breakdown as production evidence.
  [AMDGPU kernel optimization](amdgpu-optimization.md#where-to-optimize) maps
  these symptoms to the relevant source owners.

## Keep shared-memory barriers local

`workgroup::barrier()` surrounds the HIP execution barrier with Rust release/acquire
atomic fences. Those fences cover global memory as well as LDS. On gfx12, inspect
hot loops for `global_wb scope:SCOPE_SYS` and `global_inv scope:SCOPE_SYS` around
the barrier: a loop that only exchanges staged shared-memory tiles can pay for
system-wide cache operations on every panel.

Use `workgroup::shared_barrier()` when the dependency between work-items is entirely in
LDS, including the dependency that prevents a producer from overwriting a tile
before its consumers finish. It retains the execution barrier and uses the AMD
plugin to emit workgroup-scoped fences with the local-address-space MMRA.
It does not publish global-memory writes. Keep any required asynchronous-copy
completion wait. All non-exited work-items of the workgroup must reach the
barrier in the same order.

Audit full-barrier calls, imported aliases and wrapper helpers before editing.
Trace generic `Memory` arguments to all callers and their unsafe contracts: a
scratch name does not establish LDS storage. Hold the execution-barrier count,
phase order, arithmetic and launch geometry fixed when testing scope alone.
Check partial tiles, virtual lanes and multiple jobs reusing one workgroup's scratch.
Count dynamic phase repetitions as well as static sites; a chunked prefix loop
can execute the same cache operations hundreds of times in one dispatch.

Keep full ordering when peers consume global writes within the workgroup, and keep
device publication protocols at grid boundaries. For example, the resident
Zstandard frame's `grid_barrier` composes full workgroup barriers with device-scope
atomics and fences; local scan/radix handoffs inside it can use shared ordering.
Qualify the fused consumer as well as standalone entries after changing a
shared helper. A workgroup barrier alone does not publish between workgroups.

Trace the consumer even when a phase also writes global memory. Attention's
output phase writes LSE and final or partial results to disjoint global regions;
their consumers run in later kernels. Its in-block dependencies are publication
of the shared output tile and completion of those shared reads before a
persistent block reuses scratch. Those phases need LDS synchronization, just
like the key-panel loop. The execution barrier at the end of a job remains
necessary even when a particular launch gives each block only one job.

The plugin uses `workgroup`, not `workgroup-one-as`: the latter does not express
the cross-address-space synchronization required by LLVM's barrier memory model.
See LLVM's [execution barriers and fence address spaces](https://releases.llvm.org/23.1.0/docs/AMDGPUUsage.html#amdgpu-amdhsa-memory-model).
After rebuilding, verify that the changed phases retain their LDS completion
waits and execution barriers, and that the unnecessary global cache operations
disappear. Recheck register/private-memory use and normal execution time too;
narrower fences can change scheduling and allocation, so fewer fence instructions
alone do not establish a performance improvement.

## Run one build by hand with extra LLVM options

Copy the package, features and target from the `cargo:` line xtask prints.
Use the prebuilt [flag query](../kernels/build-configuration.md#device-compiler-flags)
for the common flags, then append only the package plugin and diagnostic options
from that build. Leave out the builder's `--message-format=json` and its LLVM IR
output path, and use a separate `--target-dir` so nothing is published. The
plugin sits in the scratch directory named after the `--wave` value of that
build: `wave-auto` when none was given, otherwise `wave32` or `wave64`. The
example below uses the recorded resolved wave32 even though the plugin's
scratch directory is named `wave-auto`:

```sh
cargo build --locked -p xtask --target-dir target
P=$PWD/target/kernels/amd-build/gfx1036/wave-auto/libclumsy_amdgpu.so
FLAGS=$(target/debug/xtask rustflags hip --gpu gfx1036 --wave 32 --format encoded)
FLAGS="$FLAGS$(printf '\037%s' \
  '--cfg=clumsy_amdgpu_plugin' \
  "-Zllvm-plugins=$P" \
  '-Cpasses=clumsy-amdgpu<flat-work-group-size=256>' \
  '-Cllvm-args=-amdgpu-unroll-threshold-private=300')"
env -u RUSTFLAGS -u CARGO_TARGET_AMDGCN_AMD_AMDHSA_RUSTFLAGS CARGO_ENCODED_RUSTFLAGS="$FLAGS" \
  cargo -Zbindeps rustc -p clumsy-misc-kernels --lib --locked --release --no-default-features \
  --target amdgcn-amd-amdhsa -Zbuild-std=core,alloc -Zbuild-std-features=compiler-builtins-mem \
  --crate-type=cdylib --target-dir target/kernels/misc/gfx1036/experiment -- --emit=link
```

The code object is `<target-dir>/amdgcn-amd-amdhsa/release/clumsy_misc_kernels.elf`.
`-Cllvm-args` reaches LLVM's option parser (an unknown name fails the build);
`llc-23 -march=amdgcn --help-hidden | grep amdgpu-` lists the names:
`-amdgpu-unroll-threshold-{private,local,if}`, `-amdgpu-sched-strategy=`,
`-amdgpu-promote-alloca-to-vector-*`, `-amdgpu-schedule-relaxed-occupancy`.
The options tried on the zstd entries and their effect are in
[Troubleshooting](troubleshooting.md); compile-only builds for a processor you do not have
(`--gpu gfx1201`) answer "is it this GPU or the compiler" before the hardware arrives.

## Device capabilities and runtime failures

- `rocminfo` names the processor. Attributes without a HIP program:
  `python3 -c 'import ctypes; h = ctypes.CDLL("/opt/rocm/lib/libamdhip64.so"); v = ctypes.c_int(); h.hipDeviceGetAttribute(ctypes.byref(v), 10, 0); print(v.value)'`
  (10 is cooperative launch support, 0 on gfx1036; 63 the multiprocessor count;
  10017 the wall clock rate in kHz, 100000).
- "Memory access fault by GPU node-N ... Page not present" is a GPU page fault
  and kills the process; "GPU coredump: execvp failed" follows any GPU
  exception. `dmesg` is not readable in the container, so the faulting unit is
  not available; narrow by configuration and repetition.
- The runtime reads `hipDeviceAttributeCooperativeLaunch` once per device and
  never attempts a cooperative launch where it is 0 (the plan then says
  `cooperative: false`), so an error from `Modules::launch` is a real failure;
  the raw `hipModuleLaunchCooperativeKernel` on such a device returns
  `hipErrorLaunchFailure`, which is how the gap was found.
- `HipDevice::upload` synchronizes the stream before returning, so uploads from
  temporaries are safe; downloads synchronize too.

## Opt-in panic records and scatter checks

Build device code with `panic-messages` to preserve a panic's file/line/column,
workgroup and workitem IDs, and a bounded 256-byte NUL-terminated message before
the existing abort. Kernel crates must use `clumsy_compute::device_runtime!()`;
an application's unrelated panic handler does not automatically record anything.
Debug assertions enable `device_assert!`, `device_assume!` and the radix-scatter checks before the
local-order write, input lookup, and output writes. Both builders follow the shared
[device debug-assertion rule](../kernels/build-configuration.md#device-debug-assertions),
including its explicit opt-in switch and unconditional AMD block-size exception.
Panic messages are off by default.

For the resident Zstd case, build a separate image without publishing over the
default store's image (replace the processor and wave width with the failing build's):

```sh
cargo run --locked --offline -p clumsy-kernels-artifact --features cli -- build-hsa \
  --manifest-path Cargo.toml -p clumsy-misc-kernels --name misc \
  --gpu gfx1201 --wave 64 --features panic-messages \
  --plugin require --flat-work-group-size 256 --unroll-threshold-private 300 \
  --locked --offline --out-dir target/hip-diagnostics/images \
  --target-dir target/hip-diagnostics/gfx1201
CLUMSY_AMDGPU_MISC="$PWD/target/hip-diagnostics/images/misc.gfx1201.hsaco" \
  cargo test --locked --offline -p clumsy-misc --features zstd,hip --test zstd --no-run
```

The second command only builds the host test. Retain that exact executable and
image before running it: rebuilding the image alone does not change a saved
test executable. Keep the launch grid, timeout, input, and competing workloads
fixed for a diagnostic comparison. The extra checks/formatting can still change
register pressure and timing; a passing diagnostic run is not a repair.

The first claimant of `__clumsy_amdgpu_panic` owns its record for the loaded code
object's lifetime. It is not a per-dispatch log or proof of the earliest failing
lane. Other waves still abort without waiting, so capture can interrupt reporting:

| State (`u32`, byte 0) | Valid contents |
| --- | --- |
| 0 | No panic recorded; a raw GPU memory fault need not call the panic handler. |
| 1 | Claimed; payload is incomplete and must not be interpreted. |
| 2 | Header only: file pointer, line/column, workgroup/workitem IDs. |
| 3 | Header and message, possibly ending in `...[truncated]` or `...[format error]`. |

The header starts at byte 8: a `u64` C-string file pointer, then eight `u32`s
(line, column, block X/Y/Z, thread X/Y/Z). The message starts at byte 48. The
304-byte C layout is checked in `clumsy-compute/src/runtime/amdgpu.rs`; it does
not require Rust type debug information. There is no host polling or reset API.

### Capture and inspect

Keep both the CPU core and ROCr GPU dump from the **same process**, plus the
matching executable/code object. `HSA_COREDUMP_PATTERN=/absolute/path/gpu.core`
selects the GPU dump path; CPU core capture depends on the host's core-dump
configuration. Do not change system-wide core settings just to run a test.

```sh
/opt/rocm/bin/roccoremerge combined.core host.core gpu.core
/opt/rocm/bin/rocgdb ./saved-test-executable combined.core
```

After selecting a GPU thread from `info threads`, inspect the record:

```gdb
info address __clumsy_amdgpu_panic
set $panic = (char *)&__clumsy_amdgpu_panic
x/1uw $panic
# Only for state 2 or 3:
x/s *(char **)($panic + 8)
x/8uw $panic + 16
# Only for state 3:
x/s $panic + 48
```

`frame grid timeout` includes the starting/current generation, arrivals, grid
size, and elapsed nanoseconds. Its source location is the `grid_barrier` call
site, identifying which phase was waiting. `radix scatter destination` includes
the pass's shift, tile, position, local input index, digit, base, bad destination,
and bound. Inspect the matching dispatch arguments and count/barrier buffers as
well: a bounds failure proves an invalid index, not why it became invalid.
The runtime's reported fault page and captured PC need not identify the same
issuing lane; keep that distinction when interpreting a later memory fault.

If ROCgdb cannot decode queues, check the capture format before blaming the
kernel. The ROCr 7.2.4 writer can declare aligned ELF `PT_LOAD` offsets while
omitting padding in the payload. Observed dumps' offsets were 4 or 12 bytes too
high; neither is a universal correction. With the exact saved HSACO, run:

```sh
python3 tools/repair-amdgpu-core.py gpu.core --image misc.gfx1201.hsaco --output gpu.fixed.core
/opt/rocm/bin/roccoremerge combined.core host.core gpu.fixed.core
```

The script validates the known segment layout and matches the code object's
complete executable segments at a captured allocation's base before correcting
offsets. It creates a private, new file, changes only offset fields, and verifies
unchanged payloads and the original's SHA256. Unknown layouts, mismatched images,
and existing output paths are refused. If the declared offsets already match,
it reports `unchanged` without creating an output; merge the original instead.
It does not repair the kernel fault or match a CPU core to its process. Preserve
the unmodified CPU/GPU cores and the executable/code object from the same run.

## The CUDA side for comparison

ptxas on the embedded PTX, which exists only after a `cuda`-feature build of
`clumsy-misc` (its build script writes it; take the newest of
`target/debug/build/clumsy-misc/*/out/misc.ptx`) and ends in a NUL to strip:
`head -c -1 target/debug/build/clumsy-misc/<hash>/out/misc.ptx > /tmp/misc.ptx && ptxas -arch=sm_89 -v -o /dev/null /tmp/misc.ptx`
reports registers, stack frame and spill bytes per entry;
`nsys stats --report cuda_gpu_kern_sum --format csv` gives the kernel split.
The same entry's numbers on both targets separate a code problem from a
backend problem: the zstd body is 168 registers without spills on sm_89.
