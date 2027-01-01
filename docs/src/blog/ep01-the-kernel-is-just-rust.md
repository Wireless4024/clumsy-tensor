# Solving Rust's machine learning and GPU problem, episode 1: the kernel is just Rust

*First episode of a series about [Clumsy's Tensor](https://github.com/Wireless4024/clumsy-tensor/blob/main/README.md). This one
stays at the bottom of the stack: the compiler, the GPU targets and dispatch.
The runtime underneath, the autodiff engine and the inference server get their
own episodes.*

> **Before you spend twenty minutes here:** this project is heavily
> AI-assisted, and so is this post. A coding agent wrote most of the code under
> my direction and helped draft these words. If that is a dealbreaker for you,
> this is a good place to stop, and no hard feelings. If it is not, I have
> tried to keep every technical claim checkable against the repository, and
> the links are there so you can.

The title is carrying more than it can lift. Nobody solves "Rust's machine
learning and GPU problem" in one repository, and an alpha one has no business
trying. So here is the claim I can actually defend:

> You can write a GPU kernel as an ordinary Rust function, test it with
> `cargo test` on a machine with no GPU, and ship that same function to NVIDIA
> and AMD cards, with Cargo as the build system.

That is the whole post. The rest is how it works and what it costs, and the
second list is not short.

## Contents

- [The two-language tax](#the-two-language-tax)
- [How a one-commit fork got out of hand](#how-a-one-commit-fork-got-out-of-hand)
- [One function, three places to run it](#one-function-three-places-to-run-it)
- [What a GPU looks like from Rust](#what-a-gpu-looks-like-from-rust)
  - [A subgroup reduction, both ways](#a-subgroup-reduction-both-ways)
  - [The same primitives at full size](#the-same-primitives-at-full-size)
  - [Walking a tensor](#walking-a-tensor)
  - [Math without a vendor library](#math-without-a-vendor-library)
  - [One operation, one struct](#one-operation-one-struct)
- [Getting rustc to emit GPU code](#getting-rustc-to-emit-gpu-code)
  - [A launch bound, smuggled through a comment](#a-launch-bound-smuggled-through-a-comment)
- [The best part is no part](#the-best-part-is-no-part)
- [Cargo is the build system](#cargo-is-the-build-system)
- [Pick instructions with `cfg`, not with a list of cards](#pick-instructions-with-cfg-not-with-a-list-of-cards)
- [The kernel owns its launch policy](#the-kernel-owns-its-launch-policy)
- [A driver with no compiler in it](#a-driver-with-no-compiler-in-it)
- [The CPU is the test harness](#the-cpu-is-the-test-harness)
- [The bill](#the-bill)
- [Where this goes next](#where-this-goes-next)

## The two-language tax

If you have tried machine learning in Rust, you know the classic menu:

1. **Bind a C++ framework.** It is fast today. Your stack trace ends at an FFI
   boundary, and the interesting code is not yours to change.
2. **Write the host in Rust and the kernels in something else.** CUDA C, a
   shading language, or source strings compiled when the program starts. The
   type system stops at the string.

Both work, and people ship real things with each. Both also mean the code that
does the arithmetic lives in a different language from the code that calls it,
is built by a different toolchain, and is tested by a different harness. Add a
datatype and you edit both sides, then hope they still agree about struct
layout. That is the tax. You pay it on every change, forever.

The obvious third option is to write the kernels in Rust as well. I am far
from the first person to want that, and it would be dishonest to pretend
otherwise. This is the neighbourhood, from a quick look around in December
2026. These projects move fast, so trust their READMEs over my summary:

- **[CubeCL](https://github.com/tracel-ai/cubecl)**, the compute layer under
  [Burn](https://github.com/tracel-ai/burn). Kernels are Rust functions under a
  `#[cube]` attribute, and they reach NVIDIA, AMD, Metal, Vulkan, WebGPU and
  the CPU. Its README is explicit about the model: "Kernels are compiled
  just-in-time, not ahead-of-time."
- **[rust-gpu](https://github.com/rust-gpu/rust-gpu)** and
  **[Rust-CUDA](https://github.com/rust-gpu/rust-cuda)** are custom rustc
  codegen backends, the first for SPIR-V and the second for NVIDIA's NVVM.
- **NVIDIA's own [CUDA Rust](https://github.com/NVIDIA/cuda-rust)** ships a
  custom rustc codegen backend too, ahead of time from Rust to PTX, and
  describes itself as an early-stage research project.
- **rustc itself** is growing `std::offload` and `std::autodiff`. Both became
  installable nightly components
  [this year](https://blog.rust-lang.org/2026/11/11/gsoc-2026-results/) and
  both are still experimental.

So "the kernel is Rust" is not a new idea in late 2026. What this post
describes is one particular way of doing it: the GPU targets that stock rustc
already has, compiled ahead of time by Cargo, with no codegen backend to
maintain and no compiler inside the running program. Whether that is the best
way is a fair question. It is the way that worked on the first try, and the
next section is about how much weight that sentence is carrying.

Had Burn worked out for me, Clumsy's Tensor would not exist. I tried it at
work in April 2026. I wanted a text-to-speech model running on a phone's GPU.
Burn turned the ONNX model into Rust, and an incremental `cargo check` on
that code took about ten minutes. I never merged the branch into the product.
I could live with ten minutes for a release build. Ten minutes for a type
error was a harder sell.

I bootstrapped Clumsy's Tensor on September 25, 2026. By October 7, just
*twelve days* later, [Burn 0.22.0](https://github.com/tracel-ai/burn/releases/tag/v0.22.0)
was already out. Burn dropped the backend generic from tensors and models,
so editing a model meant less recompilation. I have not gone back to time it.
Those ten minutes explain why I started, not how fast Burn builds today.
The phone, incidentally, still speaks through its CPU.

## How a one-commit fork got out of hand

This project started as a personal fork of
[Candle](https://github.com/huggingface/candle) carrying exactly one commit,
with the honest title "performance + features tweak". Candle is a good library
and the reason any of this exists. The Tensor and NN API here still shows the
family resemblance, and the [README](https://github.com/Wireless4024/clumsy-tensor/blob/main/README.md) says so.

Candle's CUDA kernels are CUDA C: `binary.cu`, `conv.cu`, `cast.cu` and
friends. Confession: I cannot read them. Not "would rather not". C++ template
soup slides straight off my brain, and a kernel I cannot read is a kernel I
cannot fix. So the plan was modest: rewrite those files in Rust, CUDA only,
purely so I could read my own kernels. In a commit called "add experimental
Rust CUDA kernel artifacts", a single binary kernel went through rustc's own
NVPTX target.

It worked. That was the mistake.

It was a mistake in a second, less charming sense too. CubeCL already existed
and I did not know. I found it after the first Rust kernels were born. Had I
found it sooner, this project might well have been written in CubeCL. But by
then the ahead-of-time route through rustc's own target simply worked, so I
kept the ahead-of-time model and carried on.

About six weeks later the fork was 129 commits and roughly 144,000 added lines
ahead of upstream, with a dozen `candle-kernels-rs-*` crates growing inside it:
typed kernel arguments, subgroup collectives, shared memory, matrix-multiply
primitives. They were never properly integrated. Somewhere along the way it
became obvious that designing the compute layer from a blank page would be far
more flexible than fitting it under an existing library, so the ideas were
ported into a new crate, `clumsy-compute`, in a new repository. That repository
is Clumsy's Tensor.

Leaving was not a verdict on Candle. Candle was good. But a fork that keeps
growing gets offered two pills. The blue one: keep upstream's API, docs and
formatting so the fork can still merge, and bend every new feature around that
constraint. The red one: break the fork and accept that it will never merge
again. Starting from scratch is the red pill taken on purpose. Features no
longer have to work around each other's quirks. They get designed together,
and on a good day they fit like clockwork. The API will still look very
familiar if you know Candle, and that is deliberate. It keeps the parts I
liked, with extra spice.

It helps to know what those first crates really were. From some quick
research, so correct me if I am wrong: rustc has carried a `ptx-kernel` ABI
behind a feature gate since January 2017, and the built-in
`nvptx64-nvidia-cuda` target landed in February 2019. As far as I could tell,
almost nobody uses it and the documentation is thin. So the fork's kernels were less a
design than a homebrew hack: poke every escape hatch, see which ones hold
weight, and only then commit. NVIDIA came first, AMD partially.

One lesson made the trip. Those kernels controlled 100% of the PTX lowering:
about 120 `asm!` blocks of hand-written PTX. That is a wonderful way to feel in
charge and a poor way to get fast code, because inline assembly is mostly a
black box to the optimizer. LLVM cannot fold it, hoist it or combine
it with its neighbours. `clumsy-compute` went the other way and calls NVVM
intrinsics, which are ordinary calls in the IR that the NVPTX backend
understands. Today the compute crate has three `asm!` sites left and 75
intrinsic calls, and the compiler does the part of the job it is better at
than I am.

I should be plain about who did the poking: mostly a coding agent. Without one
I would never have touched NVPTX in the first place. Nobody reads PTX for fun,
and I had just admitted I cannot read the C++ it replaces. The arrangement also
feeds itself. Every layer now lives in one repository, so the agent is not
limited to adding tensor operations. It can change anything, down to a
hand-written `.ll` file or the LLVM pass, and I can still read the diff.

The order things were built in still shows. CUDA came first, far enough to
bootstrap a Tensor and do some experimental math on it, back when it was not
clear the idea would work at all. AMD arrived later, once the unary,
binary and ternary operations worked and there was enough underneath to write
something that is not tensor math at all: a Zstandard codec as GPU kernels, in
`clumsy-misc`. The workgroup design (shared scratch, barriers, cooperative
copies) was born from that codec, not from a matrix multiply.

The AMD test fleet has its own small history. The first AMD GPU this code ever
ran on was an integrated one: `gfx1036`, the APU graphics that arrived with
Zen 4. A Radeon RX 9070 XT (`gfx1201`) joined later. On paper it is a twin of
the RTX 4080 that was already here: 48.7 TFLOP/s published against about 49.
The fine print is that
[the paper number needs dual issue](../kernels/alu-gemm.md#amd-rdna4-peak-fp32-needs-dual-issue),
two independent FMAs per lane per clock. At one FMA per clock the ceiling is
24.3, and so far my own runs of the ALU kernels land at roughly half the
NVIDIA throughput. That is an observation, not a benchmark. The card was bought for this project anyway. Renting an AMD GPU is
not impossible, only far more obscure than renting an NVIDIA one, and the AMD
path deserved a proper card instead of good intentions.

## One function, three places to run it

Here is a complete kernel from the repository's
[downstream example](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/downstream-kernel-example/kernels/src/lib.rs).
Imports are trimmed, and one line is cut where marked:

```rust
#![no_std]
#![cfg_attr(target_arch = "nvptx64", feature(abi_ptx))]
#![cfg_attr(target_arch = "amdgpu", feature(abi_gpu_kernel))]
clumsy_compute::device_runtime!();

#[repr(C)]
#[derive(Clone, Copy, clumsy_compute::KernelArg)]
pub struct Args {
    pub values: Global<u32, ReadWrite>,
    pub len: u64,
}

pub fn plan(args: &Args, _: &(), context: &LaunchContext<'_>) -> PlanResult {
    LaunchPlan::linear(args.len, 64, 4, context)
}

#[clumsy_compute::kernel(launch=plan)]
/// # Safety
/// values addresses len initialized writable u32 values on the selected owner.
pub unsafe fn external_add(args: Args) {
    let values = args.values();
    let len = args.len() as usize;
    let mut i = execution::global_id_x();
    let stride = execution::global_size_x();
    while i < len {
        let input = unsafe { values.get(i) };
        // (cut: the example also builds a Box and a Vec right here, on the device)
        unsafe {
            values.set(i, input + 7);
        }
        i += stride;
    }
}
```

It adds seven to every element. Nobody will cite it. But look at what is not
there: no kernel source in a string, no second language, no shader.

- **`Global<u32, ReadWrite>`** is, underneath, a raw pointer with a promise
  attached: this is global device memory, not "some address space, good luck".
  It is one implementation of the `Memory` trait, the project's stand-in for
  bare `*const T` and `*mut T`. Owning that abstraction is what lets the
  library decide how an access is lowered: plain, aligned or atomic.
- **`#[derive(KernelArg)]`** generates the field accessors the body uses
  (`args.len()`, `args.values()`). It was born for the SPIR-V path, where the
  argument block cannot simply be handed over as it is. The two native targets
  could read the struct directly.
- **`execution::*`** asks "which work-item am I, and how many of us are there?".
  On CUDA that is a `core::arch::nvptx` intrinsic. On AMD it is a
  `core::arch::amdgpu` work-item query. On the CPU the index is zero and the
  stride is one, so the loop above is just a loop.
- **`plan`** is a plain host function. It never reaches the GPU. More on it
  below.
- **`unsafe`** is doing honest work. The doc comment is the contract: the
  caller promises the memory, and the body gets to use it directly.

Two small decisions hide in that argument block. The kernel takes one struct,
not a parameter list, because NVPTX accepts an aggregate as its single
parameter and AMD's entry ABI just works with one. So dispatch never binds
parameters one by one. It hands over the struct. That should eventually allow
building an argument block once and dispatching it to several targets, though
it does not do that yet. And `len` is a `u64`, not a `usize`, by convention:
`usize` is not the same width on every target this crate is compiled for (the
SPIR-V path borrows a 32-bit layout), and the host and the device have to agree
on the argument block byte for byte. Nothing enforces that convention today.
The derive will happily take a `usize` field, and the one struct in the tree
that has one lives in a CPU-only example. The price is a single cast at the top
of the body. After that the loop is plain `usize` arithmetic, the way any Rust
loop over a slice would be.

For comparison, this is the same kernel the way you would write it in CUDA C:

```c
__global__ void external_add(uint32_t *values, uint64_t len) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < len; i += stride) {
        values[i] += 7;
    }
}
```

Line for line it is the same grid-stride loop, and that is on purpose. On CUDA
the two `execution` calls are exactly those two expressions, widened before
multiplying so a large grid cannot overflow 32 bits. On AMD the stride is not a product at
all. The helper reads the dispatched work-item count straight from the dispatch
packet. The group count over there is itself derived from that number by
rounding up, so a hand-written product divides and multiplies its way back to
roughly where it started. That is the kind of detail a helper is for.

The differences are all around the loop. In CUDA C the pointer is just a
pointer, the launch geometry is decided somewhere else by whoever calls the
kernel, and the only machine that can run it has an NVIDIA card in it. The
Rust version says which address space the pointer lives in, carries its own
launch policy, and runs under `cargo test`.

If the `while` offends you, the iterator spelling works on the device as well,
and other kernels in the repository use it:

```rust
for i in (execution::global_id_x()..len).step_by(execution::global_size_x()) {
    // same body
}
```

The example keeps the `while` because it sits closest to the C it is being
compared with.

For all that resemblance, the Rust is sometimes *more* explicit than the CUDA
C. I designed `clumsy-compute` backwards: **PTX → Rust → kernels**. I would
pick the instruction I wanted to see, work out what I had to tell rustc to
get it, then try writing a kernel with the result.

Take `values.get(i)`. I wanted a global load, `ld.global` in PTX. A
`*const u32` tells me what lives at the address but not which address space
it lives in. That is where `Global` earns its name. On CUDA a
[little bit of LLVM IR](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/llvm/clumsy_nvptx.ll)
casts the pointer to `addrspace(1)` and does the load there. The kernel
author gets to write `get`. I get to check the PTX.

And this is how the same function runs, from the example's
[`main.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/downstream-kernel-example/src/main.rs):

```rust
// CPU: an ordinary call through the typed descriptor.
unsafe { external_add::TYPED.dispatch(args) };

// CUDA or HIP: the same descriptor and the same argument struct.
unsafe { device.launch(&MODULE, &external_add::TYPED, &args, &())? };
```

One descriptor, generated by the attribute. One argument struct, checked by
the same compiler on both sides of the launch. If the host and the kernel
disagree about a field, that is a type error, not a mystery at 2 a.m.

I will also admit that `Global` is half a mistake. I wanted a raw pointer
so I could keep slice bounds checks out of the inner loop. In exchange I
gave up some of the aliasing information Rust references give LLVM for free.
Two pointers into global memory might point at the same bytes. For inputs
that nobody writes to during the kernel there is an explicit
[`Global::new_noalias`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/memory.rs)
and an optional LLVM plugin to pass that promise along. Our little kernel
reads and writes the same values, so that particular promise would be a lie.

There is a second, practical reason for raw pointers. Unsafe Rust written
this way is closer to a bare `.cu` file than to idiomatic Rust. That helped when
my coding agent ported `.cu` kernels: first get the port working in a shape
that still looks like the original, then see what is missing, and only then
grow the proper abstraction, or the safe one, on top.

The cut line is worth a sentence too. On CUDA, a kernel crate that enables
`alloc` gets `Box` and `Vec` backed by the device's own malloc. The example
allocates a 4096-byte-aligned box and a vector of values with `Drop` impls
inside the kernel, mostly to prove a point.

## What a GPU looks like from Rust

A GPU is not just "many threads". It has address spaces, subgroups, workgroups with
shared memory, and instructions that only some cards have. The compute layer
gives each of those a Rust type, so a kernel says what it means and the backend
decides how to lower it.

| GPU concept | What you write | What it becomes |
| --- | --- | --- |
| A pointer of unknown space (address space 0) | `*const T`, `*mut T` | Generic addressing. |
| Global memory (address space 1) | `Global<T, Access>` | A promise of the global space on the device; a plain pointer on the CPU. |
| Workgroup memory (address space 3) | `SharedMemory<T, Access>` | CUDA shared memory or AMD's LDS, static or sized at launch; ordinary scratch on the CPU. |
| How an access is lowered | `Memory` operations: `get`/`set`, `load_aligned`, `atomic_rmw`, `cp_async` | Plain, aligned, atomic or staged-copy instructions, chosen by the call instead of by luck. |
| A value distributed across a subgroup | `SubgroupValue<T, LANES>` | One value per lane on the device; `LANES` logical values on the CPU. |
| Native subgroup width | the `LANES` const parameter | A 32-lane CUDA warp or a 32- or 64-lane HIP wave, checked against the compiled wave mode. |
| One value per subgroup in a workgroup | `WorkgroupValue<T, W, LANES>` | The calling subgroup's local value on the device; `W` values on the CPU. |
| Per-work-item state | `Workgroup<S, WIDTH>` | One worker's state on the device; a walk over logical workers on the CPU. |
| A workgroup rendezvous for shared memory | `workgroup::shared_barrier` | The native barrier, plus the fences AMD's LDS needs. |
| Matrix instructions | one fragment interface | `mma` on NVIDIA, WMMA on the AMD cards that have it, software where a card has neither. |

Two rows deserve a second look. The subgroup width is a const generic, so
AMD's 32 or 64 lanes is a type-level fact: `SubgroupValue<T, 64>` on NVIDIA is a
compile error, not a quiet two-warp emulation, and lane masks are `u32` or
`u64` to match. And nearly every row has a CPU answer, which is what makes the
test harness further down possible.

The layouts and matrix atoms owe a lot to NVIDIA's CUTLASS/CuTe and AMD's
Composable Kernel. The [README](https://github.com/Wireless4024/clumsy-tensor/blob/main/README.md)
lists what was adapted and what merely inspired.

### A subgroup reduction, both ways

Summing one value per lane across a subgroup is the "hello world" of cooperative
GPU code. In CUDA C the usual idiom is a butterfly of shuffles:

```c
// `sum` already holds this lane's partial sum
for (int distance = 16; distance > 0; distance >>= 1) {
    sum += __shfl_xor_sync(0xffffffff, sum, distance);
}
if (lane == 0) *output = sum;
```

Here is the same reduction from the repository's
[shared test bodies](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/tests/common/subgroup_value.rs),
a file whose first line reads "The algorithms in this file are compiled
verbatim for host and CUDA":

```rust
type W<T> = SubgroupValue<T, 32>;

pub unsafe fn row_sum(input: *const f32, count: usize, output: *mut f32) {
    let mut sums = W::from_fn(|lane| {
        let mut sum = 0.0;
        let mut index = lane as usize;
        while index < count {
            sum += unsafe { input.add(index).read() };
            index += 32;
        }
        sum
    });
    for distance in [16, 8, 4, 2, 1] {
        let peers = unsafe { sums.shuffle_xor::<32>(W::splat(FULL_MASK), W::splat(distance)) };
        sums = sums + peers;
    }
    unsafe {
        sums.write_lane(Global::from(output), 0);
    }
}
```

On CUDA, `sums` is one `f32` per lane and `shuffle_xor` is the warp shuffle.
On the CPU, `sums` is 32 logical lane values and the same butterfly runs over
them, so `cargo test` checks the exact reduction order the card will use.

### The same primitives at full size

A test body is a toy. Here is where those primitives earn their keep:
[`mmvq`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/nn/quantized/ggml.rs),
the matrix-vector product over GGML's quantized weight blocks, adapted from
GGML's CUDA `mul_mat_vec_q` (the attribution is in the repository's third-party
notices). The dispatcher picks it below eight activation rows, which is
the shape of a quantized model generating tokens one at a time.

One workgroup computes a small tile of outputs. Its work-items split the
weight blocks and keep partial sums. Then the workgroup adds those partial
sums up, first across subgroups and then across the lanes of the first
subgroup. This is the worker cut down to its skeleton. The cuts are marked, the
plain comments are mine, and I removed the `#[inline(always)]` and loop-unroll
attributes that decorate nearly every line of the real thing:

```rust
pub unsafe fn mmvq<B: VectorWeight, const M: usize, const W: usize, const R: usize>(
    // (cut: the matmul arguments and the packed activations)
    shared: impl Memory<f32, Access = ReadWrite>,
) {
    // (cut: how many tiles there are, and `index`, which maps a sum to its slot in `shared`)
    let (first, stride) = (execution::workgroup_id_x() as usize, execution::num_workgroups_x() as usize);
    for tile in (first..tiles).step_by(stride) {
        // Each work-item accumulates its share of the weight blocks.
        let subgroups = WorkgroupValue::<_, W>::from_fn(|subgroup| {
            SubgroupValue::<_, { DEFAULT_LANES }>::from_fn(|lane| {
                let local_id = (subgroup * DEFAULT_LANES as u32 + lane) as usize;
                let mut sums = [[0.0; R]; M];
                // (cut: the loop that uses local_id to select blocks and call B::accumulate)
                sums
            })
        });
        // Subgroups 1 and up park their sums in shared memory.
        subgroups.for_each(|subgroup, sums| {
            if subgroup != 0 {
                // (cut: shared.set(index(subgroup as usize, j, r, lane as usize), s[j][r]))
            }
        });
        unsafe {
            shared_barrier();
        }
        // Subgroup 0 collects them, then folds its lanes together.
        subgroups.for_each(|subgroup, sums| {
            if subgroup == 0 {
                for j in 0..M {
                    for r in 0..R {
                        let mut v = sums.map(|s| s[j][r]);
                        for w in 1..W {
                            v = v.zip(
                                SubgroupValue::from_fn(|l| unsafe { shared.get(index(w, j, r, l as usize)) }),
                                |a, b| a + b,
                            );
                        }
                        let total =
                            unsafe { activation::butterfly::<{ DEFAULT_LANES as u32 }, _>(v, |a, b| a + b) };
                        // (cut: the lane that owns this output stores `total` as F32 or BF16)
                    }
                }
            }
        });
        if tile + stride < tiles {
            unsafe { shared_barrier() };
        }
    }
}
```

Nearly every row of the table above is in there.

**The letters in the signature.** `B`, `M`, `W` and `R` are fixed when
the kernel is compiled, one copy of the worker for each combination, which is
what lets the real thing unroll every loop over them. `B` is the weight block
format, such as Q4_K. `M` and `R` are the tile: `M` activation rows by `R`
weight rows. A workgroup therefore produces `M × R` outputs, and
`[[0.0; R]; M]` is one partial sum for each of them. `W` is how many subgroups
make up the workgroup, each `DEFAULT_LANES` wide; it is no relation to the `W`
alias in the toy above. The exported entry `clumsy_ggml_mmvq_q4_k_2x2` is this
worker with `M = 2` and `R = 2`, run by `W = 4` subgroups: on a 32-lane card,
128 work-items computing four outputs per tile.

**The grid.** Workgroups stride over tiles using `workgroup_id_x` and `num_workgroups_x`,
in the iterator spelling.

**Workgroup, subgroup, lane.** `WorkgroupValue::from_fn(|subgroup| SubgroupValue::from_fn(|lane| ..))`
reads like two nested loops: for each subgroup in the workgroup, for each
lane in the subgroup, compute this. On the GPU each work-item runs the inner
closure once with its own `subgroup` and `lane`. On the CPU it really is two
nested loops, in order. Both coordinates stay `u32` until the combined index
is needed for the `usize` arithmetic over weight blocks.

**`impl Memory`, everywhere.** The worker cannot tell where its operands live.
The exported kernel hands it launch-sized shared memory for `shared` on a
device, and a stack array wrapped in a `Global` on the host. Same body.

**The barriers.** The first `shared_barrier()` lets subgroup 0 read the other
subgroups' sums. The second keeps the next tile from overwriting them before
subgroup 0 is done. On the CPU the phases already run in order, so both
barriers compile to nothing.

**The reduction.** `zip` adds lane by lane, then
[`butterfly`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/ggml/activation.rs)
folds the lanes together. It is the reduction from the previous section,
written once:

```rust
pub(crate) unsafe fn butterfly<const WIDTH: u32, T: ShuffleValue>(
    mut v: SubgroupValue<T>,
    combine: impl Fn(T, T) -> T,
) -> SubgroupValue<T> {
    const {
        assert!(WIDTH.is_power_of_two() && WIDTH <= crate::subgroup::DEFAULT_LANES as u32);
    }
    let mask = SubgroupValue::full_mask();
    #[rustc_unroll(full)]
    for bit in (0..WIDTH.trailing_zeros()).rev() {
        let peer = unsafe { v.shuffle_xor::<WIDTH>(mask, SubgroupValue::splat(1 << bit)) };
        v = v.zip(peer, &combine);
    }
    v
}
```

The width is a const generic checked in a `const` block, so a width that is
not a power of two is a compile error, not a wrong sum. `DEFAULT_LANES` is 32
on NVIDIA and the build's wave width on AMD, which is how one worker reduces
over 32 or 64 lanes with no `#ifdef` in sight. (`#[rustc_unroll(full)]` is a
nightly loop hint. There are about 180 of them in the compute crate, because
"please unroll this" turns out to be something you want to say out loud on a
GPU.)

**The instruction.** `B::accumulate` is the weight format's own dot product
(`B` is Q8_0, one of the K-quants, and so on). For the integer part it bottoms
out in [this](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/ggml/vecdot.rs):

```rust
pub(crate) fn dot4(a: u32, b: u32, c: i32) -> i32 {
    #[cfg(clumsy_cuda_cap = "dp4a")]
    unsafe {
        clumsy_gpu_intrinsics::nvvm::idp4a_s_s(a, b, c as u32) as i32
    }
    #[cfg(not(clumsy_cuda_cap = "dp4a"))]
    {
        let mut sum = c;
        #[rustc_unroll(full)]
        for i in 0..4 {
            sum += i32::from(a.to_le_bytes()[i] as i8) * i32::from(b.to_le_bytes()[i] as i8);
        }
        sum
    }
}
```

One instruction where the card has it, four multiplies everywhere else, the
CPU included. Where that `cfg` comes from is a section of its own below.

**The template engine.** `M`, `W` and `R` are the tile's activation rows, the
subgroups per workgroup and the tile's weight rows. A macro stamps out one exported
kernel per weight format and tile shape. Yes, this is template soup, and yes, I
opened this post by saying I cannot read template soup. My defence: rustc
type-checks the generic body once, before any copy exists, and when it
complains it points at my code. What the copies cost to compile is on the bill
at the end.

### Walking a tensor

Most kernels do not want a pointer. They want a tensor: a pointer plus a shape
and strides. `RawTensor` straps a `Memory` handle to its layout once, so a
kernel body does not redo offset arithmetic by hand. It even gives you chained
indexing:

```rust
let x = unsafe { tensor.indexed()[0][1][2] };
```

Nothing is allocated and no header is copied on the way. Each step is a
borrowed, rank-reduced view of the same tensor, the running element offset
rides along in the pointer metadata of a zero-sized slice, and only the last
index touches memory.

### Math without a vendor library

A pleasant surprise: Rust's `libm` simply compiles for the device. So the
default math path is Rust code that goes through the same pipeline as
everything else, with no libdevice in sight. NVIDIA's libdevice and AMD's OCML
are still available behind an opt-in `vendor-math` feature, for when you want
the vendor's version.

### One operation, one struct

An operation such as `Add` is a single struct in `clumsy-compute`. Its scalar
arithmetic is implemented on that struct per datatype pair (there is an
`impl BinaryOp<BF16, f32> for Add`, for example), the kernels are instantiated
with it, and the Tensor layer dispatches on the same type. There is no enum in
one crate mirrored by a string in a second and a switch in a third. Why?
Because it is all one language, so we can.

## Getting rustc to emit GPU code

None of this needs a custom compiler. It needs a nightly one, which is a
different kind of commitment (see the bill at the end).

**NVIDIA.** rustc has a `nvptx64-nvidia-cuda` target and rustup ships its
`core`. A kernel crate is a `cdylib` built for that target. What comes out is
PTX, NVIDIA's assembly text. The CUDA driver can assemble PTX itself when it
loads a module, which is the default here, or NVIDIA's `ptxas` can do it at
build time so the binary carries ready-made images. The processor and PTX level
come from ordinary rustflags:

```toml
[target.nvptx64-nvidia-cuda]
rustflags = [
    "-C", "target-cpu=sm_89",
    "-C", "target-feature=+ptx88",
    "-C", "panic=abort",
    "-C", "codegen-units=1",
    "-C", "debuginfo=line-directives-only",
    # ...
]
```

That last flag is a scar. PTX is text, its debug information is text too, and
the host binary embeds every kernel family. Full debug information made that
text too large to link. A second scar from the same file: a global `RUSTFLAGS`,
even an empty one, replaces the whole block, and your kernels quietly lose
their processor.

**AMD.** rustc also has `amdgcn-amd-amdhsa`. There is no prebuilt standard
library for it, so the builder uses `-Zbuild-std=core,alloc` and the result is
a native code object that the HIP runtime loads. Neither vendor compiles any
source at run time. The most a driver ever does is assemble that PTX.

A few things AMD's backend needs cannot be said in Rust, so the AMD build
loads a small
[LLVM pass plugin](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/src/hsa/amdgpu.cpp). My
favourite entry on its list: unless every atomic carries a metadata note
promising it only touches device-local memory, LLVM has to assume otherwise and
expands atomic min, max, and, or and xor into compare-and-swap loops on gfx10
and newer. hipcc attaches that note for C++. Rust has no syntax for it. Now a
plugin attaches it for Rust. The same plugin turns shared-memory markers into
real local-data-share globals and keeps `Global` pointers in the right address
space.

**SPIR-V.** There is an experimental path where Rust emits LLVM bitcode using
`wasm32-unknown-unknown` as a donor layout (nothing ever runs as WASM), and
LLVM's SPIR-V backend takes it from there to validated SPIR-V and WGSL. Today
it covers an F32 add and a bounded byte copy. It proves the door opens. It is
not a backend yet, and I will not call it one. This side started on rust-gpu.
The pivot came when my agent found that rustc could emit plain LLVM IR for
`wasm32` and that a few shims were enough to pipe it straight into LLVM. That
removed one important part, the one called "upstream".

The vendor intrinsics underneath are not handwritten either. A build script
reads LLVM's own TableGen records and generates the bindings, so the signatures
come from the compiler's source of truth instead of from my memory of it.

### A launch bound, smuggled through a comment

This is my favourite hack in the repository, and I say that with affection.

CUDA C lets a kernel declare `__launch_bounds__(256, 2)`: I will never be
launched with more than 256 threads per block, and I would like two blocks
resident per multiprocessor. The compiler budgets registers from that. In PTX
it is two directives in the entry's header, `.maxntid` and `.minnctapersm`.
Rust has no attribute for either.

What Rust does have is `asm!`, and nobody said an assembly block has to
contain an instruction. So when a kernel is declared like this:

```rust
#[clumsy_compute::kernel(launch = plan, max_threads = 256)]
pub unsafe fn clumsy_ggml_mmq_sum_parts(a: ProductArgs) { /* ... */ }
```

the [attribute macro](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute-macros/src/lib.rs)
puts this at the top of the device entry:

```rust
unsafe {
    ::core::arch::asm!(
        "// LAUNCH_BOUNDS: max_threads={threads}",
        threads = const { let n = 256; assert!(n > 0 && (n as u128) <= 1024); n },
        options(nomem, nostack, preserves_flags)
    );
}
```

That is an assembly block whose entire content is a comment. It emits no
instruction at all. But `const` operands are formatted into the template by
the compiler, so `max_threads` can be any constant expression, a const generic
included. rustc does the arithmetic, checks the range and writes the number
into the comment. The comment then survives all the way into the PTX. This is
rustc's raw output for a neighbouring entry, one that also asks for
`target_registers_per_thread = 128` on CUDA, trimmed:

```text
.visible .entry clumsy_ggml_mmq128_iq4_xs(
    .param .align 8 .b8 clumsy_ggml_mmq128_iq4_xs_param_0[152]
)
{
    ...
    // begin inline asm
    // LAUNCH_BOUNDS: max_threads=256 target_registers_per_thread=128
    // end inline asm
```

From there a [small scanner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/artifact/src/launch_bounds.rs)
in the artifact builder finds the comment inside the entry body. On SM89,
65,536 registers divided by 256 threads and 128 registers per thread gives
two blocks. The scanner writes that request into the header as real directives:

```text
)
.maxntid 256, 1, 1
.minnctapersm 2
{
```

It is about a hundred lines. It knows just enough PTX to not be fooled by
strings, block comments and nested braces, and it refuses an entry that already
carries bounds. Everything that hands PTX to NVIDIA runs it first: the image
builder, the Cargo packaging step and the load-time path.

AMD gets the same marker, but the budget counts vector registers per lane.
It never reaches assembly. The LLVM pass plugin from above reads the target
and wave mode, translates the budget to waves per SIMD, sets the
`amdgpu-flat-work-group-size` and `amdgpu-waves-per-eu` function attributes,
and deletes the evidence.

Is passing compiler hints through a comment in an empty assembly block a
respectable design? No. Does it give every entry compile-time-checked launch
bounds on two vendors without patching a compiler? Yes. I will take that trade
until rustc grows the attribute. (One more thing visible in that PTX: the whole
parameter list is a single 152-byte block. That is the one-struct argument from
earlier, as the assembler sees it.)

## The best part is no part

Elon Musk's line about engineering is "the best part is no part". The version
of it here: the best upstream is the one you become.

The pass plugin lives here. So does the code that generates the intrinsic
bindings. Where an intrinsic falls short I can drop down to a little `.ll`
file, as with that global load. The useful part of keeping it all in one
repository is that I can change the LLVM IR, the Rust wrapper and the first
kernel that uses it in the same diff. If the wrapper turns out to be awkward
to use, I find out halfway through writing the kernel, while the wrapper is
still open in the next tab.

That is not a complaint about upstreams, who owe me nothing. It is how I
get away with being my own upstream while the interfaces are still moving.

## Cargo is the build system

This is the part that surprised me most. Cargo's unstable artifact dependencies
let a host crate depend on another crate *compiled for a different target*:

```toml
# .cargo/config.toml
[unstable]
bindeps = true
```

```toml
# Cargo.toml: the same crate, twice.
[dependencies]
independent_kernel = { package = "external-kernel", path = "kernels" }

[build-dependencies]
independent-kernel = { package = "external-kernel", path = "kernels",
    artifact = "cdylib", target = "nvptx64-nvidia-cuda" }
```

The first line is the host library: the CPU path and the typed descriptors.
The second is the same source built as a CUDA artifact. The host's `build.rs`
receives the PTX and packages it (trimmed to the CUDA lines):

```rust
let mut module = clumsy_kernels_artifact::ModuleBuilder::new("external")?;
module.cargo_ptx("independent-kernel")?;
module.finish()?;
```

and the program picks it up with `clumsy_kernels::include_module!("external")`.
So `cargo build` compiles your kernels for the GPU and embeds them in the host
binary. No Makefile, no CMake, no "first install the SDK and run this
script".

So how big is the binary if I bring the whole lot? In one Linux build of
`clumsy-inference` that embeds the
[full default bundle](../development/distribution.md), the
[compressed kernel archives](../kernels/build-configuration.md#distribution-archives)
for all eleven families came to 134.04 MiB. That covered eleven CUDA
architectures and twenty-eight HIP architectures. The stripped executable,
**including** those archives, was 303.25 MiB. No second download for kernels.
You still supply the model weights and the appropriate driver or runtime.

Honesty corner: the AMD images do not ride on artifact dependencies yet. They
were meant to, exactly like the CUDA ones. The obstacle is Cargo, not AMD.
That target has no prebuilt `core`, so its artifact needs `-Zbuild-std`, and
artifact dependencies and build-std do not compose today. One open Cargo issue
asks for a way to configure build-std per artifact
([#12375](https://github.com/rust-lang/cargo/issues/12375)). Another is the
panic you get for trying the combination anyway
([#10444](https://github.com/rust-lang/cargo/issues/10444)). So a separate
builder command compiles the AMD images and the build script picks the code
objects up from a directory. It works. It is not as pretty, and the day Cargo
can do it, that builder gets shorter.

## Pick instructions with `cfg`, not with a list of cards

Different cards have different instructions, and a kernel library that pretends
otherwise ends up with `if gpu == "the one on my desk"`. Here a build script
reads the device rustflags (processor, PTX level, wave size) and prints `cfg`
predicates for the crate:

```rust
#[cfg(clumsy_cuda_cap = "ocp_fp8_conversion")]
// the native FP8 conversion instruction

#[cfg(not(clumsy_cuda_cap = "ocp_fp8_conversion"))]
// the software path, behind the same entry
```

There is also `clumsy_cuda`, `clumsy_hip`, `clumsy_min_ptx = "84"` and a few
more. The rule is that one shared kernel body picks an adapter by the
*capability* it needs, and every target keeps the same operations and entries.
The capability decides only how an operation is carried out. A test passing on
my card does not make my card the minimum requirement, and a card I could not
test is not disabled for the crime of being absent. The
[kernel architecture chapter](../kernels/architecture.md) has the long
version.

## The kernel owns its launch policy

Remember `plan`? Every exported kernel can attach one:

```rust
fn(&Argument, &Work, &LaunchContext<'_>) -> PlanResult
```

It runs on the host just before submission. The context hands it facts about
the actual GPU and about the actual compiled function: its workgroup limit, its
registers per work-item, its shared-memory use. Those are queried once when the
function is first resolved, then cached. The policy answers with launch
geometry, and the launcher validates the answer.

The point is containment. Workgroup sizes and grid shapes are algorithm knowledge,
so they live next to the algorithm. Application code never grows a drawer full
of per-kernel magic numbers.

## A driver with no compiler in it

The [driver layer](../design/native-driver.md) is small and owned by the
project. It loads the vendor's execution library at run time (`libcuda` or
`libamdhip64`) and nothing else by default: no NVRTC, no HIPRTC, no source
compilation API dragged through every deployment. On ordinary x86-64 Linux and
Windows the host builds against checked-in ABI declarations, so building it
does not need vendor SDK headers.

Two more choices worth knowing:

- A missing image or an unsupported entry is an **error**. There is no silent
  fallback to the CPU that leaves you wondering why the GPU job got slow.
- cuBLASLt and hipBLASLt are optional, dynamically loaded, and used for dense
  matrix multiply when you ask. The project has its own GEMM kernels, but
  tuning every matrix shape on every GPU family is a lot of weekends, and I
  would rather admit that than ship a slow one out of pride.

If you came here from Candle, you may have a question about the Tensor API:

```rust
let y = x.add(&x).await?;
let host = y.to_device(&Device::Cpu).await?;
```

Why on earth do I have to `await` an addition?

Suppose `x` lives on a CUDA or HIP device. The first line can return as
soon as the addition is submitted. The second owes me actual numbers I can
read on the CPU. Same spelling,
[different promises](../design/async-execution.md#await-has-an-operation-specific-meaning).

The funny part is that I originally wanted `async` for exactly one thing:
loading weights.

Why a tensor library owns a runtime at all is a longer story for another day.
[Episode 2](ep02-the-thread-is-the-lock.md) is that day.

## The CPU is the test harness

Because a kernel is a Rust function, `cargo test` can call it. The compute
layer supplies CPU versions of the things a GPU algorithm leans on: a
`SubgroupValue` is one lane's value on the device and a collection of logical lane
values on the host, shared scratch memory is an allocation, a staged copy is a
synchronous one. So the *same* reduction and scan bodies run as plain calls:

```sh
cargo test --locked -p clumsy-compute --test subgroup_value \
  same_reduction_and_scan_bodies_run_as_ordinary_cpu_calls
```

Open the test executable in ordinary `gdb`, put a breakpoint on the
`shuffle_xor` line in `row_sum` and run the test. Here are the first two
frames, paths trimmed:

```text
#0  subgroup_value::algorithm::row_sum ()
#1  subgroup_value::same_reduction_and_scan_bodies_run_as_ordinary_cpu_calls ()
```

There is the subgroup reduction. Its caller is
[the test](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/tests/subgroup_value.rs).
No GPU required.

It has limits and they matter. The host adapters execute the logical phases;
they do not simulate every interleaving of GPU threads. A CPU pass cannot prove
a barrier is in the right place or that an instruction exists on a given card.

Remember the promise in `Global`? In the
[Zstandard encoder](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-misc/kernels/src/zstd/sequences.rs)
I once wrapped a 160-byte local array in `Global`.
On the CPU that is a pointer to 160 perfectly good bytes. On AMD I had just
told the compiler that one thread's private scratch was in global memory.
The HIP kernel faulted. The fix was to pass `scratch.as_mut_ptr()` to the
same writer. A plain pointer, for once, said exactly enough.

One nice detail when a CPU launch does go parallel: each thread gets a
`Share { index, count }`, the CPU's answer to workgroup and grid coordinates. A GPU
work-item strides over single jobs. A CPU share takes *consecutive* jobs instead,
because neighbouring outputs written by different cores would fight over cache
lines, and a stride only known at run time would stop the element loop from
vectorizing. Same kernel, different way of cutting the work.

## The bill

Nothing above is free. In rough order of how much it hurts:

- **Nightly, permanently.** Kernel entry ABIs (`abi_ptx`, `abi_gpu_kernel`),
  structured const generics, specialization, `repr_simd`, target-gated `f16`.
  This is a [policy](../design/compilation.md), not a phase. It
  is also taste: nightly unlocks core intrinsics, custom SIMD, pointer
  metadata and specialization at the door, and given what this code leans on
  it is unlikely to ever build on stable. The toolchain is pinned and moved
  forward deliberately.
- **LLVM 23 on the build host** for the AMD path and for intrinsic generation.
  Loading images at run time needs none of it. Building them does.
- **`unsafe` is part of the interface.** Every kernel has a safety contract and
  someone has to keep it. The layers above (Tensor, NN) are where safe APIs
  live.
- **Generics are a kernel template engine, and the invoice arrives at compile
  time.** Yes, I remember what I said about Burn. One quantized product
  worker is instantiated once per weight format and tile shape: 13 formats
  times 9 shapes, 117 copies. Optimizing them took 239 seconds of a 285-second
  debug build until those workers were told to stay
  unoptimized in debug builds, which brought the crate down to about 23. In the
  same spirit, the build script that packages PTX spent longer *parsing* the
  kernels than rustc spent compiling them, because build dependencies are
  unoptimized in dev builds by default. One profile override and some threads
  took an embedded build from 281 seconds to 128.
- **It is alpha.** CUDA is the main optimization target. HIP shares the
  algorithms and has had less tuning. Operation support depends on backend,
  datatype and differentiation mode, and using the workspace as a dependency
  may not work out of the box yet.
- **No benchmarks in this post.** The bar a kernel is held to is a runtime
  within 1.25 times the matching PyTorch ATen kernel on the same card, with 1.5
  tolerated. That is a target, not a result. Numbers get their own post, with
  methodology, or they do not get posted.

## Where this goes next

The bottom of the stack is the least visible part and the reason the rest is
possible. The next episodes climb:

- **[Episode 2: the thread is the lock](ep02-the-thread-is-the-lock.md).** Why a
  tensor never leaves its thread, and the GPU driver and async runtime the
  project ended up owning because of it.
- **Episode 3: the autodiff engine.** Forward, reverse and Taylor mode on the same
  tensor stack, and what it takes to add a derivative rule next to a kernel.
- **Episode 4: `clumsy-inference`.** The first direct consumer of all of this: a
  local model server, and what the layers below let it get away with.

If you would rather read code than prose, start with the
[downstream kernel example](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/downstream-kernel-example/README.md):
`cargo run -- cpu` runs the kernel above with no GPU and no model download.
And if filling a gap turns out harder than it should be,
[open a discussion](https://github.com/Wireless4024/clumsy-tensor/discussions).
That is exactly the kind of bug I want to hear about.

---

*Working conditions, for the record. This post took more than half a dozen
rounds of "oh, and one more thing", and the project took a great many more.
The poor agent on the other end spent all of them working for a guy with no
stop sign. It is called Clumsy's Tensor for a reason, and the agent is not the
reason.*
