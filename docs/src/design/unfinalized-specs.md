# Unfinalized specifications

Some contracts are not settled yet. Each entry states what the code does today,
the choices on the table and what each one costs, so a decision can be argued
from one page instead of from memory. Nothing here changes behaviour: the
linked pages own the current contracts, and those stay in force until an entry
is decided.

To weigh in, open an [issue](https://github.com/Wireless4024/clumsy-tensor/issues/new/choose)
and name the entry. A measurement, a workload that one option would break and
an option that is missing are all welcome. An entry leaves this page once its
owning page states the decision.

| Entry | Question | Today |
| --- | --- | --- |
| [N1](#n1-rounding-order-for-narrow-float-formulas) | Where does a narrow-float formula round, and may backends differ? | F32 working precision for BF16, native binary16 for F16, and a few formulas that follow a PyTorch reference's order |

An identifier starts with a letter for its area (N for numerics) and is not reused.

## N1: rounding order for narrow-float formulas

### The question

BF16 keeps eight significant bits, so a formula with several steps gives a
different result depending on where it rounds. There are three orders:

| Order | What it does |
| --- | --- |
| Staged | Rounds to the storage format after every step. PyTorch rounds after each eager tensor operation; inside one of its kernels the order depends on that kernel. |
| Round once | Evaluates the whole formula in F32 and rounds when the result is stored. |
| Native fused | Uses a narrow hardware instruction, such as a fused multiply-add that rounds once in BF16 or binary16. |

Two things are undecided:

1. Which order a new kernel uses by default.
2. Whether one backend may use an order that another backend cannot reproduce
   with its own instructions.

A single BF16 add, subtract or multiply is outside the question. It has one
correctly rounded result, and an IEEE F32 operation followed by a round reaches
it for every pair of encodings, NaN payloads aside. A native narrow instruction
can therefore serve those three without changing a value, and LLVM 23
currently selects one for them in the `sm_89` image.

### Today

Each line links to the page, code or test that owns it.

- **BF16 arithmetic** is defined as F32 working precision on CPU, CUDA and HIP.
  A BF16 fused multiply-add is an F32 FMA followed by a round, deliberately not
  the single-rounding BF16 instruction. [Narrow arithmetic](../kernels/narrow-arithmetic.md#rounding-and-deliberate-differences-from-support)
  owns this and gives an input where the two differ.
- **F16 fused multiply-add** rounds once in binary16: natively where the target
  has the instruction and, in the Full leaf, through F64 elsewhere. The same
  page owns it.
- **FP8** follows its Full and Approx leaves on that page. Full rounds once
  from an F32 FMA. Approx, the scalar multiply and division pass through native
  binary16 on targets that have it.
- **The F16 and FP8 ALU GEMM** offer an explicit half accumulator that rounds
  every multiply-add to binary16. Without native half arithmetic the Full
  policy emulates it in software and does not silently switch to F32.
  [ALU GEMM](../kernels/alu-gemm.md#native-mma-policy-and-launch-tuning) owns
  it, and the harness guide lists the
  [precision variants](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/benchmark-alu-gemm.md).
- **The FP8 matrix-instruction atoms** already depend on the image's PTX
  level. The FP16-accumulator atom is one instruction from PTX 8.7, an FP32
  instruction rounded to FP16 once per atom from 8.4 and a software atom below
  that, and the same page states that results are not bit-identical across
  levels.
- **Ordinary F32 and F64 Add, Sub and Mul operations**, and some composed
  operations, permit reassociation, contraction and signed-zero changes by
  default. `strict-math` restores ordinary evaluation, and Full and Accurate
  formulas are protected by default. See the
  [arithmetic policy](../kernels/arithmetic-policy.md#choose-the-control).
- **BF16 unary backward kernels** evaluate the derivative in F32 and round once
  at the gradient's storage, pinned by
  [`bf16_exports_round_the_scalar_rule_once_at_the_gradient_storage`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/unary/tests/backward.rs).
- **BF16 softmax backward** uses the stored BF16 probabilities, as
  [reductions](../tensors/operations.md#reductions-and-row-access) states, and for
  a BF16 gradient rounds their product with it before the F32 row sum
  ([`reduce/bf16.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/reduce/bf16.rs)).
  Stored probabilities need not sum to one. In
  [`bf16_softmax_uses_stored_probabilities`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/reduce.rs)
  three equal logits store `171/512` each, and an all-ones seed, whose exact
  gradient is zero, leaves `-171/262144` with either gradient dtype. The test
  records that PyTorch CUDA's BF16 result is nonzero there too. Rounding later
  would not remove that residual; recomputing the probabilities in F32 would.
- **BF16 RMSNorm** rounds the normalized value to BF16 before the weight
  multiply, which reproduces PyTorch CUDA. The
  [reduce family](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/README.md)
  owns it, pinned by
  [`rmsnorm_rounds_before_affine_and_keeps_bf16_logits`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/bf16_inference.rs).
- **Two model convolutions** choose their bias order by device. The Qwen-Image
  [VAE](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/qwen/image2_1/vae.rs)
  and the Qwen3-TTS
  [speaker encoder](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/qwen/qwen3_tts/speaker/layers.rs)
  round the convolution to its narrow dtype before adding the bias on CUDA and
  HIP, as PyTorch CUDA does, and keep the bias in the F32 accumulator on every
  other device, as PyTorch CPU does. The other biased model convolutions add
  the bias after a convolution in the input dtype on every device.
- **The shader backend** rejects native F16, BF16 and F64 computation. Its F32
  math leaves follow the shader environment, with no claim of bitwise agreement
  with the CPU or another GPU. See its
  [numerical policy](../backends/spirv.md#current-profile-and-numerical-policy).
- **Model comparisons** use PyTorch CUDA references. Native backends must match
  saved BF16 logits element by element at a strict tolerance, while the CPU,
  which rounds BF16 differently by design, is gated on perplexity. See the
  [text-model reference gates](../development/testing.md#text-model-reference-gates).

So the tree already holds all three ideas at once: F32 working precision as the
general rule for BF16, a PyTorch reference's staging where a pinned comparison
needs it, and native binary16 instructions, which F16 and some FP8 paths use
and which already make one FP8 result depend on the PTX level.

### Options

| Option | What it buys | What it costs |
| --- | --- | --- |
| **A. Staged by default**, with PyTorch CUDA as the reference | An element-wise comparison with PyTorch is exact wherever PyTorch stages the same way, uses the same function implementations and folds in the same order. Needs only correctly rounded single operations. A native narrow instruction for one add, subtract or multiply gives the staged value exactly, so non-fused native instructions stay usable at every step. | One rounding error per step, so it is the least accurate order for a formula of several steps. Cannot use a fused narrow instruction. PyTorch's staging inside a kernel is an implementation detail, not a specification: it has to be traced per operation and can change between versions. It says nothing about reductions, whose fold order PyTorch does not define. |
| **B. Round once by default**, staged only where a pinned reference needs it | The most accurate order for a formula of two or more steps on BF16 and FP8 storage. Needs only F32 arithmetic, which CPU, CUDA and HIP all have. | Differs from PyTorch on some inputs, so those comparisons need a tolerance or an independent reference, and a test that pins PyTorch's bits has to change when a kernel moves. Uses no narrow instruction, and for a single multiply-add it can be one unit off where a native fused instruction is correctly rounded. Bit identity across backends also needs `strict-math` wherever a formula uses the ordinary F32 operations that default builds may contract or reassociate. Offers nothing for F32 storage, which has no cheap wider working type. |
| **C. Native order per backend** | Every backend uses its best instruction. A backend that lacks one, such as the shader profile, which has no native narrow float computation, no longer sets the floor for the others. A native fused multiply-add is correctly rounded, and it is faster where arithmetic dominates. | Results differ between backends and between processors of one vendor. "Same output on CPU and both GPUs" stops being a usable check for the affected kernels, and every cross-backend comparison needs a tolerance. Where PyTorch does not use the same instruction, the strict element-wise model gates are at risk and need a tolerance or a new reference. No reference says which answer is right. |
| **D. CUDA is the contract**: CUDA may use a native instruction, other backends follow a compatible path | One backend's result is the specification, and it is the backend whose PyTorch reference the strict gates use. CUDA never waits for another backend. | Every other backend either reproduces CUDA's rounding where it lacks the instruction, or is allowed to differ, which is option C for that backend. The only exact device reproduction in the tree is the binary16 one through F64, at the cost below; there is none for BF16. A native instruction that PyTorch does not use moves CUDA away from the PyTorch results the tree matches today, with the same risk to the strict gates as C. NVIDIA's behaviour becomes the specification, per architecture. |

Facts that bear on the choice. The timings come from the in-tree
[ALU GEMM harness](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/benchmark-alu-gemm.md)
on an RTX 4080 (`sm_89`, `release-ggml` image) at 1024³, 2048³ and
4096×4096×512, median of nine samples.

- **Where arithmetic dominates, the narrow instruction is faster.** FP16
  storage with the native half accumulator (`f16_f16`) ran 1.24, 1.42 and 1.38
  times faster than the same storage with an F32 accumulator (`f16_f32`).
  Not all of that is the instruction: F32 storage with an F32 accumulator
  (`f32_f32`), which converts nothing, was only 1.06, 1.12 and 1.21 times
  slower than `f16_f16`, so operand conversion and register width account for
  part of the gap.
- **It is also the less accurate one.** The half accumulator rounds every
  multiply-add to binary16 and can overflow before the final store, so that
  speed is paid for in accuracy as well as in portability.
- **The one exact fallback in the tree is expensive on this GPU.** Where the
  binary16 instruction is missing, the Full leaf reproduces it through F64, and
  [narrow arithmetic](../kernels/narrow-arithmetic.md#rounding-and-deliberate-differences-from-support)
  limits that route to binary16 operands. The F64 GEMM (`f64_f64`) ran 33, 37
  and 35 times slower than `f16_f16`, before the two conversions per step that
  an emulation adds. That ratio stands in for a GPU taking the F64 route; no
  CPU ratio was measured.
- **F64 is not the only exact route, and the others are unmeasured.** The
  tree's test oracle reaches the same binary16 result with integers. No
  integer or F32-based emulation exists for a device, and the shader profile,
  which rejects F64 and wide integers, would need one built from 32-bit
  operations. The tree has no exact fallback for a BF16 fused multiply-add.
- **Where memory dominates, the instruction is not expected to show.** Dense
  pointwise BF16 kernels are bound by launch cost and memory traffic. No
  in-tree harness measures this.
- **Instruction availability is uneven.** LLVM 23 selects a BF16 fused
  multiply-add for NVIDIA `sm_80`, `sm_86` and `sm_89` and not for `sm_75`. It
  assembles a packed one for AMD `gfx1250` and rejects it for `gfx1201`. Other
  processors were not checked.
- **Reductions are a separate axis.** Their result depends on fold order and
  accumulator width under every option. Native full sums already follow a
  pinned PyTorch CUDA schedule, as the
  [reduce family](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/reduce/README.md)
  describes, which shows how specific a contract on a sum has to be.

### Current leaning

The owner leans towards native order, option C: a backend that has a narrow
instruction uses it, and the others are not made to reproduce it. The two GEMM
measurements are the reason. The native half accumulator was the fastest
variant measured, and the only exact device fallback the tree has for a missing
instruction, F64, was 33 to 37 times slower on the measured GPU. This is a
leaning, not a decision, and the costs listed for C are the ones to argue with.

### Until this is settled

- Behaviour stays as listed under Today above. Moving a kernel from one order
  to another is a numerical contract change and needs its own decision.
- PyTorch CUDA stays the reference for model comparisons.
- A refactor may name which order a kernel uses, provided no result changes.

### What would settle it

- A model-level result (perplexity, top-1 or a training curve) that moves
  between two orders, with the model size it happens at.
- The strict element-wise model gates rerun with a native narrow instruction in
  the path, to see whether they hold.
- The BF16 single-rounding multiply-add measured in a kernel where arithmetic
  dominates. The intrinsic crate binds the binary16 fused multiply-add and not
  the BF16 one, so there is no number for it.
- A backend that cannot provide correctly rounded F32 add, subtract and
  multiply, since options A and B both assume it. The
  [WGPU provider](../backends/wgpu.md) on a Mac compiles with fast-math, so it
  is the first one to check.
