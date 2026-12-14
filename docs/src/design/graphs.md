# Derivative graphs, model capture and native replay

## Why higher-order derivatives are a core feature

Higher-order differentiation grew out of an early discussion with Clumsy about
unsupported HVPs and a simple response from the owner: "why not?" That became a
design goal: derivative computations should compose through the same Tensor
surface, rather than stopping at a detached first gradient.

JVP and Taylor mode now have their own public interfaces and operation
capabilities. They serve different numerical questions:

| Mechanism | What it makes possible |
| --- | --- |
| VJP / JVP products | Apply a Jacobian or its transpose to a direction without materializing the full Jacobian. |
| Graph-producing derivatives | Keep supported derivative dependencies available for another differentiation step, including Hessian products. |
| Repeated JVP jets | Build a series along a polynomial input path through repeated forward derivatives. |
| Automatic Taylor propagation | Propagate whole coefficient series through a supported recorded graph in one traversal. |

This supports scientific workloads such as parameter sensitivity, curvature
products and PDE residuals with the same underlying arithmetic. Taylor rules
are explicit capabilities; a JVP implementation alone does not supply one.
The aim is arbitrary-order composition, with no fixed public order cap for
jets. Usable orders still depend on operation coverage, retained graph size,
memory and numerical accuracy. Registering a dtype also does not give every
operation a derivative rule.

See the [transform guide](../tensors/derivative-transforms.md),
[Taylor guide](../tensors/taylor.md), and
[coefficient traversal](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/autograd/taylor.rs).

## Three structures with different purposes

Several layers retain structure, for different purposes:

| Structure | What it retains | Why it exists |
| --- | --- | --- |
| Tensor derivative graph | Producer relationships, saved values and registered derivative rules. | Compose VJPs, JVPs and supported Taylor transforms after forward operations execute. |
| NN forward capture | An observed evaluation recipe, named state, intermediate layouts and owner-supplied shape rules. | Export that computation and analyze declared input-axis flow. |
| Native CUDA/HIP launch graph | Captured launches and retained resources for a compatible execution signature. | Reduce repeated submission work, such as eligible resident one-token decode. |

The derivative engine relies on supplied rules and their declared capabilities;
it is not automatic differentiation of arbitrary Rust source. NN capture has
its own supported-operation and input-shape boundaries. Native replay has
resource and execution restrictions and does not replace the model recipe or
the derivative graph. None of these currently supplies a general fusion
compiler.

Optional axis analysis uses the forward trace's existing value IDs and typed
operation rules. It can propagate a declared token dimension through a supported
residual path and derive intermediate shapes/strides without executing another
forward. Fixed state geometry and explicit view dependencies remain separate.
Unsupported relations report where propagation stops. This metadata analysis
does not change the exported recipe's exact boundary contract or prepare/tune a
native replay graph; see [axis inference](../models/capture.md#infer-declared-input-axes).

Native FP8 encoding and paged-attention capture keep scale preparation on the
device. Captured encoder status is reset by a captured device memset on every
launch, and checked after execution before success is returned. Invalid data can
therefore fail one replay without poisoning the next valid replay.

This validation is not rollback of output buffers. A failed launch may have
written provisional storage; the decoder's page transaction decides when it is
safe to publish it. For [supported decode shapes](../models/decoding.md#native-decode-replay),
the runner refreshes fixed-address inputs; public logits are snapshots.
Streaming weights, encoded-weight model qualification and backward capture have
separate limits. Forward-recipe capture still rejects quantization
and quantized matmul, despite the native FP8 replay support.

See [autograd](../tensors/autograd.md), [Taylor mode](../tensors/taylor.md),
[forward capture](../models/capture.md) and the
[native decode runner](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/decoder/replay.rs).

[All design chapters](index.md).
