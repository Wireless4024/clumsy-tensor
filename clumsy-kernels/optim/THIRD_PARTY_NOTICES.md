# Licensing and third-party attribution

The source-package license expression is
`(MIT OR Apache-2.0) AND BSD-3-Clause AND MIT`. Original Clumsy code is available under
either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). The PyTorch portions
retain their BSD-3-Clause terms; the expression does not relicense those portions.

## PyTorch / ATen — BSD-3-Clause

[src/scalar.rs](src/scalar.rs) adapts AdamW scalar preparation and
evaluation sequences from
[PyTorch revision cf30153c4c131c8164ee7798e5022d810682e2cb](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb),
the `2.13.0+cu130` reference used by this project. Donor routines are in
`torch/optim/adam.py`, `torch/optim/adamw.py`, `aten/src/ATen/native/Lerp.h`
and the native CPU/CUDA pointwise and scalar-division primitives.

The complete upstream copyright notices, redistribution conditions and
disclaimer are in [LICENSE-PYTORCH](LICENSE-PYTORCH).

## bitsandbytes dynamic 8-bit moments — MIT

The dynamic codebooks and nearest-code search in [src/bnb8.rs](src/bnb8.rs),
[src/bnb8/codebooks.rs](src/bnb8/codebooks.rs), and the immutable
`tests/fixtures/bnb8-codebooks.bin` derive from bitsandbytes. Copyright (c)
Facebook, Inc. and its affiliates. The complete notice and license are in
[LICENSE-BITSANDBYTES](LICENSE-BITSANDBYTES).

Port inputs were the project author's earlier `bnb8.rs` codec and `optim.cu`
blockwise optimizer experiment. Their SHA-256 hashes were respectively
`96336159806dccc948a5cb5aa8ae64aeec05b54a4af93d1a70aabce7d5d60298` and
`bb18b26cef640619d33233624e4356fa1bd490fbad73def059aae382271935d4`.
The historical upstream donor revision of those experiments is unknown.

The separately verified upstream reference is bitsandbytes revision
[`a616886cacf86701514f0cb1d6be760f967481c0`](https://github.com/bitsandbytes-foundation/bitsandbytes/tree/a616886cacf86701514f0cb1d6be760f967481c0),
files `csrc/kernels.cu`, `bitsandbytes/functional.py` (dynamic map), and
`bitsandbytes/optim/optimizer.py` (block/state geometry). Their headers retain
the MIT notice; the root NOTICE additionally identifies separately licensed
PyTorch portions. That reference is not asserted to be the historical donor.

Changes: a shared phased CPU/CUDA/HIP execution adapter, logical 32-lane
reductions on wave32 and wave64, native F32/BF16 parameter storage, optional F32
master weights, the project's prepared AdamW/paper-NAdamW arithmetic, and an
always-checked nonfinite/invalid-scale status. The algorithm stages two
bank-shifted copies of each table and retains fresh F32 moments in worker state
until scale reduction and encoding. Codec compatibility does not imply full
bitsandbytes optimizer numerical parity.

The fixed little-endian codebook fingerprint (signed then unsigned F32 values)
is `ff5a4c58a17762b24ce188958754ff7fdc7e8dc9813f5154b09844c98d91e073`.

## NAdamW method

The Nesterov direction in `src/scalar.rs` is independently written from
Timothy Dozat's *Incorporating Nesterov Momentum into Adam* (ICLR 2016 workshop),
Algorithm 2, specialized to constant momentum:
https://openreview.net/pdf?id=OM0jvwB8jIp57ZJjtNEZ

It combines the current gradient corrected at step t with the first moment
corrected at step t+1. The second moment uses the unbiased correction from
Dozat's 2015 report, Algorithm 8, without the extra factor printed in the
2016 workshop pseudocode:
https://cs229.stanford.edu/proj2015/054_report.pdf

Weight decay is decoupled as in Loshchilov and Hutter (2019):
https://arxiv.org/abs/1711.05101
These are method citations; no paper-supplement or Optax source was copied.

## Redistribution

Retain the applicable copyright notices, license conditions and disclaimers in
source redistributions. Binary redistributions must reproduce the PyTorch
notices, conditions and disclaimer in accompanying documentation or materials.
This document and the four linked license files form a package-local notice
bundle. Separately compiled dependencies such as `libm` and `clumsy-compute`
retain their own licenses; their use is not an additional source port in this
package. Include their applicable notices when distributing linked code.
