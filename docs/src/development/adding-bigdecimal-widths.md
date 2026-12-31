# Adding a BigDecimal width

The built-in decimal names describe the **entire stored value**, including the
scale. Correctness means rounding each supported arithmetic operation to its
declared significant-digit context. It does not mean keeping an extra limb
outside that width or promising every final digit after an arbitrarily long,
ill-conditioned calculation.

| Name | Rust value | Signed coefficient | Scale | Bytes | Default digits |
| --- | --- | --- | --- | --- | --- |
| `DType::DECIMAL128` | `BigDecimal<3>` | 96 bits | I32 | 16 | 28 |
| `DType::DECIMAL512` | `BigDecimal<15>` | 480 bits | I32 | 64 | 144 |

These are custom finite decimal formats, not IEEE decimal encodings. A value is
coefficient times ten to the negative scale. Half-even is the default.
`MathContext` is an operation parameter, not a stored field.

## Choose the representation and precision

For an I32-scale value with `N` U32 coefficient limbs, the complete width is
`32 * (N + 1)` bits and the size is `4 * (N + 1)` bytes. Natural Rust alignment
is four bytes. `BigDecimal::<N>::max_precision()` gives the largest uniform
decimal precision whose full coefficient range fits the signed integer.

For example, a future total-width Decimal1024 would use `BigDecimal<31>`:
128 stored bytes, a 992-bit signed coefficient and 298 default digits.
`BigDecimal<32>` occupies 1056 bits once its scale is included.

The generic numeric type already supports arbitrary limb counts. The owning
implementations are `clumsy-compute/src/dtype/big_decimal.rs` and
`dtype/big_integer/limbs.rs`. `Magnitude<N>` holds four coefficient widths of
scratch (`[[u32; N]; 4]`) and flattens them for arithmetic. It does not require
`N` to be a power of two.

Construction preserves coefficient and scale exactly. Some raw coefficients
have one more digit than the uniform arithmetic context. Such a value can round
under addition of zero. Identity, copy and selection preserve stored parts;
ordinary arithmetic follows the context.

Add the named constant in `clumsy-compute/src/dtype.rs` and check its
`bit_width()` and `size_in_bytes()` against the Rust type. `DType::ALL` contains
one representative per enum family; do not add every width to that list.

## Preserve the transfer contract

A multiple-of-16 value size preserves 16-byte alignment across every element
offset **when the allocation origin is 16-byte aligned**. It does not change the
type's natural alignment or align an arbitrary stack address.

The existing Tensor CPU allocator requests 64-byte base alignment; CUDA storage
reports 256-byte base alignment. HIP's reported guarantee is conservative;
qualify actual native accesses before claiming execution support.

`Memory::copy_to` streams bounded chunks and checks effective source and
destination alignment. Appropriately aligned 16/64-byte values can therefore
use regular vector-sized chunks, including future shared-memory staging.
The shared destination must also satisfy that alignment. No staging kernel or
throughput gain is established merely by choosing this representation.

`memory::alignment::<V>()` requires 16-byte alignment for a complete 16-byte
transfer, even if `align_of::<V>() == 4`. GPU
`load/store::<BigDecimal<3>>()` therefore needs a 16-aligned effective address.
Tensor element strides preserve an aligned base. Local values and parameter
fields have only their declared layout guarantees.

Current bound/fill parameters use ordinary Rust field copies. Reduction, GEMM and
conversion coefficient transport use U32 pointers with `Memory::copy_to`.
Do not replace those with a whole-value load that strengthens alignment without
proof. Do not add `repr(align(16))` to generic `BigDecimal<N>`: other widths would
gain padding and violate their current padding-free memory representation.

## Register the compiled kernel surface

Keep algorithm bodies shared, but register decimal Tensor entries only on the
host: CUDA/HIP family catalogues do not export them. Decimal arithmetic uses
one scalar value per logical worker; primitives retain their packet dispatch.
A width registration must not impose `VectorElement`, binary float constants
or fractional powers on every large scalar.

| Owner | Registration |
| --- | --- |
| `clumsy-kernels/binary/src/exports.rs` | Binary arithmetic and comparisons/min/max |
| `clumsy-kernels/unary/src/unary_exports.rs` | Unary entries, including full-width affine parameters, scalar bounds and real exponents, and U32 integer exponents. Register gradient storage and mapper where supported; `Asin` is forward-only. |
| `clumsy-kernels/ternary/src/ternary.rs`, `ternary/src/clamp.rs` | Scalar `map` selection for U8/U16/U32/I64 masks and broadcast tensor clamp |
| `clumsy-kernels/ternary/src/fma.rs` | Fused multiply-add with three tensor operands |
| `clumsy-kernels/data/src/exports.rs` | Fill and copy |
| `data/src/cast.rs`, `data/src/checked_cast.rs` | Binary conversion pairs |
| `clumsy-kernels/reduce/src/exports.rs` | `decimal_entries!` registers explicit input and sum accumulator widths, row maxima, min/max and U32 index reductions |
| `clumsy-compute/src/nn/tile.rs`, `clumsy-kernels/nn/src/gemm/decimal.rs` | `Decimal` tile and epilogue, host GEMM entries for registered widths |

Kernel names identify complete stored width, for example
`clumsy_sum_to_decimal512`. Rebuild artifacts when changing the width behind
a name: the former parameter ABI is not interchangeable with the new one.

## Size elementary scratch independently

The `registered_decimal_widths!` table in `clumsy-compute/src/dtype/big_decimal.rs`
supplies each stored width, elementary, cube-root and special guard widths, and kernel
suffix. Generic callers use `DecimalElementary` for the elementary methods and
`RegisteredDecimal::default_context` for the width's default context.
For `(N,A,C)=(3,9,10)` and `(15,33,46)`, `A` is the interval/Sqrt/Rsqrt
working coefficient width, and `C` is the separate Cbrt width. Both use I64
working scales. These local work types do not become Tensor dtypes.
The `Asin` half-angle square root and Gaussian reciprocal square roots retain
`A`-limb precision with `2*A+1` radicand limbs. Gaussian evaluation needs
`A` to hold a squared raw coefficient times two and one extra decimal digit
for exact halving. For `Powf`, the guard must hold all
stored coefficients plus four extra bits for exact fifth-power comparisons.

Cbrt's integer radicand needs at most `3*p+3` decimal digits and its floor root
has exactly `p+1` digits. The current `C=3*N+1` bound provides room for that
radicand, including raw signed minima and every stored-scale endpoint.
Carry both the discarded rescale remainder and the exact cube remainder into
the final sticky bit. A future width must retain the same exact-rounding proof.

Exp2 preserves exact integer powers and midpoint cases before interval
evaluation. Its original widened input may need 38 exact halvings, so verify
that `A` accommodates the raw source coefficient plus 38 additional digits.
Perform these halvings before multiplying by the directed ln(2) constant:
a full working-precision product may have no coefficient space left for exact
halving. Retain the finite guard-capacity failure contract for interval leaves.
The [scientific guide](bigdecimal-scientific.md#base-two-exponential-and-real-cube-root)
describes the formulas and independent reference qualification.

## Size GEMM, reduction and conversion scratch independently

`clumsy-kernels/reduce/src/decimal.rs` has input width `N` and accumulator
width `A`. Current pairs are `(3, 6)` and `(15, 30)`.

| Input | Accumulator digits | Output digits |
| --- | --- | --- |
| Decimal128 | 57 | 28 |
| Decimal512 | 288 | 144 |

The accumulator sign-extends the coefficient, preserves its scale, sums at its
own context, then rounds once to the output context before narrowing. High
words must match sign extension before accepting the narrowed coefficient.
Finite wider accumulation does not make arbitrary-scale sums exact.

A maximum U64 bucket count can add 20 decimal digits to a raw input coefficient
near minimum scale. Check that capacity explicitly; doubling a tiny limb count
is not a universal proof. A future `(31, 62)` pair would provide 596 accumulator
digits and 298 output digits.

GEMM has a separate working policy: `(N, A) = (3, 9)` and `(15, 33)`,
with 86/317 significant digits and I64 scale. The `A=2*N+3` policy retains full
raw input products and U64 contraction-count magnitude growth at a common scale.
Confirm that bound for a new registration; it does not make arbitrary-scale
cancellation exact. Widen before multiplying, and preserve I64 intermediate
scales even though the registered stored scale is I32.

`BigDecimal::load_widened_parts` streams the coefficient and scale for both
families. Their `round_then_narrow` boundary first rounds at destination precision,
validates sign extension, and handles a normalized scale below I32 minimum by
exact re-expression when the stored context permits it. Do not introduce a whole
wide-value global load or register the local working type as a Tensor dtype.

`clumsy-compute/src/dtype/big_decimal/conversion.rs` has an independent 80-word
scratch backing. Import reconstructs the exact finite binary value and rounds
once to the destination decimal context. The largest exact F64 import requires
fewer than 2548 coefficient bits; narrowing the destination does not reduce
that scratch requirement.

For binary export, `WORDS >= N + 34` is a sufficient conservative bound after
decimal-exponent rejection. Compile-time guards reject registrations exceeding
the backing. Revisit the proof before enlarging it. Keep binary rounding
decisions in integer arithmetic and preserve the divisor separately from
division's normalization scratch.

Register width pairs directly in `conversion.rs` and `decimal_cast_pairs!`:
widen the stored coefficient and scale exactly, and narrow with destination
half-even rounding and checked coefficient/scale handling. Integer imports
must fit the coefficient exactly; integer exports check the entire coefficient
after exact rescaling. Never stage these conversions through F64.

Include the width in `operation::creation` for scalar constants and `eye`.
For `arange`, check that the guard can hold the raw step coefficient times
any addressable index. The count depends on exact comparisons with those products.

## Generic constants and cache capacity

`BigDecimal::<N,S>::pi(&context)` and the related e/logarithm/pi-fraction
getters are generic over the coefficient width and both supported scale types.
A new standalone scalar width needs no constant registration. They validate
the output context, use certified cached prefixes when sufficient, and fall
back to bounded integer series in four-width scratch. Tensor/native operation
registration is still a separate step.

If expanding the cache, regenerate `big_decimal/constants/precomputed.rs`
through `cargo xtask math-constants --decimal-digits <places>`.
The generator rounds the prefix length upward to nine-digit chunks and checks
the floor from independent interval endpoints. Raise `--precision-bits` if
needed, and keep its finite generator capacity in mind. Check the same options
without writing before committing a new table.

For trigonometry, request directed pi/2 at the elementary working precision.
Using a rounded output-width pi as an exact reduction constant loses phase for
large inputs. Qualify near-root cancellation and nearest-quadrant boundaries,
including quotient counts larger than I64, and preserve `RoundingUncertain`
when the available work width cannot certify the phase or final rounding.

## Register elementary certification capacity

The [width table](#size-elementary-scratch-independently) explicitly pairs each
stored width with an I64-scale working width: `(3, 9)` and `(15, 33)`.
These happen to match the current GEMM work sizes, but elementary evaluation
has its own enclosure and certification argument. Do not infer a new width's
correctness from GEMM accumulation capacity.

For a new pair, establish exact raw coefficient widening, certified argument
reduction, capacity for directed arithmetic and inward endpoint rounding,
intermediate scale bounds, and checked output narrowing. The strict endpoints
passed to inward rounding must be nonzero. Handle exact identities and domain
failures before strict-interval rounding; in particular, `log(1)` is exact zero
and `log(0)` is a domain failure. Keep a finite precision ceiling and
`RoundingUncertain` when the two rounded endpoints do not agree.

Square root additionally requires room for an integer radicand of at most
`2*p+2` digits, where `p` is the new width's maximum output precision.
Its integer root supplies one guard digit, and an exact remainder supplies the
sticky bit to the shared rounding owner. Do not send exact roots through a
strict-interval endpoint rule. Logarithm must retain exact near-one subtraction,
signed interval reconstruction and sufficient I64 exponent headroom.

The width table generates the scalar adapters and terminal backward rules in
`clumsy-compute/src/ops/decimal.rs`. Register the host forward and backward
entries separately. A stable primal tanh does not by itself supply
a stable gradient: retain TanhSlope evaluation and the Exp dependency of
Expm1's derivative. Both decimal Tanh variants use certified evaluation.

## Wire Tensor dispatch and gradient ownership

Register supported widths in the shared runtime scalar list and the relevant
family capabilities. A blanket `BigDecimal { .. }` admission would promise
kernels that are not compiled.

| Owner under `clumsy-tensor/src` | Purpose |
| --- | --- |
| `capabilities.rs::runtime_scalars!` | Shared unary/binary scalar registration and training precision |
| `execution.rs`, `execution/unary.rs` | Typed scalar traversal and operation admission |
| `data.rs` | Typed constants, exact ones, copy |
| `cast.rs`, `reduce.rs`, `selection.rs`, `selection/clamp.rs` | Family dispatch |
| `operation/fma.rs` | Fused ternary signature, execution and derivative admission |
| `nn.rs`, `nn/backward.rs` | Portable matmul dispatch and same-width graph-capable matrix derivatives |
| `execution/family.rs`, `autograd/leaf.rs` | Gradient services and same-width decimal cotangents |
| `tensor_mut.rs` | Gradient accumulation |
| `autograd/functional.rs`, `autograd/unary/graph.rs` | Transform domain and recipe admission |
| `autograd/jet.rs`, `autograd/series.rs`, `autograd/jacobian.rs` | Exact order factors/divisors and coordinate bases |
| `data/composition.rs` | Narrow/cat admission and decimal padding adjoint |

The width table also invokes `decimal_recipes!` in
`clumsy-compute/src/ops/backward/recipe.rs`; adding a width needs no separate
recipe registration. Known binary operations also need
`BinaryOp::OP`: a forward implementation without its identifier cannot select
the built-in binary derivative rule.

Extend the explicit dtype arms in `autograd/series.rs::degree_scale` and
the dtype-aware Taylor capability admission in both CPU and native unary owners.
Keep primitive Tanh's configured admission policy separate from decimal
certification. A new decimal width needs ordinary integer degree construction,
not an F64 reciprocal.

Decimal gradients currently use the value's own width. An F32 cotangent override
on a decimal leaf rejects. A different gradient policy is a separate contract.
Decimal matmul must keep the graph-capable same-width rule; its configured
primitive path uses binary working precision. Route decimal dispatch directly
to its ordinary kernel so it never depends on vendor BLAS initialization.

## Generate references for the actual width

The width-specific generators accept `--limbs 3` or `--limbs 15`. Extend that explicit target
list and the fixture selectors for a new registration.

```sh
python3 clumsy-compute/tests/big_decimal_mpfr.py --limbs 3 --write
python3 clumsy-compute/tests/big_decimal_mpfr.py --limbs 15 --write
python3 clumsy-compute/tests/big_decimal_conversion_mpfr.py --limbs 3 --write
python3 clumsy-compute/tests/big_decimal_conversion_mpfr.py --limbs 15 --write
python3 clumsy-compute/tests/big_decimal_gemm_mpfr.py --limbs 3 --write
python3 clumsy-compute/tests/big_decimal_gemm_mpfr.py --limbs 15 --write
python3 clumsy-compute/tests/big_decimal_elementary_mpfr.py --limbs 3 --write
python3 clumsy-compute/tests/big_decimal_elementary_mpfr.py --limbs 15 --write
python3 clumsy-compute/tests/big_decimal_sqrt_log_mpfr.py --limbs 3 --write
python3 clumsy-compute/tests/big_decimal_sqrt_log_mpfr.py --limbs 15 --write
python3 clumsy-tensor/tests/big_decimal_sqrt_log_ad_mpfr.py --limbs 3 --write
python3 clumsy-tensor/tests/big_decimal_sqrt_log_ad_mpfr.py --limbs 15 --write
python3 clumsy-compute/tests/big_decimal_constants_mpfr.py --write
python3 clumsy-compute/tests/big_decimal_trig_mpfr.py --limbs 3 --write
python3 clumsy-compute/tests/big_decimal_trig_mpfr.py --limbs 15 --write
python3 clumsy-tensor/tests/big_decimal_trig_ad_mpfr.py --limbs 3 --write
python3 clumsy-tensor/tests/big_decimal_trig_ad_mpfr.py --limbs 15 --write
```

Run without `--write` to verify saved fixtures. Metadata records limbs, complete
storage bits, precision and rounding. Arithmetic expectations combine exact
rational rounding, directed MPFR enclosures and Python decimal. Cube follows
rounded square followed by rounded multiply. GEMM expectations follow the
explicit work-product, work-add, output-round sequence and also record the
rounded exact dot so finite-guard differences remain visible. Elementary
expectations use directed MPFR functions and independent integer rounding;
TanhSlope is referenced through `1/cosh(x)^2`, with all ordinary rounding
modes and saturated derivative tails covered.

Rounding an old wider fixture with production code is not an independent
narrower reference. At binary export boundaries, first construct an actually
representable decimal input and then compute its expected binary bits. When the
midpoint cannot be stored, test neighboring decimal values on both sides.

Use typed inputs for decimal tails. Importing an F64 approximation cannot recover
digits already missing from the source.

## Acceptance evidence

The arithmetic, conversion, GEMM, scientific, width and higher-order targets cover
dense, offset, transposed, broadcast and empty values; full-width parameters;
reductions; actual seeds; selection; and graph Jacobians.

```sh
cargo test -p clumsy-compute --test big_decimal --test big_decimal_conversion --test big_decimal_gemm --test big_decimal_elementary
cargo test -p clumsy-compute --test big_decimal_constants --test big_decimal_trig --test big_decimal_sqrt_log
cargo test -p clumsy-kernels-nn --features std,alloc,bigdecimal --test decimal
cargo test -p clumsy-tensor --no-default-features \
  --test big_decimal --test big_decimal_conversion --test big_decimal_scientific \
  --test big_decimal_widths --test big_decimal_higher_order --test big_decimal_gemm
```

The focused CPU trigonometry Tensor target is `big_decimal_trig`. Include both
registered widths. Generic constant fixtures also cover unregistered scalar
widths without adding them to the kernel catalogue.

Freeze the candidate before independent review. Record its commit, features,
reference metadata and command results. Keep CPU execution, native execution
and source review distinct; CPU decimal evidence does not qualify a GPU kernel.
See [BigDecimal scientific execution](bigdecimal-scientific.md) for current
evidence and [Completing higher-order differentiation](higher-order-differentiation.md)
for derivative contracts.
