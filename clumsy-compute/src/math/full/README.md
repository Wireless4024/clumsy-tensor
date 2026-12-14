# Attributed unary math adapters

Clumsy retains the following donor implementation notes and source attribution.
The public full-domain helpers are reexported by `clumsy_compute::math`, including
Expm1; the historical private-helper descriptions below refer to the donor API.
The separate bounded RNG helpers are not replaced by this port.

The full-domain Sin/Cos and Exp/Tanh adapters take universal constants,
reduction splits, the `2/pi` digit table and logarithmic branch cutoffs from
the generated `math/constants.rs`. Their compiled bits
retain the pinned donor's values, including its shortened splits and directed
cutoff rounding. Fitted polynomial coefficients, IEEE masks and algorithm-specific
power-of-two thresholds remain local; generation does not replace the algorithms.

## Licensing

The copied libm implementations and retained Sun Microsystems portions are
covered by [LICENSE-libm.txt](LICENSE-libm.txt) and the notices collected in
[LICENSE-SunPro.txt](LICENSE-SunPro.txt). Source headers retain the applicable
original notices. The [package attribution inventory](../../../THIRD_PARTY_NOTICES.md)
also identifies the sine/cosine kernels, medium reduction and CUDA Tanh adapter,
alongside the separately licensed SLEEF and Juffa implementations. The retained
Exp2 F32 source also carries David Schultz's BSD-2-Clause notice, reproduced in
[LICENSE-libm-exp2f.txt](LICENSE-libm-exp2f.txt).

## Exp

`exp.rs` and `expf.rs` derive from `rust-lang/compiler-builtins`, package `libm`
version `0.2.15`, commit `a4c748f72a1dce652cc3e41c3a8425731bd1519a`,
paths `libm/src/math/{exp,expf}.rs`. The release array-lookup macro arm in the
parent `full.rs` comes from `libm/src/math/mod.rs`; its read form selects the
input sign bit (0 or 1), and its mutation forms serve the retained SinCos
range reducer. Original FreeBSD/Sun Microsystems headers are retained in both
files; the complete upstream `libm/LICENSE.txt` is `LICENSE-libm.txt`.

The adapter omits four discarded `force_eval!` calls, two now-unused
exception-only constants and two obsolete inexact-forcing comments. These
volatile exception-forcing evaluations allocate CUDA local memory despite
having no returned-value effect. `expf.rs` also selects its rounding half
(`0.5` or `-0.5` by the input sign) instead of indexing upstream's two-entry
`HALF` table: same values, and no private byte table for the shader backend's
pointer legalization to reject. All result-producing arithmetic, thresholds,
coefficients, range reduction, scaling calls and special-value branches remain
unchanged. Scaling uses the unmodified `libm` dependency.
The parent module permits the retained upstream-only `assert_no_panic` test cfg.

The public numerical contract belongs to `UnaryOp<Exp>` and its operation marker,
not these internal helpers. No floating-point exception-flag guarantee is made.
General Log uses the unmodified `libm` dependency. Native activation
software fallbacks and explicit software derivative leaves also use these
adapters instead of CUDA's different general-Exp evaluator. Native activations
retain vendor/shader selection; explicit software derivative leaves stay software.

## Erf

`erff.rs` and `erf.rs` derive from the same pinned package and commit, paths
`libm/src/math/{erff,erf}.rs`, with their original notices. They call the adapted
F32/F64 exponentials; every coefficient, threshold and branch is unchanged.
The F64 word helpers come from `libm/src/math/mod.rs`. Every software Erf/Erfc
route uses these files, including NormCdf and full GELU. Vendor-math keeps its
ordinary vendor functions. Host tests compare returned bits with the `libm`
dependency; native results require device checks.

## Tanh

`tanh.rs`, `tanhf.rs`, `expm1.rs` and `expm1f.rs` derive from the same pinned
package and commit, paths `libm/src/math/{tanh,tanhf,expm1,expm1f}.rs`.
Original FreeBSD/Sun Microsystems and float-conversion headers are retained;
`LICENSE-libm.txt` also covers these files.

The adapter omits four discarded `force_eval!` evaluations, two now-empty
helper guards and one obsolete underflow-forcing comment. All result-producing
arithmetic, constants, integer predicates, range reduction, reconstruction and
scaling remain unchanged. The high-word comparisons in the F64 wrapper are
preserved exactly. The `0/x` expressions remain because they produce NaN results.

The public numerical contract belongs to `UnaryOp<Tanh>` and its operation
marker. Exception flags are unspecified; the omitted volatile evaluations have
no returned-value effect but allocate CUDA local memory. The helper functions
remain private to the math module and do not add a public Expm1 operation.

## Remaining software adapters

The same pinned package and revision supplies these files under
`libm/src/math/`, with the same local filenames:

| Adapter | Local files | Change |
| --- | --- | --- |
| Log1p F32 | `log1pf.rs` | Remove one discarded subnormal evaluation and its empty guard. |
| Exp2 F32 | `exp2f.rs` | Remove one discarded underflow evaluation and its empty guard; retain the table and F64 intermediates. |
| SinCos F32 | `sincosf.rs`, `k_sinf.rs`, `k_cosf.rs`, `rem_pio2f.rs`, `rem_pio2_large.rs` | Remove two discarded tiny-input evaluations; retain both polynomials and argument reduction. |
| Atan2 F64 | `atan2.rs`, `atan.rs` | Redirect the internal Atan call and remove its discarded subnormal evaluation. |
| Ilogb F64 | `ilogb.rs` | Remove two discarded invalid-flag evaluations; retain the integer results for zero and nonfinite input. |
| Gamma F32/F64 | `tgammaf.rs`, `tgamma.rs` | Redirect the internal exponential and remove one discarded negative-tail evaluation; retain the caller's positive-domain admission. |

The Exp2 and SinCos adapters supply the existing CPU/HIP software fallback
paths. CUDA's explicit approximate instructions remain selected where they were
already used. FloatExpansion's Atan2 seed and exponent extraction use the local
Atan2 and Ilogb adapters. These routes retain the donor's constants and operation
order. Constant-divisor integer expressions replace the donor's `div!` spelling
without changing arithmetic. Original donor test modules are replaced by focused
comparisons against the unchanged dependency and branch-neighbor cases.

Floating exception flags are outside the math contract. The retained x87
storage-rounding read in `rem_pio2f.rs` produces a value needed by the reducer;
it is explicitly preserved and is absent on GPU targets. Result-producing
exceptional arithmetic, including NaN/overflow expressions and Sqrt's rounding
correction in the `libm` dependency, is also preserved. There is no macro that
silently discards arbitrary evaluations.
