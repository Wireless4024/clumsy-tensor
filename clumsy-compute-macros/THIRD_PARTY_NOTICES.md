# Licensing and third-party attribution

This package contains separately licensed portions. Its source-package SPDX
expression is `(MIT OR Apache-2.0) AND 0BSD`.

Clumsy's original code is available under either [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at the recipient's option. The `OR` applies to that
code, not to the separately licensed portion below. The aggregate expression
records the included licenses; it does not relicense upstream code.

## reassoc

- **Included code:** [src/algebraic.rs](src/algebraic.rs), the function-scoped
  arithmetic expression rewriter.
- **Source:** [northbymidwest/reassoc](https://github.com/northbymidwest/reassoc),
  revision `2c0a77a002c251e1bacd0da659637545327d39fe`,
  `reassoc-macros/src/rewrite.rs`.
- **Copyright:** Copyright (C) 2026 by Michael Bryniarski.
- **License:** `0BSD`; the complete upstream notice is in
  [LICENSE-reassoc.txt](LICENSE-reassoc.txt).
- **Adaptation:** the port retains arithmetic rewriting and operand handling,
  omitting upstream scope configuration, tracing, macro-argument and method
  rewriting. The rewrite is unconditional; `clumsy-compute`'s `strict-math`
  feature keeps the dispatched arithmetic ordinary.

The notice is retained for attribution; 0BSD does not require notice retention.
The numeric dispatch port is in the separately licensed `clumsy-compute` package,
which has its own attribution document.

## Redistribution

Retain the applicable copyright, license and attribution notices when
redistributing source or binaries, as required by the license selected for
Clumsy's original code. A convenient source/binary notice bundle is this file,
`LICENSE-MIT`, `LICENSE-APACHE` and `LICENSE-reassoc.txt`; retaining the 0BSD
notice is voluntary. The license texts govern their respective portions.

The expression describes source shipped in this package, including code behind
optional features. Separately distributed dependencies have their own licenses
and notices; this is not an inventory of every dependency of a linked application.
