# Manual reference tests

The following expensive matrices are unregistered so they cannot be selected by
`--include-ignored` in a general native suite:

| Integration target | Function | Purpose |
| --- | --- | --- |
| `big_decimal_special` | `decimal512::arb_rounding` | Full arbitrary-precision rounding/reference matrix; about a minute across all CPU cores. |
| `big_decimal_prefix` | `decimal512::arb_prefixes` | Full high-precision coefficient-prefix reference matrix; about a minute across all CPU cores. |

The registration is passed by the `decimal512` invocation of each file's local
`width!` macro. Follow the shared
[manual-run procedure](../docs/src/development/testing.md#manual-only-expensive-checks),
including exact selection, nonzero test count and restoring the unregistered
state. Use the existing references and tolerances; report the actual precision,
case coverage and failures, not just successful compilation.
