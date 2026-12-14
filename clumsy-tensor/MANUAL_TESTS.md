# Manual reference and timing tests

These functions are unregistered rather than ignored, keeping costly and
external-input qualifications outside broad `--include-ignored` native runs.
Follow the shared
[manual-run procedure](../docs/src/development/testing.md#manual-only-expensive-checks).
Preserve assertions/tolerances, verify that the exact test actually ran, and
restore the commented registration after qualification.

| Integration target | Function | Inputs or reason |
| --- | --- | --- |
| `big_decimal_special`, `big_decimal_prefix`, `big_decimal_prefix_backward`, `big_decimal_whole_taylor`, `big_decimal_li` | `cpu512` in each target | High-precision special functions or coefficient/Taylor references; seconds to minutes. |
| `hamiltonian` | `cpu_neural_fit_decimal512_updates` | High-precision neural fitting. |
| `big_decimal_li_native` | `cpu` | P4/P8/P20 accuracy characterization; high orders can exceed intermediate reference gates. |
| `taylor` | `measured_composed_neural_graph_against_jet_graph` | Repeated CPU timing comparison, not an ordinary correctness gate. |
| `transform_cost` | `cpu_profile` | Whole-request timing matrix with a 480-second stopping budget; `../tools/profile-transform-cost.py`. |

FP8 references are registered ignored tests, not source-edit-only manual checks.
Use the [Python setup](../docs/src/development/testing.md#generated-binary-fixtures),
then `cargo xtask fixture` once. Run `--test fp8_reference -- --ignored` with the
desired backend. The optional HF tensorwide reference uses
`python clumsy-tensor/tests/fixture.py fp8` and
`--test fp8_tensorwide_reference -- --ignored external_`. Paths are fixed and
completed fixtures are reused; tests never run Python.

Record producer/checkpoint identity, precision, backend/features, image identity
and actual results. A missing reference package or GPU is an unverified
surface, not a pass. Ordinary bounded CPU and hardware-gated correctness tests
remain registered.
