# Manual compression qualifications

The `zstd` integration target retains two unregistered slow CPU checks:

- `frames::cpu_owner_frames_decode`: compression/streaming frame qualification.
- `frames::cpu_owner_resident_frames_match`: resident-owner frame qualification.

They cannot be selected by `--include-ignored`. Follow the shared
[manual-run procedure](../docs/src/development/testing.md#manual-only-expensive-checks),
enable only the selected registration, run it with the `zstd` feature and an
exact name, confirm a nonzero test count, then restore its unregistered state.
Retain the input sizes, backend and observed assertions with the result.

The package is outside the general workspace matrix. Its ordinary tests and
native suites still use the commands in [README.md](README.md); absence from
the matrix is not evidence that these manual checks passed.
