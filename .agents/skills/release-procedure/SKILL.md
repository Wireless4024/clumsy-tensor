---
name: release-procedure
description: >
  Run Clumsy's pre-release checks, fix failing cases, and identify the exact
  commit ready for manual tagging. Use for release qualification, not routine
  package tests, dependency updates, or publication.
---

# Qualify a commit before manual tagging

1. Start only when the operator requests release qualification or a manual-tag
   handoff. [One request covers one suite batch](../../../AGENTS.md#candidate-review-commits-and-independent-context)
   and ends when a run exits with status 0. A normal change, commit or review uses focused Cargo checks instead.
   If qualification was deferred, wait for a release candidate to be selected.
   Qualification runs on the candidate's pinned toolchain; the
   [toolchain policy](../../../docs/src/getting-started/installation.md#rust-toolchain)
   says when the pin moves.
   In the requested implementation checkout, run `cargo xtask test --list`.
   Use the [testing guide](../../../docs/src/development/testing.md#pre-release-checks-and-manual-tagging)
   for each case's fixtures, hardware and SDK prerequisites, including how to
   use `--prefetch-vendor` when a managed SDK is not cached.
2. Run `cargo xtask test` on a runner with all prerequisites. If CUDA and HIP
   need different runners, use `cargo xtask test --case <case>` on the matching
   machines. A single case passing is not a suite pass. A device case on a
   runner without a discrete card of its backend prints
   `RELEASE_TEST_UNVERIFIED`, and the run ends with `RELEASE_SUITE_UNVERIFIED`
   instead of `RELEASE_SUITE_PASS`: run the named cases on a runner that has
   the card.
3. Fix failures before tagging. Use the failing case to verify the repair;
   a dirty worktree is fine for this step. If a required runner or SDK is
   unavailable, report the case as blocked, not passed.
4. For the final run, confirm `git status --porcelain` is empty and record
   `git rev-parse HEAD` and the checkout's `rustc --version --verbose` on each
   runner. Run every required case on that **same commit** and retain its case
   name, exit status and log with the SHA and that compiler record. If a fix
   changes the commit, qualify the new commit rather than combining results.
5. Hand the verified SHA and results to the operator for **manual tagging**.
   Stop before tagging if any required case failed, was not run, or was tested
   on another commit. Running this procedure does not create a tag, push a
   ref, or publish a package.
