---
name: release-procedure
description: >
  Run Clumsy's pre-release checks, fix failing cases, and identify the exact
  commit ready for manual tagging. Also says where release assets come from.
  Use for release qualification and release assets, not routine package tests,
  dependency updates, or publication.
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
2. Run `cargo xtask test` on a runner with all prerequisites. Its first case is the
   [Clippy matrix](../../../docs/src/development/testing.md#cross-architecture-clippy).
   Reproduce a lint finding with `cargo xtask clippy --case <name>`; a focused
   lint rerun does not qualify the matrix. If the backends
   need different runners, use `cargo xtask test --case <case>` on the matching
   machines. A single case passing is not a suite pass. `wasm32-book` builds
   the book's libraries with `rust-src`; it does not run browser examples.
   `spirv-artifacts` needs the shader toolchain but no GPU. `wgpu-pipelines`
   needs that toolchain and a hardware Vulkan adapter with SPIR-V passthrough.
   CUDA and HIP device cases need discrete cards. Missing hardware gives
   `RELEASE_TEST_UNVERIFIED` and `RELEASE_SUITE_UNVERIFIED`, not a pass. Run
   those cases on a suitable runner.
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

## Release assets

The files attached to a release are the `release-files` export of the inference
Dockerfile at the released commit. Read
[release assets come from the Dockerfile](../../../docs/src/development/distribution.md#release-assets-come-from-the-dockerfile)
before building, testing or describing them.

- Run `python3 deploy/inference/release.py` without target overrides. Attach the
  four downloads it packs from that export: `clumsy-inference.zst`, `cuda.tar`,
  `hip.tar` and `notice.zip`. Reduced target sets are for local checks. Record
  the reported `zstd` version in the release notes so others can reproduce the
  compressed bytes. Never attach, or propose attaching, an archive or executable
  built another way, including one built in a development container.
- Retain that exact output directory for [crate publication](../../../docs/src/development/distribution.md#publishing-the-crates):
  `tools/prepare-publication.py --kernel-assets` pins both tar hashes in `clumsy-kernels`.
- The recipe is the provenance. Do not audit an asset by listing SDK inputs
  that might have leaked into it; rebuild it and compare hashes.
- The Fast numerical policy and PTX-only CUDA archives are the distribution's
  design. Do not report them as defects or risks.
