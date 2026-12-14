---
name: bump-dependencies
description: >-
  Bump Clumsy workspace release versions or upgrade selected third-party Cargo
  dependencies. Use for version requirements, targeted lockfile updates, workspace
  inheritance and local patches; packaging and publication remain separate tasks.
---

# Bump dependency and workspace versions

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Creating or reviewing this workflow does not authorize a bump.
A version-update request does not authorize publishing, changing `publish`,
committing, installing tools or formatting unrelated files.

## Default path

1. Identify the requested packages and target versions. Distinguish an aligned
   Clumsy workspace release from a third-party requirement or lockfile-only
   update. Ask for a missing target; for "latest", verify the current registry
   version and upstream release notes rather than relying on memory.
2. Inspect the working diff, [root manifest](../../../Cargo.toml),
   [lockfile](../../../Cargo.lock), [toolchain](../../../rust-toolchain.toml) and
   [Cargo configuration](../../../.cargo/config.toml). Use
   `cargo metadata --locked --no-deps --format-version 1` to locate workspace
   members. Inspect their normal, build, dev and target-specific dependency tables,
   including renamed dependencies' `package` fields. Record the affected versions,
   sources, features, defaults, optionality and artifact settings before editing.
3. Change the owning declarations:
   - **Clumsy release:** update `[workspace.package].version` and the Clumsy
     requirements in `[workspace.dependencies]` to the requested release version.
     Members using `version.workspace = true` inherit the package version;
     dependency requirements do not automatically follow it. Keep ordinary
     dependencies inherited and update explicit Clumsy requirements too,
     particularly CUDA build artifacts in
     [clumsy-kernels/builtin/Cargo.toml](../../../clumsy-kernels/builtin/Cargo.toml)
     and [clumsy-misc/Cargo.toml](../../../clumsy-misc/Cargo.toml).
     Keep these artifact declarations explicit: ordinary inherited dependencies
     cannot take their member-specific `artifact` and `target` overrides.
   - **Third-party update:** inspect the requested version's API, features,
     toolchain and native-library requirements, then update the workspace
     dependency or its actual member-local owner. Preserve the existing
     exact-pin/range policy unless changing it is requested. For a lockfile-only
     update, leave compatible manifest requirements alone. Make necessary consumer
     adaptations within the approved scope; do not replace every matching version
     string across the project.
4. Preserve root `[patch.crates-io]` paths, dependency features, defaults,
   optionality, target conditions and artifact kinds unless their change is part
   of the request. For a patched third-party dependency, inspect the local fork:
   do not remove its patch or merely relabel its package version as an upgrade.
   Follow [reuse-third-party-code](../reuse-third-party-code/SKILL.md) when updating
   vendored material or notices. Check applicable version/revision-specific binary
   license supplements in [xtask/dist-licenses.json](../../../xtask/dist-licenses.json);
   verify new upstream evidence rather than carrying an old revision forward.
5. Refresh `Cargo.lock` deliberately. For an aligned workspace release, use
   `cargo update --workspace`. For a selected third-party package, use
   `cargo update PACKAGE@OLD --precise NEW`, substituting its real package name and
   versions. Do not use an unscoped update or delete/regenerate the lockfile.
   Add `--offline` when the needed inputs are cached. Inspect every changed
   package/version/source; keep necessary transitive changes and investigate
   unrelated churn before proceeding. Do not hand-edit lockfile checksums.
6. Verify the result below and report old/new versions, affected owners, necessary
   transitive changes, checks run and any unavailable evidence. Keep publication
   status separate from successful local dependency resolution.

## Verification

- Compare before/after `cargo metadata --locked --no-deps --format-version 1`
  for package versions, dependency requirements and preserved settings. Run full
  `cargo metadata --locked --format-version 1` for the affected features/target to
  check resolved versions and sources; verify patched Clumsy packages resolve
  inside the selected checkout, not silently to registry copies. For a workspace
  release, ensure inherited versions and explicit artifact requirements agree.
- When [cargo-deny](https://embarkstudios.github.io/cargo-deny/) is installed,
  run the [dependency license and source check](../../../CONTRIBUTING.md#third-party-material-and-proprietary-redistribution),
  `cargo deny --locked check licenses sources`. Report a rejection; do not edit
  [deny.toml](../../../deny.toml) to pass.
- Use [build-and-verify](../build-and-verify/SKILL.md) to select focused consumer
  checks and tests. Rebuild matching device images when the changed dependency
  affects generated kernels; a host check is not native execution evidence.
  Use `--locked` after the deliberate lockfile update and finish with
  `git diff --check`. Verify publication flags and local patch paths are unchanged.
- Run package/archive checks only when they belong to the requested scope.
  Local path-patch resolution does not prove an unpatched downstream build or
  registry availability. Report an unpublished-dependency packaging blocker;
  do not flip `publish = false`, drop lockfiles or change dependency layout to
  make it pass. A completed version bump is not a published release.

## Stop if

- The target version or permission to change a pinned source, release policy or
  toolchain is missing. Name the required decision before expanding the update.
- Resolution needs uncached inputs while network access is unavailable or
  forbidden. Report the exact missing package/version; do not repeatedly retry
  offline resolution or silently choose a different version.
- A dependency's license, fork compatibility or required native/toolchain support
  cannot be established. Keep the affected update or verification gate open
  rather than removing a patch, feature or backend to obtain a pass.
