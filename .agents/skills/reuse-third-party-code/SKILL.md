---
name: reuse-third-party-code
description: >-
  Establish provenance and preserve applicable licensing when integrating
  third-party material into Clumsy. Use before copying, translating, vendoring
  or materially adapting implementations, tables, generated inputs or test
  vectors, and when reviewing attribution for an imported algorithm.
---

# Reuse source with traceable provenance

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Follow the
[contribution licensing policy](../../../CONTRIBUTING.md#contribution-licensing).
Inspect the affected package's existing attribution inventory and license files
before introducing a new convention.

## Identify what is being reused

1. Locate the actual donor source and revision/version, including nested licenses
   and file-level notices. Read primary source material rather than relying on a
   repository's headline license or a third-party description.
2. Distinguish adapted source from an independent implementation of a published
   method, API/design inspiration, and a reference-only test. Translating the
   language or changing the structure does not erase source provenance.
3. Record donor URLs, revision/version, donor files, local destinations and the
   nature of modifications in the affected package's inventory. Do not invent an
   exact historical revision when it is unknown.
4. Check compatibility with the project's existing licensing and
   permissive/proprietary-redistribution goals. If origin or permission cannot be
   established, stop that import and identify the missing evidence or an
   independently implementable alternative within the requested scope.

## Integrate the notices with the code

- Preserve required copyright, permission, redistribution, disclaimer and
  modification notices, with complete applicable license texts where required.
- Keep attribution self-contained in each affected standalone package. Use
  shipped files or durable public sources; do not depend on private paths,
  missing historical files or disposable build outputs.
- Keep the existing license choice for original code. Describe included portions
  accurately in SPDX metadata: `AND` for separately licensed portions, `OR` for
  genuine alternatives and `WITH` for an applicable exception.
- Credit independently implemented paper methods without describing them as
  copied code or claiming the underlying algorithm is original. Inspect the
  license separately if taking an implementation from the paper's repository.
- Account separately for linked libraries, embedded device images and SDK
  resources. A source-package license expression does not license every binary
  dependency of an application.
- Preserve legal/provenance comments when applying the durable-comment policy.
  Keep implementation comments about current behavior; put necessary provenance
  detail in the established notices or inventory.

## Verify the affected distribution scope

Inspect changed manifest metadata and the affected package's file list using
`cargo metadata` and `cargo package --list` as appropriate. Confirm that required
notices, license texts and local references are present in each standalone package.
Check an actual archive when packaging is part of the requested task and succeeds.
A changed manifest `license` also goes through the
[dependency license and source check](../../../CONTRIBUTING.md#third-party-material-and-proprietary-redistribution).

Distinguish generated output paths from durable provenance. Report packaging
blockers without silently changing dependency versions or release settings.
Do not initiate a release merely to validate an import.

Finish with the source provenance, local destinations, required retained notices,
checks performed and any unresolved permission or packaging issue.
