# Contributing

Our [Code of Conduct](CODE_OF_CONDUCT.md) covers how we treat each other and how
to raise a concern.

## Current status

**Anyone may contribute** code, documentation and examples. No invitation is
needed. [Coordinate on an issue](#tracking-a-task) before starting a contribution.
Focused kernel optimizations are especially welcome. The owner decides review
priority, design direction and acceptance case by case; opening a pull request
does not guarantee a review timeline or merge.

The project has not launched a formal contribution program. The owner is still
reviewing the architecture, API design and overall feel of the project. A formal
program will be announced after this design/taste review passes, likely a few
releases from now, with no promised release number or date. Early pull requests
and issues are welcome during this period.

The existing open-source licenses continue to govern use, modification and
redistribution. You can clone the repository, experiment and maintain your own
fork regardless of whether a contribution is selected for review.

## Pull requests and issues

Not sure if it's a bug? That's okay. Tell us what you tried and what happened,
and we'll figure it out together.

Open an [issue](https://github.com/Wireless4024/clumsy-tensor/issues/new/choose)
for a question, an idea, a surprising result, or work you cannot finish or validate
yet. Incomplete ideas and experiments that didn't work out are welcome. You don't
need a finished design or a confirmed bug to start a conversation.

The [issue forms](.github/ISSUE_TEMPLATE/) offer optional prompts, and you can
also open a blank issue. Share whatever helps explain your goal: what happened,
what you expected, what you tried, or where you're stuck. A small example, command,
error message, version, or device can help when you have it. For performance ideas,
share the workload and any measurements you have, and say what is still a guess.

Review depends on available time. The owner or another contributor may choose to
investigate or implement an idea; opening an issue doesn't promise a fix or a
timeline. The owner may close an issue when there isn't capacity to investigate
or take it further.

### Tracking a task

Every independent development task needs a GitHub issue **before implementation**,
even a small fix. For a typo, one sentence naming the page and correction is enough.
Questions, exploratory discussions and private experiments don't require a task.
Use the GitHub website or any tools you prefer.

1. [Search existing issues](https://github.com/Wireless4024/clumsy-tensor/issues)
   and related pull requests. Reuse a matching issue, including a bug report or
   idea. If none fits, [open one](https://github.com/Wireless4024/clumsy-tensor/issues/new/choose)
   describing the goal and how we'll know it's done.
2. Check assignees, status and recent discussion. **Don't take over assigned work**
   or work marked **In progress** or **In review**, even if no assignee is shown.
   Ask the owner (or a maintainer if unclear) for a separate sub-issue, agreed
   co-ownership or a handoff. Wait for agreement before starting overlapping work.
3. For available work, get the assignment recorded on the issue. Assign yourself
   if permitted, otherwise ask a maintainer. Opening an issue or volunteering
   in a comment doesn't reserve it. For shared work, agree who handles which part.

GitHub issues are the source of truth for scope, ownership, status, priority and
dependencies. For larger tasks, keep a short checklist of outcomes, open
questions and links to related work there. Keep implementation steps together
unless they need independent coordination. For example, someone working on
runtime topology could split off CPU discovery for another contributor without
giving up the whole task.

#### Blockers

When a required step stalls, add or update **Blockers** in the issue body.
Use one bullet per blocked step: say what cannot proceed, what's missing and
what would let work resume. Leave out limitations that don't prevent the work.

If another issue must be resolved first, link it and mark the waiting issue
**Blocked by** that issue on GitHub. A missing device, permission or decision
can be a blocker without a separate issue. Remove each bullet when its step
can resume. Leave the section blank or omit it when nothing is blocked.

### Opening a pull request

Reference each tracking issue in the [pull request](https://github.com/Wireless4024/clumsy-tensor/pulls)
description. Use `Refs #123` for partial work and parent issues, not a closing
link. Use `Closes #123` only when merging into the default branch completes that
issue. Say what remains.

Prefer the smallest change that can be reviewed and merged on its own, especially
when coordinating fixes or keeping up with an internal refactor would be slow.
Larger cohesive changes are welcome when splitting would make review harder
(for example, a new backend) or the people responsible can quickly fix and
resync the whole change. Explain how to review a large change. Keep unrelated
work separate regardless of who submits it.

## Preparing a contribution

Start with a small example and the layer that owns the behavior you want to
change. Keep the numerical and ownership checks for that behavior, and record
the device, dtype and build features needed to reproduce the result.

The [project skills](docs/src/development/ai-skills.md) provide short component
briefs and task workflows for AI-assisted exploration and implementation.

Use the [focused testing guide](docs/src/development/testing.md), its
[pre-commit hook](docs/src/development/testing.md#pre-commit-hook),
and the [documentation checks](docs/src/development/documentation.md). These guides are
available for local experimentation, selected early work and later contributions.
Keep the reason for a change, its resulting behavior and its validation together.

Most kernel optimization targets CUDA. HIP should remain functional for supported
operations, although it receives less performance tuning. CPU is an unoptimized
correctness oracle. Preserve the shared CPU/CUDA/HIP algorithms and correctness;
state the backends checked and any that remain unverified.

## Quality and review capacity

Review resources are limited. For pull requests, submit work you have reviewed,
understand and can explain.

AI-assisted contributions are welcome; disclosure is optional. See the
[AI policy](AI_POLICY.md) for review responsibilities, evidence and discussion
expectations. Be ready to explain your reasoning and evidence, including
uncertainties and validation limits.

A pull request ready for implementation review should:

- Explain the concrete problem, scope, resulting behavior and tradeoffs.
- Include reproducible commands and the relevant correctness checks. Identify
  devices, dtypes, shapes and build features, and state what was not tested.
- For an optimization, provide before/after measurements on comparable work and
  the evidence supporting the speedup. Report regressions and negative results
  accurately; a claimed improvement does not replace correctness checks.
- Keep unrelated rewrites, formatting churn and speculative changes out of the
  submission. Address review feedback and preserve required attribution.

Useful contributions of any size are welcome. Questions, good-faith mistakes and
honestly reported failed experiments are part of learning. When time allows, the
owner is happy to explain the code or help you improve a contribution. If you need
help assessing a change, an issue describing the problem, your current
understanding and what remains uncertain is a useful starting point.

Review and mentoring depend on available time. Pull requests that are not ready
for implementation review may be closed without a detailed review. Please address
feedback before resubmitting.

Presenting generated changes you have not reviewed or do not understand as ready
for review leaves your own work to maintainers. Deliberately doing this, or
continuing after feedback, is an abuse of review capacity. Such conduct, spam
aimed at collecting contributor credit, fabricated validation or harassment may
result in a **permanent ban from project participation**, at the owner's
discretion. Clear bad faith or serious abuse may lead to an immediate ban.
An honest mistake, a small useful fix or limited experience is not, by itself,
grounds for a ban.

Participation restrictions govern project-controlled review and discussion
channels. They do not revoke permissions already granted by the published
open-source licenses.

## Tensor API ownership

`Tensor` owns the handle and exposes common, complete operations. It is not
the default home for code that takes a tensor. Fix a problem where the
behavior is defined. For each new method or associated function, explain
which handle invariant or recurring mathematical need justifies it. Getting
one caller working is not a justification.

- **Prefer the ordinary operation.** Generalize it when callers repeatedly
  need the same computation. A thin forward may validate inputs, as
  `add_same_shape` does. `affine` is one multiply-add operation. Use the
  dimension argument (`-1` for the last axis), not new `*_last_dim` aliases.
- **Promise a result, not an optimization attempt.** The operation must work
  throughout its documented domain. Its implementation selects a fused,
  packed or other specialized path when eligible and supplies an equivalent
  fallback otherwise. Preserve rounding and gradient contracts. Propagate
  invalid inputs and execution failures; do not treat them as missed
  optimizations. Never expose kernel probes as `Tensor::try_*` or make
  callers choose a second API or implement fallback.
- **Keep chains and caller policy off `Tensor`.** Put reusable compositions
  such as cross-entropy in the standalone operation catalogue. Let a layer
  own its semantics: `Linear::with_activation` requests activation after
  bias and any adapter update. A dedicated matrix operation handles fusion;
  neither a new `Tensor` method nor a `Sequential` rewrite is needed.

**If review finds an unjustified `Tensor` shortcut, we reject the entire PR
and require a full reimplementation of the PR before resubmission.** Renaming
the method, moving the `impl` to another file or hiding the shortcut behind a
macro or extension trait does not fix the ownership problem.

## API stability

**All APIs are subject to change before 1.0.0.** During the 0.x releases, APIs may
be redesigned or removed, and breaking changes may happen without a formal
deprecation cycle. This applies across the workspace, including library APIs,
the inference HTTP API and command-line interfaces.

Starting with **1.0.0**, public APIs will follow a formal deprecation policy:
deprecations will be documented with migration guidance before removal, and
breaking public API changes will require a major release. The detailed notice
period and process will be published with the 1.0.0 policy; this document does
not set a fixed number of releases or months in advance.

This follows the distinction in [Semantic Versioning](https://semver.org/)
between initial 0.x development and the public API established at 1.0.0.

## Contribution licensing

These terms apply to intentional submissions made under this policy, including
selected early contributions. Contributors retain any copyright they own.

By intentionally submitting original material for inclusion in this project, you
agree to make that contribution available under both the [MIT](LICENSE-MIT) and
[Apache-2.0](LICENSE-APACHE) licenses, with recipients free to choose either
(`MIT OR Apache-2.0`). This applies **whether or not the submission is accepted
or merged**. You confirm that you have authority to grant those permissions,
including any necessary permission for employer-owned work.

This grants permission to use the contribution; it does not transfer copyright
to the project or claim ownership of unrelated work. Imported material retains
its actual upstream terms and must satisfy the third-party policy below.
Existing material remains under its applicable licenses; this policy does not
retroactively relicense earlier submissions or third-party code.

No separate CLA signature or DCO sign-off is required at this stage. A CLA can
record additional permissions without transferring ownership, while a
[Developer Certificate of Origin](https://developercertificate.org/) records the
contributor's attestation about origin and submission authority. A DCO does not
replace the contribution license terms or third-party license review. See the
[Apache contributor agreements](https://www.apache.org/licenses/contributor-agreements.html)
and [GitHub's repository-license terms](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license)
for the distinction between licensing a contribution and owning it.

## Third-party material and proprietary redistribution

**Private forks and proprietary redistribution are intended uses of Clumsy.**
Contributions must preserve original Clumsy code's `MIT OR Apache-2.0` licensing
and the ability to distribute or sell binaries without publishing Clumsy
modifications or the surrounding application's source. License and notice
requirements still apply.

Code incorporated into the repository must permit this distribution model,
including modifications to that code. Use compatible permissive terms or
documented alternative permission that satisfies this requirement. This covers
kernels, vendored code, tests, examples and documentation code, including material
copied, adapted, translated or generated from third-party source. Changing
languages or adding an MIT/Apache header does not remove upstream obligations.

GPL/AGPL source imports ordinarily conflict with this distribution goal. LGPL/MPL
can allow a proprietary application while still requiring source for the covered
component and its modifications; that does not satisfy the source import rule
above. See the [GNU license FAQ](https://www.gnu.org/licenses/gpl-faq.html) and
[MPL FAQ](https://www.mozilla.org/en-US/MPL/2.0/FAQ/). A genuine permissive licensing
alternative or applicable exception may be used only after verifying that it
covers the actual imported material and intended distribution, and recording it.

Verify the licenses of the actual incorporated files, including nested notices,
and record their source, revision, local destinations and required notices in the
affected package's attribution inventory. Preserve upstream license and copyright
notices; the project's license does not replace them. Do not assume a repository's
headline license covers every file. Generated output also needs review when it
incorporates third-party implementation material. See [NOTICE.md](NOTICE.md).

Identify new or changed runtime, build and test dependencies and their licensing
implications, including bundled native code and embedded device images. Downloading
a component instead of vendoring it does not remove redistribution obligations.
Assess the actual integration and distribution against the same goal,
distinguishing source imports from external tools and platform prerequisites.
Any component-specific source, modification or relinking obligations must be
documented; accepting a dependency does not grant permission to withhold that
component's source when its license requires it.
This is not a claim that the complete dependency graph, external tools, SDKs or
platform libraries have been audited for every distribution. See
[build tools and system libraries](tools/vendor-dependencies.md#build-tools-and-system-libraries).

[deny.toml](deny.toml) checks what Cargo metadata shows of the root workspace:
the license identifiers that its crates and their dependencies declare, test
dependencies included, and the registries and Git sources they come from. After
changing a dependency or a manifest's `license` field, run
`cargo deny --locked check licenses sources` with
[cargo-deny](https://embarkstudios.github.io/cargo-deny/). A rejection is a
licensing decision to settle before the list changes. The check reads declared
package metadata, not bundled native code, nested notices or vendor payloads.
It does not reach the repository's other Cargo workspaces: the standalone
examples under `tools/`, `vendor/llvm-bitcode-linker`, and `vendor/hf-hub`'s own
lock file and test dependencies.
