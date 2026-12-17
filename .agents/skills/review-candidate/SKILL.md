---
name: review-candidate
description: >-
  Prepare a Clumsy candidate when committed independent review is requested or
  required by repository policy, or audit a specified committed candidate.
  Review-only requests use the audit workflow and do not authorize preparation
  of a new candidate.
---

# Prepare or review a committed candidate

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Choose the requested role before starting. Use candidate
preparation only when a committed independent review is requested or required
by repository policy. A review-only request does not itself authorize preparing
a new candidate, creating a commit or dispatching another review.

For an existing candidate, go directly to the reviewer section. A general review
of uncommitted changes can inspect the requested diff without candidate
preparation. A reviewed candidate need not be a pull request. For integration
and publication, use [github-development](../github-development/SKILL.md) and
the [contribution guide](../../../CONTRIBUTING.md#opening-a-pull-request).

## Prepare one cohesive candidate

1. Finish the agreed chunk and its pre-commit checks. Check the actual diff for [symptom-only fixes](#reject-symptom-only-fixes)
   and [benchmark-only dispatch](#reject-benchmark-only-dispatch); resolve known defects before review. Use
   [build-and-verify](../build-and-verify/SKILL.md) for the relevant checks, and
   pass the [pre-commit formatting and lint gates](../../../AGENTS.md#candidate-review-commits-and-independent-context)
   before freezing the candidate.
2. Inspect `git status` and stage only task-owned deliverables. Exclude unrelated
   work and local task state under the
   [task lifecycle policy](../../../AGENTS.md#local-task-state).
3. Create one local `candidate-review:` commit for the cohesive review unit.
   Record its SHA and comparison base. Use an existing suitable committed
   candidate when one is already supplied; do not create an empty review commit.
4. Follow the checkout's [task-scoped agent rule](../../../AGENTS.md#candidate-review-commits-and-independent-context):
   start a fresh reviewer for a new task; reuse its reviewer for follow-up if available.
   Keep the review read-only and independent of the author and implementation conversation.
5. Supply the checkout, exact base and candidate SHAs, user requirements,
   applicable constraints and validation evidence. Give raw artifacts or source
   locations, not an argument for why the implementation must be correct.
   Do not preload the author's scratch notes or handover into the review.
6. Ask for concrete defects, contract risks, unsupported claims and missing
   verification, with source references. Keep findings separate from stylistic
   preferences and unavailable hardware evidence.

Delegated reviewers are source-only. They may inspect files, diffs and metadata
with read-only parsing, but must not edit, build, test, benchmark, profile or run
the application. The coordinator owns executable checks against the candidate;
the reviewer identifies missing checks without running them. The one file a
reviewer may write is its own report, at the path under `.agents/scratchpad/<slug>/`
that the coordinator names. That scratch is Git-ignored, not repository content,
and a long report then survives a truncated return.

Use neutral review instructions such as: "Review this commit against the supplied
request. Trace affected contracts and report concrete findings and validation
gaps." Do not include the expected findings or tell the reviewer which conclusion
to reach.

## Review a supplied candidate

1. Read the requested base/candidate diff and relevant source at those revisions.
   Confirm the changed paths; do not silently review unrelated working-tree
   edits. Apply the [root-cause gate](#reject-symptom-only-fixes) first. For changed
   kernel selectors, also trace helpers and lookup tables through the
   [benchmark-only dispatch gate](#reject-benchmark-only-dispatch).
2. Reconstruct the user-visible contract and likely failure paths independently.
   Inspect callers, ownership, data representation, feature gates and existing
   tests to the extent relevant to the change.
3. Check comments and docs for current semantics. Flag task/PR narration, stacked
   changelog comments and stale explanations; retain useful issue links and
   required license/provenance notices.
4. Separate compilation, native correctness and timing for each target. If an
   image builds but the card was unavailable, report **compiled; runtime untested**.
   Do not infer correctness or speed from a run on another GPU. A missing CUDA
   run is not an automatic veto on a faithful ROCm-only ATen port.
5. Keep the reviewed candidate unchanged. Follow the source-only boundary for
   delegated review; executable verification remains coordinator-owned. Label
   source evidence and supplied execution results separately.
6. Report actionable findings with the affected file, behavior, triggering
   condition and supporting source. If none are established, say so and state
   the review scope and verification limits.

### Reject symptom-only fixes

Trace the requested behavior from the changed path to the code that first
produces the wrong result or owns the missing rule. **Reject immediately** if the
candidate masks that result downstream or copies the owner's rule into a caller
instead of fixing it at the owner. Passing tests for the patched path do not
clear this finding. For example, another loader-side tensor-name table is not
a fix for missing names in a shared archive resolver.

In the blocking finding, cite the workaround and the owner, and identify what
still fails or which callers must now maintain the same rule. A small fix at
the actual owner is sufficient; a caller enforcing its own distinct contract
is not a workaround. If the evidence does not establish the cause, say what
is missing rather than demanding a redesign. If the owner fix exceeds
the authorized scope, stop and ask; do not accept the workaround as the fix.

### Reject benchmark-only dispatch

Reject the candidate immediately if production code selects an optimization by a
hardcoded SM number, GPU model, or exact workload shape. Report the selector and
its source location as a blocking finding. A speedup does not excuse it. Treat a
lookup table or a narrow range that merely identifies a benchmark case the same way.

Judge the predicate by what it represents. Shape ranges based on available parallelism
are valid; test and benchmark fixtures can name exact shapes. A device-side condition
such as `valid_rows == TILE_ROWS` can select a full-tile load because no tail masking
is needed. Trace the rationale to the kernel: if the only reason for the condition
is that this benchmark gets faster, do not accept it.

Apply the [instruction-capability rule](../../../docs/src/kernels/architecture.md#select-kernels-by-instruction-capability)
to untested cards. Reject a tested-card allowlist or an architecture minimum raised
only to match the test GPU. A compatible target stays eligible; use the fallback
when a required instruction, wave size or operand layout is missing, not when
hardware was unavailable for testing.

## Author follow-up

Reviewer-only work ends after reporting findings. For author follow-up, address
related findings together, re-run checks affected by the fixes, then create one
cohesive follow-up candidate only if the reviewed code or docs changed.
Give the returning reviewer the updated SHA and the findings to recheck. Do not
request another review of an unchanged candidate whose findings are resolved.

Do not create commits for reading files, running checks, editing task notes or
rewording intermediate plans. Do not maintain a duplicate patch solely for review.
If review cannot be obtained, report that limitation without calling self-review
independent.

Record candidate IDs, findings, actual check results and remaining verification
gaps under the [task lifecycle policy](../../../AGENTS.md#local-task-state).
Finish with what changed, why, the reviewed commit, validation evidence and
remaining limits.
