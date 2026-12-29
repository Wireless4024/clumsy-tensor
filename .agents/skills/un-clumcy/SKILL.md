---
name: un-clumcy
description: >
  Review code for wasted work, needless complexity, shortcuts, patch accretion
  or repeated operations worth sharing. Path mode reviews one bounded
  production path by reading only; inventory mode maps one crate or kernel
  family into rows the operator selects from, using baseline checks, scratch
  probes, read-only reviewers and a task note. For a broad request, settle the
  mode before reading implementations.
manual-only: true
disable-model-invocation: true
---

# Un-clumcy

Be picky about costs, not taste. Prefer the simplest design that serves the
stated use case and preserves required behavior, not necessarily the shortest
diff. This is a review: do not edit tracked files, benchmark, or start fixes.
Path mode only reads. Inventory mode also keeps a task note and scratch files,
runs baseline checks and scratch probes, and briefs read-only reviewers.

## Choose the mode

| Request | Mode |
| --- | --- |
| One question about one production path | [Path](#path-mode-review-one-bounded-path), without another approval |
| One crate or kernel family, and the operator asked for an inventory, a sweep or a crate-by-crate review | [Inventory](#inventory-mode-map-an-area-into-selectable-rows); state the parts you chose |
| The same request over several crates | Propose the order and the reviewer count, then **ask** before the first inventory |
| Broad, and the operator did not say which | Use only a shallow directory listing, module declarations or diff stats to offer 2–4 path questions and inventory mode. Recommend one and **ask. End the turn there.** |

Until the mode is settled, do not sample implementations, fan out to agents, or
assume the recommendation was selected.

## Trace a suspected cost in either mode

Apply the [working rules](../../../AGENTS.md#working-rules) within the selected
scope. Test the reason for the work before suggesting its removal.

- **Ownership:** Follow the value through its consumers. A `Vec` drained by
  `swap_remove` needs a changing length even if nobody calls `push`. A `Tensor`
  clone shares storage, but can keep a large allocation alive. Check the last
  use of each owner before recommending a borrow, move or copy.
- **Scale:** Count expensive evaluations separately from the operations that
  consume their results. If `M` rows share `N` expensive weights, storing one
  row can cut weight evaluations from `M × N` to `N` without storing a full
  matrix. The weighted sums still use `M × N` terms.
- **Tradeoff:** Compare recomputing with storing and reusing the result at a
  representative shape. Weigh reuse count against setup, reads, writes,
  synchronization and peak live memory. More memory is not a finding by itself.
  If the choice is unclear, name the workload and measurement that would
  settle it. A byte count alone is not a timing result.

## Path mode: review one bounded path

A chunk is one question about one production path: for example, “How does a
saved GGML recipe become a launch?”

Read excerpts from at most five files and about 600 relevant lines in total,
including nearby code, callers and tests. Split a large file by behavior, not
by line number. If another read would exceed the budget, give the conclusion
supported so far and name the missing evidence. Do not expand the scope or wait
for context compaction to produce a verdict.

### Review the selected path

1. State the use case. Follow one real caller to the code responsible for the
   result. Read the nearest contract or test if it could explain a suspicious
   choice.
   Include nearby improvements you notice on that walk, even if they are not
   the original concern. Follow a concrete clue one hop (a directly used helper
   or a neighboring caller of the same operation); don't inventory neighbors.
   If the clue needs a separate path or would crowd out the primary verdict,
   name it in the handoff instead.
2. [Trace suspected costs](#trace-a-suspected-cost-in-either-mode) such as
   allocations or lookups inside a loop. Look for layers that only forward
   arguments or two owners enforcing the same rule. Check for a swallowed error,
   a fixture-shaped branch, or a fallback that bypasses the normal contract.
   In a hot loop, ask what changes per iteration. Flag a repeated load,
   conversion or address calculation only if its inputs stay fixed and moving
   it preserves the guard that makes it valid (including zero iterations).
   Check for writes through aliases. Suggest accumulating locally and storing
   once only for an exclusively owned result with unchanged precision and order.
   For GPU findings, name the generated-code or timing check that would show
   reuse rather than spills; leave execution to [optimize-kernel](../optimize-kernel/SKILL.md).
3. Look for callers that repeat an ordered sequence to express one operation
   (e.g. fold lane-local values, then combine the partials across a row).
   Compare the call sites with the owner's existing helpers. Reuse one if its
   contract fits; otherwise recommend a small shared operation only if you can
   name what it owns and what stays caller-specific. Similar syntax alone
   isn't enough: a map-then-sum is not equivalent to a fused multiply-add fold.
   In Rust, if two callers repeat the same algorithm but vary a type-specific
   operation, name the shared loop and the operation that varies. Check whether
   an existing trait fits. Prefer a plain helper or generic closure for one
   callback; suggest a trait-bound generic when the implementations share a
   meaningful contract and concrete types are known at the call boundary.
   Distinguish static dispatch from a speedup: monomorphization can expose
   inlining but can also duplicate machine code. If a choice is runtime-only,
   keep it there unless selecting a typed path once would remove repeated work.
   For a performance claim, name the branch or indirect call that optimized
   code should no longer contain and the workload that would test the gain.
4. For each candidate, ask why the existing code might be right. Check the
   strongest reason: ownership, lifetime, numerical behavior, supported input,
   or measured workload. If removing a layer just spreads its work across
   callers, its existence is not a finding.
5. Name a concrete alternative and its tradeoff. Separate a visible extra
   operation from a claim that it makes the workload slower. If the judgment
   depends on a measurement or another caller, say what would decide it; don't
   present a hunch as a defect.

### Conclude before moving on

- **Scope and verdict:** name the path and say *change*, *keep*, or
  *insufficient evidence*. “No worthwhile change” is a useful result.
- **Findings, strongest first:** `path:line` — triggering case → concrete cost
  or wrong behavior → better alternative and what it preserves. Distinguish a
  defect from a simplification or a minor nit; do not fill a quota.
- **Handoff:** if more review is useful, name the next unanswered question
  and wait for the user to select it. A new chunk gets a new turn.

## Inventory mode: map an area into selectable rows

Use this when the operator wants a crate or kernel family mapped before choosing
what to change. The product is an ordered list of rows in the task note.
Nothing is fixed here. A row's evidence is a snapshot: re-read its cited lines
when the row is taken up.

1. **Track it.** Open a task note and scratch directory under the
   [task lifecycle policy](../../../AGENTS.md#local-task-state). Record the
   operator's goal, the ranking lens it implies and what is not authorized yet.
2. **Take a baseline.** Run the area's cheapest lint and documentation checks
   once (see [build-and-verify](../build-and-verify/SKILL.md)) and count the
   spellings that repeat: target predicates, local macros, lint allowances.
   A clean baseline means the rows describe structure, not noise.
3. **Split by owner.** Cut the area into parts of roughly 5–10k source lines
   along module ownership. Read the cross-cutting core yourself; give each
   other part to a fresh read-only reviewer. Tests are contract evidence, not
   review targets.
4. **Brief each reviewer like a peer.** Name its files. Ask reviewers to
   [trace suspected costs](#trace-a-suspected-cost-in-either-mode) and look for concrete
   defects and for design items alike: patch accretion, a missing abstraction,
   a private name where PyTorch, CUDA or HIP already has a word. List the
   repository conventions that become findings when violated
   ([working rules](../../../AGENTS.md#working-rules),
   [durable comments](../../../AGENTS.md#durable-comments-and-documentation)).
   Pass earlier findings as hypotheses to count or contradict, never as
   conclusions to confirm. State the
   [source-only boundary](../review-candidate/SKILL.md#prepare-one-cohesive-candidate):
   the reviewer reads inside the checkout and does not edit, build or run.
   Require a confidence mark on every finding, a list of what is well factored
   and should be left alone, and a final report with the findings first. Name
   each reviewer a report path in the task scratch directory, the one file it
   [may write](../review-candidate/SKILL.md#prepare-one-cohesive-candidate), so a
   return that arrives cut short is still complete on disk.
5. **Treat every report as a lead.** Re-read the cited lines and re-count the
   cited numbers before a row enters the note; some counts will be wrong.
   Four claims need more than a re-read. "Nobody calls this" needs a count
   across the whole workspace, the owning crate included. A threshold needs
   its boundary derived from the code, not from two sample points. "No
   reader is affected" needs the reader opened. "Undocumented" needs the doc
   comment above the item checked first.
   Confirm on CPU whatever a CPU can show with a [scratch probe](#scratch-probe).
   Mark each row *executed*, *verified by source*, *plausible* or *question*,
   and say what would settle the last two.
6. **Write rows, then mechanisms.** A row carries evidence with `path:line`,
   the current state, a proposed shape, risk with its verification, and effort.
   Group rows into mechanisms: one concept that makes a class of patches
   unnecessary. Order them as standalone fixes, then mechanisms by dependency,
   then mechanical sweeps (names, dead surface, documentation) so those run
   once over the final shapes. Within a group, the operator's lens decides
   what comes first. A row is a standalone fix only if repairing it
   needs no numerical or contract decision; list the others as decisions,
   each with a recommendation. Give every mechanism a first pilot and the
   existing contracts that pilot must keep. List separately what only
   hardware or a reference run can decide.
7. **Hand off.** The operator selects rows and agrees how they group into
   [commit and review units](../../../AGENTS.md#candidate-review-commits-and-independent-context).
   An [approved numerical contract](../../../AGENTS.md#working-rules) changes
   only with the operator's sign-off, even when the review executed the
   mismatch. If the operator has the list
   reviewed independently, that review is one more report: re-check it,
   correct the rows in place and keep one table of what moved.

### Scratch probe

To run a suspected defect without touching the tree, create a throwaway crate
in the task scratch directory with an empty `[workspace]` table, an absolute
`path` dependency on the crate under review, the root manifest's
`[patch.crates-io]` entries rewritten to absolute paths, and a copy of the root
`Cargo.lock`. Run it from the checkout root so the pinned toolchain and Cargo
configuration apply:

```sh
CARGO_TARGET_DIR="$PWD/target/<slug>-probe" cargo run --offline \
  --manifest-path .agents/scratchpad/<slug>/probe/Cargo.toml
```

The command omits `--locked` on purpose: Cargo prunes the copied lockfile to
the probe's dependencies and refuses to under `--locked`. The copy still pins
every version the probe resolves.

A kernel family crate is also a `cdylib`: enable its `std` feature in the
probe's dependency, or the host build stops for want of a panic handler.

The probe is its own workspace, so the root manifest's `[profile.*]` tables
and the features a production consumer enables do not reach it. Repeat the
ones the result could depend on in the probe's manifest, and record the
profile and features beside the output.

Print observed beside expected values and include a control that should pass.
Save the output with the reports. When the inventory is delivered, remove the
probe's target directory and keep its sources beside the reports until the
rows they prove are closed: each is a regression test in waiting.
