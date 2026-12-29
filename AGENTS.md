# Repository Agent Instructions

Work only in the checkout and on the branch assigned by the user. Confirm the root with
`git rev-parse --show-toplevel` and the branch and working tree with `git status -sb`.
Keep inspections, edits, Git operations, builds, tests, cleanup and delegated reviews inside
that checkout. If work requires another checkout or branch, ask before accessing it unless
the user has explicitly authorized that operation.

**Pause on concurrent work.** If another person, agent or job is working in the same checkout,
or if files, the index or HEAD change unexpectedly, stop. Leave the work intact, report what
you observed and wait for the user to confirm who should proceed. Do not switch to a sibling
checkout, merge changes or clean up to work around the overlap.

Read implementation facts and repo instructions from the assigned checkout.
Resolve shared skill links from `<checkout>/.agents/skills/<name>/SKILL.md`, not the symlink target.

## Use focused skills

Load the [skills](docs/src/development/ai-skills.md) that fit the task.

| Task | Skill |
| --- | --- |
| Find a component or first example | [learn-clumsy](.agents/skills/learn-clumsy/SKILL.md) |
| Choose checks, rebuild images or clean caches | [build-and-verify](.agents/skills/build-and-verify/SKILL.md) |
| Explicit “unclumsy” request to review a path or inventory an area for waste | [un-clumcy](.agents/skills/un-clumcy/SKILL.md) |
| Port or optimize a kernel; investigate parity | [optimize-kernel](.agents/skills/optimize-kernel/SKILL.md) |
| Reuse third-party material | [reuse-third-party-code](.agents/skills/reuse-third-party-code/SKILL.md) |
| Open or classify an issue; select, claim or coordinate a task; integrate work for a PR | [github-development](.agents/skills/github-development/SKILL.md) |
| Prepare or audit a committed candidate | [review-candidate](.agents/skills/review-candidate/SKILL.md) |

Use the [design chapters](docs/src/design/index.md) for rationale and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution and licensing rules.

## Working rules

- **Minimize total wall-clock time to the agreed deliverable.** Follow [focused verification](#focused-verification) for development and [give a reason for every explicit release command](#explicit-release-commands) before running it.
- **Implement the agreed scope.** Follow the operator’s request, the approved plan and documented commitments. Existing code, tests and review findings are evidence, not authority to add requirements.
  Fix concrete correctness or safety defects in scope. Don’t redesign for a hypothetical caller or turn a reviewer’s proposed stronger guarantee into an acceptance gate.
  Keep approved numerical contracts. Fix stale assertions and docs when intended behavior changes.
- **No backward compatibility before 1.0.** When replacing an API, update its in-tree callers and remove the old API in the same change. Do not retain aliases, deprecated wrappers or fallback paths to keep the old API working.
- **Ask what the work buys.** When designing or reviewing a path, follow a real input to its last use. Separate setup from work repeated per call, token, launch or element. Check allocations, bytes copied or kept alive, device transfers and synchronization.
  Prefer a view or compact representation when it avoids work. Spend memory on a reusable result when the computation saved justifies the extra memory traffic and peak footprint. Reuse it only while inputs, guards and ordering permit.
  Compare the whole path, not just allocation counts. Don’t shift the same work to the caller or add a cache or fast path for a speculative gain.
- **Match owned storage to its lifetime.** Borrow for inspection (`&str`, `&[T]`), move on last use, and check what a clone copies and why both owners must stay live.
  Store uniquely owned strings and sequences whose length is fixed at runtime as `Box<str>` and `Box<[T]>`. Keep `String` or `Vec<T>` while the length changes, including removals. When multiple owners retain the same local string, carry one `Rc<str>` downstream and clone the handle, not the text.
- **Keep async code simple.** Cloning a `Tensor` is cheap: it shares the header without allocating or copying tensor data. Borrow for inspection, move when possible, and clone when sharing ownership simplifies lifetimes across awaits.
  Avoid unnecessary async wrappers. Return the inner future directly when doing so preserves behavior and lifetimes. Keep hot paths concrete; prefer `.boxed_local()` when boxing is necessary.
- **Flatten wrappers before boxing a future.** rustc stops at about 129 nested layout queries (`queries overflow the depth limit`). Each `async fn` between a model's entry and a kernel launch adds three or four, and seven or eight under `#[fastrace::trace]`. First remove the layers that only pass a future through: return the inner future from a plain `fn`, and give a scope an enter and finish pair instead of an `async` closure wrapped by a second `async fn`. That costs nothing at run time.
  Box only what remains, at a boundary that runs a whole unit: a model layer, a placement group, a decode step, a checkpoint region, model construction or a provider launch. Box the unit's whole future at the owner its callers share and return `LocalBoxFuture`. The boxed pointer is itself about 11 levels deep, so a box pays only where it hides far more than that: at the end of a chain it buys a few levels for the same allocation, or makes the chain deeper. Do not add a boxed future to a typed module's forward or to a single operation on a native backend; where a function has a fast path, box only its cold arm. Raising `recursion_limit` is the fallback, not the fix: it applies per crate and leaves the overflow to every caller.
- **Share CPU/CUDA/HIP algorithms.** Put backend differences behind memory and execution adapters.
  Exercise the shared path on CPU. Verify the loaded artifact contains the change. Report failures and untested native paths; compilation is not execution.
- **Batch kernel families within one CPU budget.** Do not invoke the builder once per family in sequence when it can build the requested families together. Pass the family set in one call per compatible backend and target configuration.
  Count concurrent targets, Cargo jobs per target, and nested workers against the CPUs available to the build (or a lower user limit). Queue excess work. Run backends or wave sizes in separate stages when they would compete for the same budget. Never launch every command just to make it concurrent, or drop requested images to fit.
- **Inherit Cargo dependencies.** Set versions and sources in the root `Cargo.toml` under `[workspace.dependencies]`.
  Require the lowest acceptable release: the oldest known to work, or the first with a needed fix. Pin with `=` only where another release would be wrong, and give the reason beside it.
  Members use `workspace = true`, including for build, dev and target-specific dependencies. Set consumer features and optionality locally.
  Inherit a separate workspace alias with the full spec for each distinct artifact/target configuration. Keep host-library dependencies separate.
- **Bound searches.** Use `rg` in the checkout or a known dependency path. Do not recursively scan system, home or mount roots.
- **Release assets come from the Dockerfile.** The files attached to a release are the [`release-files` export](docs/src/development/distribution.md#release-assets-come-from-the-dockerfile) of the inference Dockerfile at the released commit. That recipe is their provenance: its builder holds no NVIDIA SDK, and a rebuild is meant to reproduce the same hashes.
  Never attach, or propose attaching, anything built another way. Do not audit an asset by listing SDK inputs that might have leaked in, and do not report the distribution's Fast numerical policy or PTX-only CUDA archives as defects: both are its design.

### Tensor API ownership

**Fix the problem at its owner, not with a `Tensor::*` shortcut.** Keep handle contracts and checked forwards to common, complete operations.
Use the [operation guide](.agents/skills/add-new-op/SKILL.md) to place chains and caller policy outside `impl Tensor`. The operation owns fusion and fallback; never expose an optimization probe.

Check new methods and associated functions, including private and macro-generated ones, against the [PR rule](CONTRIBUTING.md#tensor-api-ownership).
An unjustified shortcut means rejecting the entire PR and requiring a full reimplementation.

## Focused verification

1. Name the missing evidence. Start from the recorded failure; reproduce it only if stale or insufficient. Test one suspected cause at its owner and stop when the result decides the next edit. Do not inherit a command list from a previous chunk.
2. Use Cargo's default incremental profiles for routine builds, Clippy and correctness tests, **including native GPU tests**. Running on a card is not release qualification. Keep one minimal feature set for the changed path; do not add unrelated backends.
3. Reuse results while the relevant code, inputs, build settings and loaded artifact are unchanged. Widen only to a path the change reaches. The [pre-commit checks](#candidate-review-commits-and-independent-context) are the acceptance boundary.

### Three-minute focused test threshold

A **focused test** answers one question: **does this one behavior work?** Run only the smallest test or reproducer that exercises it, then stop. Do not run formatting, Clippy, separate compile checks, documentation checks, unrelated tests or a suite as part of it.

**Three minutes is a diagnostic threshold, not an automatic stop.** After the first build, aim to answer within 180 seconds end to end, including incremental builds, image generation, linking, device waits, setup and execution. An ordinary edit triggering a full rebuild is not another first build. The initial cold build and [pre-commit verification](#candidate-review-commits-and-independent-context) are outside this threshold.

- Let an occasional, explained overrun finish if the check is progressing. Investigate an unexpected delay before repeating the check.
- If delays recur, assess their cumulative cost even when each run takes less than three minutes. Fix the demonstrated cause within scope without weakening coverage or tolerances.
- If the remedy requires broader work, pause before another costly run. Explain the bottleneck, proposed change, estimated savings and option to continue as planned. **Wait for the operator's decision** before expanding scope.

For separately requested work outside focused verification, explain the cost and obtain operator approval before a run expected to exceed five minutes.

### Explicit release commands

**Implicit release needs no recorded reason.** A tool, script or alias may select release mode internally, as the [`cargo xtask` alias](.cargo/config.toml) does for `cargo xtask amdgpu` when building HSACO objects.

**Explicit release needs a stated reason, not a review.** If you supply `--release` or Cargo's `-r`, `--profile release` or `--profile=release`, write the exact command (omit secrets) and one line on why a default-profile run cannot provide the evidence in the task note before running it. Passing the flag through a variable or writing a wrapper to supply it still counts as explicit.

Reserve release for evidence that needs release output: a requested performance measurement, artifact bytes or sizes comparable with a release, release qualification, or a tool that requires it. Use the default profile for correctness. A run expected to exceed five minutes still needs the operator's approval under [focused verification](#focused-verification).

For example, `cargo xtask cuda … --release` and `cargo build --release -p xtask` both need a recorded reason. The [release suite](#candidate-review-commits-and-independent-context) still requires an explicit operator request.

## Durable comments and documentation

Explain each contract once, beside the code that enforces it. Document rationale and safety, not task or PR history.
Replace stale explanations. Preserve license and provenance notices. Relevant issue links are fine.

Use READMEs and the book for the user journey, a short working example and limits that affect users' decisions. Lead with the action and expected result; put optional operational reference after the main flow.
If reading one well-organized source file answers an internal question, keep its explanation beside that code and skip a parallel guide. Do not create or expand book/README documentation just to narrate an internal refactor, helper, dispatch path or implementation sequence.
A central guide is useful when knobs, defaults, precedence, constraints or a workflow span several files. Gather those choices and their interactions in one place, link their owners, and avoid duplicating the implementation. Keep detailed single-owner invariants and rationale at the source.
When user-facing behavior changes, update affected guides, public API docs, runnable examples and skills in the same review unit. Internal-only changes need documentation at their owner when the contract changes, not automatic book or README edits. Verify documented commands, options, defaults, capabilities and links against the source.
Keep queues and verification logs in ignored task or scratch files.

The book's [capability tables](docs/src/features/index.md) list what a crate supports. The index says which pages are written by hand and which are generated.
When a change adds, removes or re-routes a capability, update that crate's page in the same review unit: an operation, an element type, a target gate, a math leaf.
A new support table goes on those pages; other chapters link to it.

[STATUS.md](STATUS.md) records how settled each crate is, what is not supported and what is planned.
Update it in the same review unit when a change moves a crate's label, adds or lifts a limitation, or delivers a planned item.
Its Planned list is public intent. The working queue stays in the ignored task files.

## Numerical parity and available hardware

For development checks and timing runs sharing GPUs on one machine, run Clumsy
jobs with `CLUMSY_DEVICE_LOCK=wait`. This coordinates development jobs; normal
workloads leave the optional lock off.
Once authorized, submit checks immediately in the background, even if the GPU is busy, and retain the task/log handle.
Compilation can proceed before device creation waits on the [shared device lock](docs/src/getting-started/environment.md#queue-gpu-jobs-across-checkouts).
Do not poll for idle hardware before submitting cooperating jobs.
If another participating development job or handoff names a custom lock, set `CLUMSY_DEVICE_LOCK_PATH` to that same absolute path. Use `fail` only when an immediate busy error is requested.
For external tools, hold the same file lock around the command. Never lock both launcher and child.
When jobs cannot coordinate by lock, run correctness checks below 90% utilization. In either case allow enough free VRAM and report benchmark contention from nonparticipating workloads.

Prefer **PyTorch CUDA** for ATen/HF comparisons. Match operation order, dtype and inputs. Report reference versions and both backends. Keep approved tolerances.

For [CPU BF16 models](docs/src/development/testing.md#model-reference-comparisons), perplexity must be within **1%** of the perplexity from saved HF logits.
Print element-wise CPU differences at the native tolerance as diagnostics, not defects. Do not loosen native gates.

A faithful **ROCm-only** ATen port may be contributed even without CUDA or confirmed PyTorch ROCm parity.
Run useful local checks, disclose mismatches and mark CUDA unverified. Memory-safety defects are not waived.

## ATen-first optimization and performance targets

Measure **Clumsy operation time / reference operation time**. Aim for **≤1.25**; **≤1.5** is acceptable for both contiguous and strided layouts.
Report regressions and results by case and layout. Use `optimize-kernel` and any agreed task-specific targets.

Match hardware, backend, inputs and timing boundaries. A same-device ROCm reference is valid for HIP timing. Do not compare timings across GPUs. Report missing hardware as unverified.

## Per-checkout storage budget and cache cleanup

Each checkout gets **60 GB (60,000,000,000 bytes)** including nested builds and scratch.
Run `du -sx -B1 <checkout-root>` once when finishing or on a storage error.

Spend time on the requested deliverable and its correctness. Delete unused build outputs and regenerable scratch by directory; do not inventory or hash their files or test that they rebuild. When the user names a directory to remove, confirm the path and remove it without asking again.

If selective cleanup would take more than five steps, stop sorting files. Once no build is using the target, run `cargo clean` in the selected checkout and use `rm -r -- <dir>` on large regenerable directories unrelated to the current task. Leave source, unique inputs or results, and other sessions' active work alone. Measure once after cleanup and return to the task as soon as there is room. Do not move caches outside the checkout.

## Rented machines

Renting costs money. Rent only on the operator's word for that run, and destroy each instance when its run ends.

**The agent that rents an instance inspects it itself, at least every two minutes, for as long as it is up. There is no exception.** Each inspection reads the instance's status, the run's progress since the last inspection and the cost so far. Destroy the instance when an inspection shows no progress since the one before. Do not hand the inspection to a sub-agent, script, watchdog, background timer or scheduled job, whatever it checks.

Prove the mechanics before the clock runs. Rehearse the package locally. Build it for a CPU the rented machine has: [`.cargo/config.toml`](.cargo/config.toml) defaults to the build machine's own, and [`xtask dist`](docs/src/development/distribution.md#building-with-xtask-dist) defaults to `x86-64-v3`. Send large files through a link the instance downloads, not over SSH from here. Attach the SSH key and confirm that the instance answers. Finish by listing the account's instances and confirming that none of yours is left. Report an instance you did not rent; do not destroy it.

## Local task state

Follow [Tracking a task](CONTRIBUTING.md#tracking-a-task) and use [github-development](.agents/skills/github-development/SKILL.md) when opening an issue and at selection, ownership changes and publication.
GitHub issues own the backlog, priorities, dependencies and assignments. A local entry is neither a claim nor approval to start.

**Execution index:** All checkouts share one ignored `.agents/tasks/index.md`: **Active by checkout**, then **one numbered queue** of selected implementation chunks in execution order.
Link each row to its issue and note. Name the next action and expected result. Keep checklists, evidence and local blockers in the note, not a second backlog.
Only active rows and their notes identify the verified checkout root and branch (exact SHA if detached). A historical checkout is not an assignment.

**“What’s next?”** Report active work here and the next shared item against current GitHub state. Distinguish a local row number from an issue number.
**“Take next”** selects row 1 unless the user names another. If this checkout is busy, report that work. A busy sibling does not block an unrelated task.
Read the note, confirm GitHub ownership first and re-read the index before moving the chunk to Active. Stop on overlap or an unmapped task; never switch checkouts to fill a slot.
If the queue is empty, report available issues; don't choose an order without direction.

**Transfer:** On user request, move active work to another free checkout. Confirm the previous owner has handed it off and preserve unfinished changes and evidence.
Update the existing active row and note with the new checkout, branch and next action before resuming. Do not infer a handoff from a merge or symlink.

**Track:** Link the issue in `.agents/tasks/YYYY-MM-DD-slug.md` using the user’s local date when known. Keep the implementation split, state, evidence and next action there.
Record each distinct failed check or missed target once in the existing note: what was tried, what happened, and a pointer to the evidence. Consult it before retrying. Retry only when a specific change or new evidence could change the outcome; otherwise try a different cause or report the blocker.
A failed or unrun check is a limitation, not a task. Temporary files go in `.agents/scratchpad/<slug>/`.

**Queue:** Re-read the index before editing. Update the affected row and note when state, owner or next action changes.
Append selected chunks in the supplied order; reorder on request. Preserve holds and stop decisions in the note; resume only on explicit reselection.
Renumber the queue or mark it Empty. Retain unmapped notes and historical decisions until reconciled; never turn them into assignments.

### Task completion and scratch cleanup

Remove the row after its work and processes finish. Keep the note while any open row uses it. Local completion does not close the issue.
Archive the outcome, revision if applicable, checks and limits at `.agents/tasks/archive/YYYY-MM-DD-slug.md`. Leave other follow-ups in their actual states.
Task state is Git-ignored; `.agents/skills/` is tracked.

**Clean up the task's scratch at completion, even below the storage budget.** Check which files and directories the task owns and whether another task, checkout or process still needs them. A shared scratchpad is not a shared trash can.

- Keep lightweight reports, scripts, patches, unique inputs and evidence needed for review, reproduction or follow-up. Fix links in the notes before removing their targets.
- Remove obsolete executables, build caches, generated shaders, assembly dumps and redundant profiler exports. Remove raw captures only after recording the measurements and conclusions and confirming nothing still needs the originals.
- Leave active, paused and shared work intact. If an artifact must stay, note why and who needs it.

Stop and ask if the owner or completion is unclear, the archive destination exists, or cleanup would touch another task’s work or evidence.

## Known limitations and follow-ups

Record problems, limitations and actionable improvements in the [task note](#local-task-state) as they surface during implementation, verification or independent review, even if unrelated to the task. Read-only reviewers pass findings to the coordinator.

Collect unresolved findings from every included chunk under `## Known limitations and follow-ups` in the [PR description](.github/PULL_REQUEST_TEMPLATE.md#known-limitations-and-follow-ups). Keep the list current through review.

- Use one bullet per finding. Name the component, behavior, impact and evidence or reproduction conditions. Link an existing issue with `Refs`, not a closing keyword.
- Distinguish confirmed bugs, suspected issues, intentional limitations, verification gaps and proposed improvements. An unrun check is not evidence of a bug.
- Keep private logs and local paths out of the PR. Report security concerns [privately](SECURITY.md#reporting-a-problem), never in the public list.

Get operator approval before expanding scope, fixing unrelated problems or opening new issues. Listing an in-scope correctness or safety defect does not satisfy the [review requirements](#candidate-review-commits-and-independent-context).

## Candidate-review commits and independent context

Use the agreed chunk as the unit of commit and independent review. Group related changes that share implementation and verification costs into one reviewable chunk. If the boundary is unclear, clarify it before splitting the work.
Keep intermediate edits and tuning gains uncommitted. For performance work, measure the agreed workload; a faster benchmark alone does not trigger a commit or review.

**Before every commit:** Run `cargo fmt --all --check`, strict Clippy for the touched packages in one feature set that compiles the change, and the [owning crate's tests](docs/src/development/testing.md).
Select test targets whose files changed or that call the changed code directly: on CPU always, on a native device only when a native path changed.

**Test the layer that changed, not the stack above it.** Make one pre-commit pass. Do not run Tensor, model or sibling-family suites for a lower-layer change. The only cross-layer target allowed is a recorded failure the change fixes, rerun where it failed.
Rebuild only affected device families; exercise only changed images or host paths on a card. Skip untouched docs. On review follow-up, recheck only what the fix touches and report what was skipped.

Full-size model runs are measurements for the task note. The one broad sweep is `cargo xtask test` under [release-procedure](.agents/skills/release-procedure/SKILL.md), run at release qualification. Do not approximate it for a commit, a chunk or a task.
**The release suite runs only on the operator's explicit request.** Do not run `cargo xtask test` for a commit, a review follow-up or a task, and do not carry permission over from an earlier run.
A request covers one batch, reruns after a failure included, and ends the moment a run of it exits with status 0; a later run needs a new request. Record the operator's exact line of approval with the run. The operator's request for release qualification or a tag handoff under release-procedure is such a request.
**A break that only the release suite finds is acceptable.** It is bisected and fixed there. Delivering the checked change comes before proving that nothing else moved.
Fix in-scope findings or record a reviewed, named allowance with its rationale. The optional `tools/githooks/pre-commit` checks staged whitespace and working-tree formatting, not package checks.

Start a fresh sub-agent for each new task, even if its role or checkout is unchanged. Resume an agent only for a continuation or correction of its own task. This applies to explorers and independent reviewers alike.

When the chunk meets its acceptance criteria and checks pass, self-review the combined diff, make one authorized commit, and immediately use `review-candidate` for independent review of that exact commit. Do not wait for a separate review request or the rest of the task file.
Close the chunk when review returns with no unresolved in-scope findings. If fixes are needed, group them into one follow-up and return the updated commit to the reviewer. If review is blocked, report the commit and mark review pending.

A review-only request does not authorize a new candidate. Honor stop and no-commit instructions. Push only when asked.
