# Working with AI assistants

The repository includes short task guides under `.agents/skills/`. Each skill
identifies the relevant component, implementation owners, useful examples and
verification boundaries. They are checked in with the code so a fresh checkout
carries the same starting points.

AI assistance is welcome and disclosure is optional. Read the
[AI policy](https://github.com/Wireless4024/clumsy-tensor/blob/main/AI_POLICY.md)
and [contribution guide](https://github.com/Wireless4024/clumsy-tensor/blob/main/CONTRIBUTING.md)
before submitting work. Skills help you investigate and implement a change;
the submitter remains responsible for reviewing it and reporting evidence honestly.

## Start with one task

Open an assistant in the repository and ask it to use `learn-clumsy` to find the
right component or run a small CPU example. For tools that support named skills,
select the skill directly. For example, Claude Code accepts:

```text
/learn-clumsy Help me understand the layers and run the small CPU example.
/use-clumsy-tensor Apply a clumsy-compute operation to a Tensor.
/trace-compute-operation Trace Tensor division through the HIP implementation.
/use-higher-order-autograd Compute JtJv and retain a Taylor coefficient's history.
/add-new-op Help me choose the right layer for a parameterized activation.
/add-gpu-intrinsic-lowering Trace the owner for a new HIP shared-memory primitive.
```

Codex supports explicit skill selection with `$skill-name`, such as
`$learn-clumsy`. If a client does not discover repository skills, ask it to read
`AGENTS.md` and `.agents/skills/learn-clumsy/SKILL.md`, or the relevant task's
`SKILL.md`, and follow that guide. No client-specific command syntax is needed
for this fallback.

GitHub Copilot's [agent skills guide](https://docs.github.com/en/copilot/concepts/customizations/agent-skills)
lists the clients that can load `.agents/skills`, including its CLI and supported
IDE agent modes. If you're just browsing on GitHub, open a file and use the
**Copilot icon** to ask questions or get a code explanation, when Copilot is
available for your account. [GitHub's codebase guide](https://docs.github.com/en/copilot/tutorials/explore-a-codebase)
explains how to give chat the relevant context. If chat does not load skills,
ask it to read the `SKILL.md` explicitly.

Select the implementation checkout explicitly before using a skill. Follow that
checkout's `AGENTS.md` for scope and link resolution, including when skills are
discovered through a shared link. Run shell commands from the selected checkout.
Start with the relevant API or source owner; introductory guides are for setup
or missing context. Normal build prerequisites still apply. Reading a skill does
not install a compiler, GPU SDK, model checkpoint or Python package.

## Available skills

### Learn and use the components

| Skill | What it helps with |
| --- | --- |
| [learn-clumsy](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/learn-clumsy/SKILL.md) | Component map, first CPU example and choosing a focused workflow. |
| [use-clumsy-tensor](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/use-clumsy-tensor/SKILL.md) | Construction, views, mutation, execution owners, compute-operation adapters and gradients. |
| [trace-compute-operation](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/trace-compute-operation/SKILL.md) | BinaryOp and related abstractions, derivative rules, scalar/packet traversal, kernel exports and target leaves. |
| [use-raw-tensor-memory](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/use-raw-tensor-memory/SKILL.md) | Generic Memory APIs, get/set, RawTensor layout/traversal and unsafe access contracts. |
| [configure-clumsy](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/configure-clumsy/SKILL.md) | Existing build-time settings, JSON5/inline precedence, scoped catalogs and behavioral checks. |
| [use-higher-order-autograd](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/use-higher-order-autograd/SKILL.md) | JVP/VJP, JᵀJv, Hessian products, ordinary Taylor coefficients and retained histories. |
| [fit-with-gauss-newton](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/fit-with-gauss-newton/SKILL.md) | Residual objectives, matrix-free CPU fitting, prepared curvature and optimizer reports. |
| [run-scientific-workloads](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/run-scientific-workloads/SKILL.md) | Fluid, PINN, dynamics and fractional calculus examples, bounded experiments, physical derivatives and numerical limits. |
| [run-inference](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/run-inference/SKILL.md) | Numerical smoke tests, real chat, readiness, Responses streaming and local sessions. |
| [connect-openwebui](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/connect-openwebui/SKILL.md) | Isolated pip setup, Responses/image connections, conversation storage, FIFO and client cancellation checks. |
| [prepare-training-data](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/prepare-training-data/SKILL.md) | Async datasets, OpenAI-style JSONL, assistant loss masks, Polars/HF file exchange and pipelined tiny-model training. |

### Build and extend the components

| Skill | What it helps with |
| --- | --- |
| [build-and-verify](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/build-and-verify/SKILL.md) | Toolchain prerequisites, focused tests, feature selection and matching device images. |
| [release-procedure](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/release-procedure/SKILL.md) | Pre-release checks, focused failure retests, the verified commit to tag manually and where release assets come from. |
| [bump-dependencies](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/bump-dependencies/SKILL.md) | Workspace release versions, targeted dependency and lockfile updates, local patches and publication boundaries. |
| [add-gpu-intrinsic-lowering](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/add-gpu-intrinsic-lowering/SKILL.md) | Raw intrinsic generation, compute adapters and AMD LLVM passes. |
| [add-new-op](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/add-new-op/SKILL.md) | Scalar math, typed Tensor operations, native exports and capture identities. |
| [extend-autograd](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/extend-autograd/SKILL.md) | VJP, JVP, Taylor, retained dependencies and gradient destinations. |
| [add-or-update-dtype](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/add-or-update-dtype/SKILL.md) | Storage and serialization, scalar arithmetic, training precision and native coverage. |
| [add-transformer-model](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/add-transformer-model/SKILL.md) | Architecture registration, loading, residency groups and decoder state. |
| [optimize-kernel](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/optimize-kernel/SKILL.md) | Matched baselines, native profiling, focused changes and measured acceptance. |
| [reuse-third-party-code](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/reuse-third-party-code/SKILL.md) | Donor provenance, applicable licenses, retained notices and package-level checks. |
| [github-development](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/github-development/SKILL.md) | Find, open and classify issues, coordinate ownership, split local work and integrate reviewed changes for a pull request. |
| [review-candidate](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/review-candidate/SKILL.md) | Requested or required committed independent review; audit-only work does not prepare a new candidate. |
| [un-clumcy](https://github.com/Wireless4024/clumsy-tensor/blob/main/.agents/skills/un-clumcy/SKILL.md) | On request, review one production path and nearby code for waste, shortcuts, needless complexity or repeated operations worth sharing, or map one crate or kernel family into an inventory the operator selects from. The inventory runs baseline checks and scratch probes, briefs read-only reviewers and keeps a task note. A broad request settles the mode before any scan. |

The orientation skill also points to runtime/I/O, dataset readers and misc
kernels. Individual skills are task guides, not claims that every dtype,
transform, model or backend combination is supported.

## Local task notes and scratch work

Use [GitHub issues](https://github.com/Wireless4024/clumsy-tensor/issues) for tasks
and ownership. Follow the selected checkout's [repository instructions](https://github.com/Wireless4024/clumsy-tensor/blob/main/AGENTS.md#local-task-state)
for the local execution index, implementation notes, evidence and cleanup.

## One shared skill tree

The canonical file for a task is `.agents/skills/<name>/SKILL.md`, with `name`
and `description` YAML frontmatter. Each skill also has optional
`agents/openai.yaml` metadata for clients that use it.

`.claude/skills` is a relative symlink to `../.agents/skills`. Edit the canonical
tree so the two entry points stay in sync. The link remains inside the checkout
and does not install anything into a user's personal configuration.

If a checkout materializes that symlink as an ordinary text file, use the
canonical skill path directly or restore symlink support for the checkout.
Avoid maintaining a second copy of the skill contents.

This follows the [Agent Skills format](https://agentskills.io/specification)
and the shared-tree arrangement used by
[PyTorch](https://github.com/pytorch/pytorch/tree/04fe0974900dc7034a4b27ed4c74afe464fe133e/.agents/skills).
The Clumsy workflows are written against this repository's own source.
See the client documentation for
[Claude Code](https://code.claude.com/docs/en/skills) and
[Codex](https://developers.openai.com/codex/skills/) discovery and invocation.

## Keep skills useful

Keep each guide focused on one task. Put its trigger in the frontmatter and
link to detailed documentation instead of copying a manual into the prompt.
Use repository-relative paths, current source owners and runnable commands;
avoid machine-specific paths, temporary artifacts or assumptions about a GPU.

When changing a workflow, check its links, feature names and command owners.
Validate the frontmatter and UI metadata, confirm the Claude link resolves to
the same files, and try a representative task with only that skill as guidance.
Distinguish a source walkthrough from a command that was actually executed.
Use the [documentation checks](documentation.md) when updating this chapter.
