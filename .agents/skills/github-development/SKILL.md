---
name: github-development
description: >-
  Select or claim Clumsy work, coordinate a tracking issue, split local chunks,
  or integrate reviewed branches for one pull request. Use for “what’s next?”
  and “take next”, not every edit or local review.
---

# Coordinate on GitHub, implement locally

Use the [contribution policy](../../../CONTRIBUTING.md#tracking-a-task) for
ownership and the [checkout instructions](../../../AGENTS.md#local-task-state)
for execution. GitHub access is not authorization to change anything. Confirm
the target repository, intended owner and requested action before writing.

## Select and start

1. Check the active checkout and shared execution index. For “what’s next?”,
   compare with open issues, milestones, dependencies and recent activity;
   report the result without claiming anything. Don't infer priority from issue
   numbers. Search closed issues and related PRs before proposing new work.
   Search results alone cannot establish availability.
2. For an approved task, reuse the matching issue or, if authorized, open one
   using the [tracking prompts](../../../.github/ISSUE_TEMPLATE/03-tracking.yml).
   Keep private notes, local paths and raw logs out. Use a sub-issue when work
   needs its own owner or independent acceptance, not for every commit. Use
   issue relationships for dependencies and the agreed milestone for priority
   or release grouping when applicable.
3. Check the live issue, discussion, linked PRs and parent scope. Respect
   existing claims, including active work without an assignee. For a split,
   co-ownership or transfer, record the agreement and boundaries on GitHub.
   Don't assume the authenticated account is the person doing the work.
4. Confirm the agreed assignees and **In progress** on GitHub. Recheck the
   shared index and record the issue number, checkout and chunk locally.
   Reconcile conflicting changes before starting, even if your assignment
   succeeded.
5. Run, verify and [review each chunk](../review-candidate/SKILL.md) locally.
   An issue can span several explicitly authorized checkouts. Assign disjoint
   work to each; keep the split, exact revisions and evidence in local notes.
   No remote branch, PR or GitHub update is needed per chunk.

Use **Backlog** for unselected work, **Todo** for ready work and **In review**
for a submission ready for review. Share meaningful decisions, blockers,
handoffs and review links, not a running log. Before publication, follow
[local integration](integration.md). Verify completion against the issue after
merge; **Done** is for completed work, **Not planned** and **Duplicate** are
explicit decisions, not cleanup shortcuts. Identify the original for duplicates.

## Optional headless route

The web UI works too. To inspect the upstream repository with `gh`:

```sh
repo=Wireless4024/clumsy-tensor
gh api user --jq .login
gh issue list -R "$repo" --state open --search 'status:"In progress"'
gh search issues --repo "$repo" --state open 'status:In progress'
gh api "repos/$repo/planning-statuses" --jq '.[].name'
```

The two searches are alternatives. `category:started` also includes **In review**.
Check the issue directly with `n` set to its GitHub number, not a local row:

```sh
gh issue view -R "$repo" "$n" --json title,body,comments
gh api "repos/$repo/issues/$n" \
  --jq '{state, status: .status.name, owners: [.assignees[].login]}'
```

For authorized writes, `gh issue edit "$n" -R "$repo" --add-assignee "$owner"`
adds an agreed owner without replacing others. Check the resulting status before
setting it. For example, to start an already assigned, open task, use
`gh api --method PATCH "repos/$repo/issues/$n" -f status='In progress'`.
[Status changes](https://docs.github.com/en/rest/issues/issues#update-an-issue)
can close or reopen issues. Check the actual state and owners after a write.

## Stop or recover

- Stop on unclear scope, assignment, permissions or conflicting work. Ask the
  owner or maintainer; don't claim around them or open a parallel issue.
- If a write fails or the result is uncertain, read back the live issue or
  search for the attempted creation. Report any partial change; don't retry
  blindly, undo another person's update or treat a failed claim as local work.
- If GitHub is unavailable, continue only previously confirmed work within
  its agreed scope. Mark status unverified. Reconcile before a new claim,
  transfer, scope change or publication.
