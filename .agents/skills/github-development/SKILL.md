---
name: github-development
description: >-
  Find, open, classify or claim Clumsy issues, coordinate local work or integrate
  reviewed branches for one pull request. Use for opening an issue, issue triage,
  “what’s next?” and “take next”, not every edit or local review.
---

# Coordinate on GitHub, implement locally

Use the [contribution policy](../../../CONTRIBUTING.md#tracking-a-task) for
ownership and the [checkout instructions](../../../AGENTS.md#local-task-state)
for execution. GitHub access is not authorization to change anything. Confirm
the target repository, intended owner and requested action before writing.
For triage alone, [classify the issue](#classify-an-issue) without claiming it.

## Select and start

1. Check the active checkout and shared execution index. For “what’s next?”,
   report active work here and the next queued chunk without claiming either.
   Compare with live priorities, milestones, dependencies and recent activity.
   Search closed issues and related PRs before proposing new work.
2. For an approved task, reuse the matching issue or, if authorized, open one
   using the [tracking prompts](../../../.github/ISSUE_TEMPLATE/03-tracking.yml).
   Keep private notes, local paths and raw logs out. When adding metadata,
   [classify the issue](#classify-an-issue).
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
for a submission ready for review. Share meaningful decisions, handoffs and
review links, not a running log.

When work stalls or resumes, follow the [blocker guidance](../../../CONTRIBUTING.md#blockers).
For authorized updates, read the current issue body, add or update `### Blockers`
and remove resolved entries. Preserve unrelated text. A `#123` mention alone
does not set GitHub's **Blocked by** relationship.

Before publication, follow [local integration](integration.md). Verify completion
against the issue after merge; **Done** is for completed work, **Not planned** and
**Duplicate** are explicit decisions, not cleanup shortcuts. Identify the original
for duplicates.

## Classify an issue

Read the goal and existing metadata first. Change only the requested fields
and verify the result on GitHub. Leave community conversations out of task triage.

- **Type:** Use **Bug** for broken behavior, **Feature** for a new capability
  and **Task** for work such as investigation, maintenance or qualification.
  Don't repeat the type or status as a label.
- **Labels:** Choose relevant active labels. Use `area:*` for owning components
  (e.g. `area:runtime`), `topic:*` for cross-cutting concerns, `target:*` for
  platforms or backends and `needs:*` for specific outstanding requests.
  Filter by area rather than creating a project per subsystem.
- **Planning:** Priority ranks work; Effort estimates its size. Set only agreed
  values. Don't infer priority from issue numbers or guess missing estimates.
  Preserve agreed milestones for release or priority groups.
- **Relationships:** Use **Relates to** for shared context when neither issue
  blocks the other. Mark A **blocked by** B only if A must wait for B.
  Use a sub-issue for separate ownership or acceptance, not for every commit.

## Headless route

An agent has no web UI, so `gh` is its only route; a person can use either.
To inspect active labels and find candidates by area, readiness or current work:

```sh
repo=Wireless4024/clumsy-tensor
gh api user --jq .login
gh api --paginate "repos/$repo/labels?per_page=100" \
  --jq '.[] | select(.archived_at == null) | .name'
gh issue list -R "$repo" --state open --search 'label:"area:runtime"'
gh issue list -R "$repo" --state open --search 'status:Todo no:assignee'
gh issue list -R "$repo" --state open --search 'status:"In progress"'
gh api "repos/$repo/planning-statuses" --jq '.[].name'
```

**Todo** without an assignee is a lead, not proof the work is available.
`category:started` includes both **In progress** and **In review**.
Check the issue directly with `n` set to its GitHub number, not a local row:

```sh
gh issue view -R "$repo" "$n" --json title,body,comments
gh api "repos/$repo/issues/$n" \
  --jq '{state, status: .status.name, owners: [.assignees[].login],
         type: .type.name, labels: [.labels[].name], milestone: .milestone.title,
         issue_field_values, issue_dependencies_summary}'
```

To open an authorized issue, search for an existing one first. Use the applicable
headings from the [tracking form](../../../.github/ISSUE_TEMPLATE/03-tracking.yml),
then create the issue with its type and labels:

```sh
gh issue list -R "$repo" --state all --search "$terms in:title,body"
url=$(gh issue create -R "$repo" --type Task --title "$title" \
  --body-file "$body" --label topic:docs --label area:runtime) &&
  n=${url##*/}
```

`gh` has no flag for Priority or Effort. They are issue fields, set through the
API by field id and option name. Take the id from any issue that has the field:

```sh
field=$(gh api --paginate "repos/$repo/issues?state=all&per_page=100" --jq \
  '.[].issue_field_values[]? | select(.issue_field_name == "Priority")
    | .issue_field_id' | head -n1)
[ -n "$n" ] && [ -n "$field" ] &&
  printf '{"issue_field_values":[{"field_id":%s,"value":"%s"}]}' \
    "$field" "$priority" |
  gh api --method POST "repos/$repo/issues/$n/issue-field-values" --input - &&
  gh api --method PATCH "repos/$repo/issues/$n" -f status="$status"
```

`$priority` and `$status` are the agreed values, such as High and Todo. `POST`
adds a value and keeps the others; `PUT` replaces them all, and an empty array
clears every value. Priority takes Low, Medium or High, and Effort is set the
same way. Read the issue back with the command above to confirm type, status,
labels and fields.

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
