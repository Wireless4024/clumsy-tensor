# Integrate reviewed work for one pull request

Use this for coordinated maintainer work, not as a branch policy for contributors.
For example, `dev-2` through `dev-5` can deliver four reviewed chunks of one
feature locally. Only the combined publication branch needs to leave the machine.

1. Identify the target issue(s), target branch and exact base. Check the agreed
   scope, owners, dependencies and any existing PR. Select a single cohesive
   result and list its reviewed commit IDs in dependency order. Split unrelated
   work into separate submissions.
2. Confirm explicit authorization for the source refs and a clean, dedicated
   local integration branch based on the agreed base. Stay in the assigned
   checkout. Check each base-to-tip range, including follow-up fixes; exclude
   unreviewed commits, unrelated history and private material.
3. Integrate the approved commits locally in order. Apply the
   [commit gates](../../../AGENTS.md#candidate-review-commits-and-independent-context)
   before creating any new commits. Merge an entire tip only
   when its full range belongs; otherwise agree on the exact commits to pick.
   Preserve authorship and attribution. Stop on an ambiguous conflict, moving
   input or missing dependency. Don't rewrite or delete the source branches.
4. Inspect the full result against the base, especially interactions and
   conflict resolutions. Reuse matching evidence and check affected paths together.
   Obtain [independent review](../review-candidate/SKILL.md) of the exact
   integrated base-to-tip diff. Reuse an existing review only if it covered that
   very result. Don't make an empty commit to request review.
5. Before publishing, verify that the target base, issue scope and reviewed
   tip still match. Check commit messages for unintended closing keywords.
   If inputs moved, reconcile and recheck affected changes.
   Report the SHAs, checks and gaps. **Stop here unless publication is authorized.**
6. Push only the reviewed publication branch, never the development branches
   or the default branch. Open or update **one** [PR](../../../.github/PULL_REQUEST_TEMPLATE.md)
   against the agreed target. Describe the review order, combined validation
   and remaining work. Follow the [issue linking rules](../../../CONTRIBUTING.md#opening-a-pull-request).
   Verify the live PR base, head and issue references. Opening a PR is not
   permission to merge it.
