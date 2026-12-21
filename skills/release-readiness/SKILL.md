---
name: release-readiness
description: >-
  Inspect GitHub issues and pull requests before a NanoLang release, scope them
  to the release in progress, and close stale work only with an explicit,
  auditable annotation.
---

# Release Readiness

I do not release while work scoped to the release is still open. This check
uses the GitHub CLI and requires an authenticated account with permission to
read the repository and close issues or pull requests.

## Scope

1. Resolve the repository with `gh repo view --json nameWithOwner`.
2. Set `RELEASE_VERSION` to the version being prepared.
3. Inspect every open issue and pull request. Do not rely only on the current
   milestone or label; inspect titles, bodies, labels, milestones, and linked
   work.
4. Treat an item as release-scoped when it has the `release/v$RELEASE_VERSION`
   label, the `v$RELEASE_VERSION` milestone, or explicitly names the release
   in its title or body.

For v5.1.0 and v5.1.1 I use my pinned delivery plan and supplement.
I retain current, mixed and unclassified work until I have an approved
disposition. Moving the release root to another milestone still leaves
its approved obligations in scope. My [final handoff](../releasing/SKILL.md#my-explicit-final-publication-handoff-1280)
requires exact current acceptance and keeps the reviewed root and publication
coordination issue open through the release.

## Triage

For each release-scoped open item:

- Merge it if it is complete and approved.
- Move it to a later release if it is valid but not part of this release.
- Close it when it is stale, superseded, already fixed, or no longer
  reproducible.

Before closing a stale issue or pull request, add a comment using this form:

```text
Stale for release vX.Y.Z: closing because <specific reason>.
Evidence: <commit, replacement issue/PR, decision, or reproduction result>.
Reopen or reference <link> if this is still relevant.
```

Apply the `stale` label when the repository has one. Do not close a pull
request solely because it is old: record why the proposed change is no longer
wanted or has been superseded.

## Gate

Run:

```bash
gh issue list --state open --limit 1000 --json number,title,body,url,labels,milestone
gh pr list --state open --limit 1000 --json number,title,body,url,labels,milestone
```

I save the query output and triage comments in the release evidence. I
require an explicit review for each disposition and the final handoff for
the managed 5.1 releases.

This skill requires an LLM coding CLI. Human-only release handling is not a
supported path because the review requires repository context, roadmap
linking, and precise stale annotations.
