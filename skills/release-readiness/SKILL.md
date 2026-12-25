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
4. Read `docs/RELEASE_DELIVERY_PLAN.json` and its approval/source record before interpreting historical scope. The owner-approved 2026-11-28 split supersedes the old placement of all 55 commitments in 5.1. Check its complete per-entry map and current issue/PR disposition against the live milestone and body; preserve the original requirements/evidence and all explicit exclusions.
5. Treat an item as release-scoped when it has the `release/v$RELEASE_VERSION` label, the `v$RELEASE_VERSION` milestone, or explicitly names the release in its current title/body. An exact reviewed issue/PR disposition in the approved plan may move its broader/future contract to the listed later/infrastructure milestone; its dated old body may still name 5.1 as provenance. I require the live destination and explicit approved-disposition marker to match before applying that override. A milestone move alone, an unregistered exception or an old ancestor does not remove a gate.
6. Keep every supported 5.1 shipped-path correctness, ownership/lifetime, refusal/prior-output, original test/corpus, sanitizer, platform, CI, canonical integration and publication obligation in 5.1, regardless of a broader parent's destination. Current/mixed/unclassified failures stay in the current release until a specific reviewed evidence-backed disposition exists. In particular 1252/1253/1265/1053 and compiler long-path 1055 remain 5.1; complete pure translator 1142 is 5.3 and Literate AI 1039 is independent infrastructure. I do not skip or alter a test, assertion, deadline or repository rule to enact a scope decision.
7. I retain the original 161-item approved plan and receipt unchanged. Owner-approved new formal follow-ons may be recorded in `docs/RELEASE_SCOPE_SUPPLEMENT.json`: I require the exact base-plan SHA256, explicit owner approval and issue selection, unchanged primary allocation and product/test/budget/ruleset gates, and exact reviewed title/body identities with no milestone. This supplement cannot override any baseline assignment. A current release label/milestone, changed identity, missing approval or unregistered work still blocks. Under #1289 my owner selects the future formal backlog for #1286/#1287; a discovered shipped-path defect must retain current release tracking.

The release gate reports all open items, but only release-scoped items block
the release. Unscoped work remains visible and must not be closed merely to
make the gate green.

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

I also run `python3 docs/evidence/delivery-split-20261128/verify.py --repo . --live` to check the approved mapping and live tracking before final scope triage. New/unregistered items still require full review and default conservatively; this verifier is not a replacement for native tests or the full release gates.

The gate passes only when no release-scoped issue or pull request remains
open. Save the query output and the triage comments in the release evidence;
the absence of an item from a list is not evidence that it was reviewed.

This skill requires an LLM coding CLI. Human-only release handling is not a
supported path because the review requires repository context, roadmap
linking, and precise stale annotations.

My actual `scripts/release.sh` gate calls `skills/releasing/check_scope.py` and the shared `releasing.lib.scope` classifier. Failed/capped/malformed GitHub data and missing/unapproved plans fail closed. I require current/mixed/unregistered blockers and conflicting current labels to remain gates; preserved historical text alone does not reverse an exact approved later/infrastructure disposition.

The current classifier also loads the sibling `RELEASE_SCOPE_SUPPLEMENT.json` when present, or an explicit `--supplement` file. Its approved new reviews extend the current check without changing the historical delivery archive or its canonical-plan comparison. With no supplement, the original unregistered-work refusal remains in force.
