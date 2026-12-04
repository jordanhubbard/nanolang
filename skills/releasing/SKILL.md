---
name: releasing
description: >-
  Cut a NanoLang release. Defines the ordered gates, and indexes the child
  skills that own each one. Use before running make release, make release-minor,
  or make release-major, and whenever a release is being prepared by hand.
---

# Releasing

I require an LLM to release me, so my release process is written to be read
rather than only executed. This file is the rule set and the index. Each gate
that needs judgment has its own `SKILL.md` in a subdirectory, and each of those
has a Python helper that does the mechanical part.

## The rule that motivates all of this

**My documentation is updated as the last step before tagging, not the first
step of the next release.**

Before 4.0 there was no documentation step in `scripts/release.sh` at all. It
went: prerequisites, version, changelog, `package.json`, `make test`, tag. The
consequences were not hypothetical:

- `CONTRIBUTING.md` went the entire 4.0 development span without a single
  commit while the verifier, the optimization policy, and the fuzzing surfaces
  all changed underneath it. Contributors were being held to the 3.5 rules.
- The presentation deck was rebuilt and published *after* the tag, by hand.
- `build_deck.py` printed `built 12 slides` throughout the 14-slide edition,
  and the manifest hardcoded a third number.

A release that ships correct code with prose describing the previous release
has shipped a lie about itself. That is the same failure as a verifier that
reports success for what it did not check, and it gets the same treatment: the
check runs, and it is not allowed to be silent.

## Order

Gates run in this order. Each one must pass, or be acknowledged with a reason,
before the next begins.

| # | Gate | Owner | Command |
|---|---|---|---|
| 1 | Release-scoped issues and PRs are closed or moved | [`release-readiness`](../release-readiness/SKILL.md) | `gh` review, by hand |
| 2 | The tree builds clean and every test passes | this file | `make clean && make && make test` |
| 3 | User-facing prose is current | [`documentation/`](documentation/SKILL.md) | `make release-docs-check` |
| 4 | Deck and narrative are current and self-consistent | [`presentation/`](presentation/SKILL.md) | `make release-docs-check` |
| 5 | Changelog, version bump, tag, GitHub release | `scripts/release.sh` | `make release[-minor\|-major]` |
| 6 | Deck and narrative published to Google | [`presentation/`](presentation/SKILL.md) | explicit, human-initiated |

Gates 3 and 4 run together as `make release-docs-check`, and `scripts/release.sh`
invokes it immediately before it tags. Gate 6 is deliberately after the tag and
deliberately manual: it writes to a personal Google Drive and is outward-facing,
so it is not something an automated release run should do unattended.

## Acknowledging rather than fixing

A gate may be released past, but not silently. Set `RELEASE_DOCS_ACK` to a
*reason*:

```sh
RELEASE_DOCS_ACK="user guide covers no surface that changed" make release
```

A boolean is rejected on purpose. `RELEASE_DOCS_ACK=1` tells a later reader
nothing, and the entire point of the gate is that silence about a document
stops being available. Whatever reason is given belongs in the release notes.

## How this is factored

The child skills own *what* to check. The shared library owns *how*, because
every artifact asks the same question and four copies of it would drift:

```
skills/releasing/
  SKILL.md                          this file: rules, order, index
  lib/
    repo.py                         git, the release boundary, path matching
    staleness.py                    "its subject moved and it did not"
    report.py                       one finding format, one exit convention
  documentation/
    SKILL.md                        README, CONTRIBUTING, user guide, roadmap
    check_documentation.py          a manifest, not an algorithm
  presentation/
    SKILL.md                        deck and narrative
    check_presentation.py           staleness, plus spec-vs-builder agreement
```

Adding an artifact is adding a `Watch` to a manifest. If you find yourself
writing a second implementation of "did this change since the last tag", it
belongs in `lib/`.

The gates are tested in `tests/test_release_gates.py`, which replays the
3.5 → 4.0 release and requires the documentation gate to catch
`CONTRIBUTING.md`. A gate nobody has watched fail is not evidence of anything.

## My 5.1 merge-check policy

I declare my minimum merge contexts in `.github/merge-gates.json`. I preserve
the existing 11 checks and propose the fast gate, immutable image, sanitizer
stages, coverage generations, performance job and all eight qualification legs.
Issue #1051 requires owner approval for the exact ruleset change. My exporter
does not apply repository settings and preserves every unrelated rule, bypass,
branch condition and existing check producer binding.

I capture the actual ruleset and all pages of exact candidate check runs:

```sh
gate_candidate_sha=$(git rev-parse HEAD)
gh api repos/jordanhubbard/nanolang/rulesets/21250292 > /tmp/nanolang-ruleset.json
gh api --paginate --slurp "repos/jordanhubbard/nanolang/commits/$gate_candidate_sha/check-runs?per_page=100" > /tmp/nanolang-checks.json
python3 scripts/ci_merge_gate_policy.py --observed-ruleset /tmp/nanolang-ruleset.json \
  --observed-checks /tmp/nanolang-checks.json --check --require-head-success
```

Missing names, incomplete observations,
pending, failed, skipped or neutral contexts do not establish native release
evidence. The read-only `--payload <proposal.json>` option emits the additive
settings for review; it never applies them. I keep #1049/#1053's blocking-policy
restoration and #1051's owner approval visible until complete.

For pure documentation changes I emit the eight exact qualification names with
an explicit nonexecution message. Code/unknown PR ranges and manual dispatch
execute the real matrix. Before tagging 5.1 I require a full exact-candidate
native run and its corpus evidence; documentation stand-ins and a context-name
audit cannot replace it. All original 5.1 scope, native lifecycle and security
obligations remain in force independently of this check inventory.

## Before tagging, by hand

### My explicit final publication handoff

I prepare and qualify my final version metadata on exact main candidate C before
using the final publication entry point. An external handoff binds C and a
separate evidence-only descendant E on its fixed remote evidence branch. Every
other current issue/PR must be closed; only my exact, still-open publication
root may remain, with its candidate/evidence marker and reviewed body identity.
My ordinary release scope classifier remains unchanged and still blocks that
root. This entry point grants no current release readiness.

```sh
./scripts/release.sh --verify-handoff /external/handoff.json
./scripts/release.sh --publish-handoff /external/handoff.json
```

I verify the actual shell controls without tags, pushes or GitHub releases:

```sh
make -f Makefile.gnu test-release-publication
```

The controller checks exact Git blobs, source/version identity, complete live
scope and current required plus fixed check contexts. It verifies review-record
structure and custody; evidence semantics and reviewer independence remain
attested. It does not turn successful conditional documentation jobs into native
execution evidence. My release agent must inspect the original candidate-bound
corpus/platform/bootstrap/sanitizer receipts before writing passed review claims.

Publication revalidates readiness before outward actions, uses an explicit
non-force tag refspec and pinned notes, and verifies matching recovery state.
It writes an external receipt and never closes my release root. I retain that
root and the active release goal until publication and all final acceptance
actually complete. Conflicting existing tags/releases are never overwritten.

The helpers report staleness; they cannot write prose. When a gate names a
document, open it and ask what this release changed about what it claims:

- `README.md` — do I still describe what I am and how to run me?
- `CONTRIBUTING.md` — are the rules and the gate commands the ones now enforced?
- `userguide/` — does any lesson teach a surface that moved?
- `docs/ROADMAP.md` — is anything still listed as pending that shipped?
- `docs/presentation/` — see [`presentation/SKILL.md`](presentation/SKILL.md).

Then re-run `make release-docs-check` and proceed to gate 5.
