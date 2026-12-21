---
name: releasing
description: >-
  Cut a NanoLang release using productive validation and required product,
  security and publication acceptance. Read before preparing a release.
---

# Releasing

I keep my owner-approved product scope, target-host acceptance, source/security
review and publication authorization. I remove duplicate validation gates and
checks with no documented product discovery under #1360. My
[gate inventory](../../docs/release-gates/README.md) records the source pins,
discoveries, retired checks and counting assumptions.

## My release order

1. I finish the approved release commitments. I use
   [`release-readiness`](../release-readiness/SKILL.md) to distinguish current
   work from the approved later deliveries. An open product failure remains open.
2. I qualify the exact release inputs with strict builds/examples, sanitizers,
   the original native/corpus/platform requirements and one consolidated
   independent source/security review. I reuse evidence only for identical
   inputs and profiles. I repeat only checks invalidated by a relevant change
   or failure. Main CI's 120-second shadow setting does not replace the original
   native emitter's ten-second child deadline.
   - Strict examples are a pre-release gate, not a per-PR check. Before I tag,
     I dispatch `.github/workflows/pre-release-examples.yml` for the release
     candidate (`gh workflow run pre-release-examples.yml --ref <candidate> -f
     release=<version>`, or push the candidate to `release/<version>`). Its
     receipt artifact must say `pass` for every platform. A failed leg is
     classified build, test or infra: I fix build and test failures and re-run
     infra failures; I do not waive any of them.
     After the release PR lands, my ordinary release script dispatches the
     workflow on `main` and waits for its receipt. I verify the release label,
     run identity, exact landed commit and every examples platform before tagging.
   - Every required platform in `vteam.project.json` (linux-amd64,
     macos-arm64, windows-arm64 for 5.2.0) must pass the
     `release-platform-matrix.yml` legs at the candidate commit, and its
     promotion gate job must pass. `scripts/release_platform_gate.py` refuses
     partial-platform promotion (#1684). [`docs/PLATFORMS.md`](../../docs/PLATFORMS.md)
     shows the current state.
   - The pinned literate-ai 1.5.2 cycle (`litai-sdlc.yml`, or `make litai-sdlc`
     locally) must produce a passing receipt on every required platform, and
     `scripts/litai_sdlc.py verify --require-platforms` must accept the three
     receipts at one commit (#1687). The authority stage checks the release
     label against `src/version.h` and every version mirror in
     `tools/litai/pin.json`. My release script updates the mirrors and the
     authority review and checks the landed versions before tagging (#1694).
3. I update changed user-facing prose and version metadata as ordinary release
   work. I use [`documentation/`](documentation/SKILL.md) and
   [`presentation/`](presentation/SKILL.md) for authoring. I keep
   `make docs-site-check` (`mkdocs build --strict` of `docs/`) and
   `make userguide-html` clean. I retired the separate timestamp, link-check,
   API-generation, slide-count and documentation-review publication contexts
   under #1360.
4. I publish through `scripts/release.sh` only after the remaining acceptance
   requirements pass. I preserve authentication, exact candidate identity,
   non-force updates, existing-tag collision refusal and recovery checks.
   - My local release test gate is `make test-quick`, the suite CI runs on
     every PR. I can select the full suite with `RELEASE_TEST_TARGET=test`.
     I track hosted Full Suite qualification under #1378. On failure the
     script prints the last 40 lines of the selected gate's output.
   - The script waits for the release PR's checks to register before it
     watches them: every context the `main` rulesets and branch protection
     require, or at least one check when none is required. It waits up to
     `RELEASE_CHECKS_WAIT_SECONDS` (default 1800) and names any required check
     still missing. If it stops there, I finish the merge, tag and release by
     hand from the same release PR.
5. I publish the deck to the existing Google destinations only when explicitly
   authorized. A repository release grants no authority to write a personal Drive.

## My merge ruleset (#1051)

My active `sanity` ruleset (21250292) requires `Build and Test (ubuntu-latest, x64)`
and `Strict examples (x64)` on my default branch. The latter runs the example
regressions. My [approved #1360 payload](../../docs/release-gates/retirement-only-ruleset.json)
records these exact contexts and the retained protections.

I published v5.1.0 with those two merge requirements. My pending
[5.1 restoration proposal](../../docs/release-gates/proposed-ruleset.json) keeps
both and adds `Memory Sanitizers` and eight native qualification contexts:

| Linux context | Darwin context |
|---|---|
| `Qualification (retirement, ubuntu-latest)` | `Qualification (retirement, xcode-27)` |
| `Qualification (compiler-contracts, ubuntu-latest)` | `Qualification (compiler-contracts, xcode-27)` |
| `Qualification (contract-effects, ubuntu-latest)` | `Qualification (contract-effects, xcode-27)` |
| `Qualification (record-maps, ubuntu-latest)` | `Qualification (record-maps, xcode-27)` |

For later releases I keep the two approved merge contexts until the owner
approves a replacement. I qualify sanitizers and the native corpora on the
exact candidate as part of release acceptance. `Immutable instrumented
toolchain` and `Memory Sanitizers Stage 1` are prerequisites of the sanitizer
consumer. I leave `Fast gate (GCC and clang)`, `Coverage compiler generations`,
`Performance Benchmarks` and `Benchmark measurement check` out of the merge
requirements under [my per-leg #1360 decisions](../../docs/release-gates/matrix-leg-decisions.md).

Before I add the nine contexts, I verify blocking Darwin qualification (#1049),
the blocking sanitizer result (#1053) and the Linux contract-effects repair
(#1718). I verify that code and documentation-only PRs both report each required
name. The qualification workflow's path filter currently prevents that on
documentation-only PRs. After the owner approves the exact payload, I preserve
unrelated rules and check bindings and read back the applied settings.

I run this read-only audit before release and for every proposed check rename,
matrix edit or ruleset change. I set `candidate_sha` to the commit SHA GitHub
used for the checks under review. I use the last approved payload for live
readback and the intended payload for job names. I confirm that `ci.yml` and
`retirement-qualification.yml` produced their respective checks. Before applying
a change I repeat the name check on a code PR and a documentation-only PR.

```bash
set -euo pipefail
repo=jordanhubbard/nanolang
candidate_sha='<exact check SHA>'
[[ "$candidate_sha" =~ ^[0-9a-f]{40}$ ]]
approved=docs/release-gates/retirement-only-ruleset.json
intended="$approved"  # For restoration testing, use docs/release-gates/proposed-ruleset.json.
live=$(gh api "repos/$repo/rulesets/21250292" |
  jq -S '{name, target, enforcement, bypass_actors, conditions, rules}')
diff -u <(jq -S . "$approved") <(printf '%s\n' "$live")
gh api --paginate "repos/$repo/commits/$candidate_sha/check-runs?per_page=100" |
  jq -es --slurpfile policy "$intended" '
    ([ $policy[0].rules[] | select(.type == "required_status_checks")
       | .parameters.required_status_checks[].context ] | unique) as $required
    | ([ .[].check_runs[] | select(.app.slug == "github-actions") | .name ] | unique) as $reported
    | ($required - $reported) as $missing
    | if ($required | length) == 0 then error("I require a nonempty merge policy")
      elif ($missing | length) > 0 then error("I am missing checks: \($missing | join(", "))")
      else $required end'
```

I stop on drift and reconcile the workflow names and approved ruleset. A
reported name verifies registration. Release acceptance requires successful
native jobs on the exact candidate. Skipped jobs and documentation stand-ins
provide no native evidence.

## My explicit final publication handoff (#1280)

I carry the reviewed final publication controller from the 5.1 integration
branch (PR #1335, merge `944633283df`) on main unchanged. It is pure release
tooling: `skills/releasing/lib/publication.py`, `skills/releasing/publish_handoff.py`,
its pinned inputs `docs/RELEASE_DELIVERY_PLAN.json` (SHA-256 `989aa828…251f`),
`docs/RELEASE_SCOPE_SUPPLEMENT.json`, `.github/merge-gates.json` and the plan
classifier `skills/releasing/lib/scope.py`. My ordinary `scripts/release.sh`
path and its scope check are unchanged; the handoff is a separate entry point
and grants no release readiness.

```sh
./scripts/release.sh --verify-handoff /external/handoff.json
./scripts/release.sh --publish-handoff /external/handoff.json
make -f Makefile.gnu test-release-publication   # 58 real-shell controls, fake outward commands
```

An external handoff binds exact main candidate C and an evidence-only
descendant E on its fixed evidence branch. Every implementation, candidate,
corpus, platform, sanitizer, integration and documentation gate must already be
attested against C; every other current issue/PR must be closed; only the exact,
still-open release root may remain, with its candidate/evidence marker and
reviewed body identity. Missing, stale, partial or extra-open-work readiness
refuses before any outward action. Publication revalidates, pushes one explicit
non-force tag refspec with follow-tags disabled, creates the release from pinned
notes, writes an external receipt and never closes the release root. Conflicting
existing tags or releases are never overwritten.
