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
   `make userguide-check userguide-html` clean. I retired the separate timestamp, link-check,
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
     `RELEASE_CHECKS_WAIT_SECONDS` and names any required check still
     missing. I default to 30 minutes, or 14 hours when the live policy
     requires `Memory Sanitizers`. In that case I require a successful
     verdict from CI before merging. If my wait expires, I resume the
     same release PR and use my required publication path for that version.
   - My patch, minor and major release Make targets allow 24 hours for
     the entire command. I can adjust that deadline with `RELEASE_TIMEOUT`
     in seconds.
5. I publish the deck to the existing Google destinations only when explicitly
   authorized. A repository release grants no authority to write a personal Drive.

## My promoted installer verification

I take the expected SHA-256 and artifact ID from the promoted Hub release or its
recorded promotion receipt. I select the installer for the requested platform
and architecture by artifact ID because the channel can contain duplicate
filenames. I save the download and any rebuild in a scratch directory outside
`$VTEAM_ARTIFACTS_DIR`, which vteam-node uses for automatic publication.

From the directory holding the installer, I set `promoted_sha256` to the digest
from the release and `installer` to the local package filename. I run the same
check on the download and, when required, on the rebuild in its own directory.

```sh
printf '%s  %s\n' "$promoted_sha256" "$installer" | sha256sum --check --strict
```

I record the expected and actual digests and the check result. I stop before
installing a download that fails the check. A rebuild that fails has different
bytes from my promoted installer. I keep rebuilt packages outside the upload
directory even when the digest matches.

## My native version binding (#1043)

I store the version for source generation in `package.json#/version`, a
JSON pointer the framework supports. My release command sets that version and
generates `src/version.h` and the pinned metadata from the same value. To
regenerate the header from the checked-in version, I run:

```sh
python3 scripts/generate_root_package_json.py --version-header src/version.h --litai-pin tools/litai/pin.json
```

My native authority stage and pre-tag check read `NANOLANG_VERSION` from the
header and require both `package.json#/version` and
`litai/literate.project.json#/version` to agree.

I accept the historical `feat/litai-full-conversion` policy's documentation-only
gate (`make release-docs-check`) under the
[approved delivery split](../../docs/RELEASE_DELIVERY_PLAN.md) (#1277). My active
native profile leaves framework publication disabled. For 5.1, I still require
exact-candidate builds, supported-path correctness, ownership and lifetime,
refusal and prior-output behavior, the original tests, corpora and deadlines,
sanitizers, target platforms, integration, reviews and publication authorization
through my [explicit final publication handoff](#my-explicit-final-publication-handoff-1280).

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
(#1718). I schedule the native qualification matrix and ordinary sanitizer
pipeline on every PR to main, including documentation-only PRs. I keep path
filtering for qualification pushes and allow CI to skip long jobs on
documentation-only pushes. I verify that both PR paths report each required
name and that the release PR check wait admits the delayed sanitizer verdict
(#1755). After the owner approves the exact payload, I preserve unrelated
rules and check bindings and read back the applied settings.

I run this read-only audit before release and for every proposed check rename,
matrix edit or ruleset change. I set `candidate_sha` to the commit SHA GitHub
used for the checks under review. I use the last approved payload for live
readback and the intended payload for job names. I confirm that `ci.yml` and
`retirement-qualification.yml` produced their respective checks. Before applying
a change I repeat the name check on a code PR and a documentation-only PR.

I run `make -f Makefile.gnu test-ci-workflow` to compare the proposed contexts
with the names expanded from my workflow matrices. For the owner decision I
record the exact file digest with
`sha256sum docs/release-gates/proposed-ruleset.json` and link the passing hosted
receipts. I use that digest to identify the approved payload at application.

I use a PR to `main` whose entire Files changed list is prose to verify the
documentation-only path. I read the PR head SHA and use it to locate both
`pull_request` workflow runs. I record both run URLs and check the names in
their job lists, including the final `Memory Sanitizers` verdict once its
prerequisites finish. If GitHub runs my workflows on the synthetic merge commit,
I verify that the checkout belongs to the same PR head before using its checks.
I record missing, skipped and failed jobs separately from successful native runs.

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

For v5.1.0 and v5.1.1 my ordinary `scripts/release.sh` entry point checks
live scope against the pinned `docs/RELEASE_DELIVERY_PLAN.json` (SHA-256
`989aa828…251f`) and its supplement. It requires my explicit handoff even
when the ordinary scope check finds zero open items. My patch keeps the
approved 5.1 commitments and gate set and also checks explicit patch scope.

I record the owner-reviewed v5.1.1 deferrals for #1378 and #1383 in
`docs/RELEASE_SCOPE_SUPPLEMENT.json` under #1280. My ordinary gate reads
the committed supplement. My handoff binds the supplement's candidate bytes
through `supplement_sha256`. I defer each issue only while its number, title,
body digest, labels, and v5.2.0 milestone match the review. I count changed
issues and explicit v5.1.1 scope as blockers. I still require exact-candidate
`make test-quick` and `Memory Sanitizers` evidence.

```sh
./scripts/release.sh --verify-handoff /external/handoff.json
./scripts/release.sh --publish-handoff /external/handoff.json
make -f Makefile.gnu test-release-publication
```

An external schema 2 handoff binds exact main candidate C and an evidence-only
descendant E on its fixed evidence branch. Every implementation, candidate,
corpus, platform, sanitizer, integration and documentation gate must already
be attested against C. I require the exact open root (#976 for v5.1.0, #1610
for v5.1.1) and #1280, with exact `number`, `title_sha256` and `body_sha256`
values in the handoff's `root` and `coordination` fields. Their reviewed
bodies must contain one marker each with the same full candidate C and evidence E.

```text
<!-- publication-only: candidate=C evidence=E -->
<!-- publication-coordination: version=v5.1.1 candidate=C evidence=E -->
```

Before recording these markers I independently establish that only the
publication operation remains on those issues. I read both issues and every
page of their comments. For each issue my release-readiness report includes
the claim returned by `issue_review_claim` in `skills/releasing/lib/publication.py`.
I pass the issue's number, title, body, labels and milestone, comments projected
to `id`, `user_id`, `body` and `updated_at`, and the marker prefix
`<!-- publication-only:` or `<!-- publication-coordination:`. This binds the
substantive body and full discussion before I know E. I then retain the review,
record the markers with E, and record the exact live body hashes in the handoff.
A new or edited comment or a change to the reviewed issue requires fresh review.
An open #976 still blocks a v5.1.1 handoff. Any other open current issue or PR
blocks both versions.

I record the landed release PR number in `release_pr` (#1609 for v5.1.1). I
verify its merge commit and require its live merge checks and GitGuardian
check on the identical source tree. I also verify my live required contexts
on C and read the actual CI job's `Run test suite` step for `make test-quick`. A documentation-only
Build and Test alias fails this check.

I dispatch `pre-release-examples.yml` on `main` after the release PR lands.
My `examples` object contains the integer `run_id` and a path/digest
`receipt` reference included in the independent review. I download that
successful run's artifact, match its reviewed bytes, and use the candidate's
examples receipt verifier to check the version, landed commit, run and all legs.
I check all pinned version mirrors when the candidate has a literate-ai version
authority. These are pre-tag checks. I read existing results during the handoff.

I use the [#1360 disposition ledger](../../docs/release-gates/README.md) for
retired context names. Live rules still apply. I require the surviving build,
strict-example regression, sanitizer and eight corpus contexts. My reviewed
`target_platforms` and `integration` gates cover mandatory target-host and
integration acceptance. I require candidate reports for the four original
C-repair gates (`c_repair_linux_bootstrap`, `c_repair_linux_cache`,
`c_repair_darwin_bootstrap`, `c_repair_darwin_cache`). Each cites passing
evidence from the original recipe, with its input identity, assertion set and
deadlines. My receipt from the isolated C-seed emitter diagnostic cannot
substitute for any of those gates. I retain #1298 until the original acceptance
passes.

For v5.1.1 my release-readiness report also claims
`owner-approved-continuation:v5.1.1`, `patch-pr-and-test-quick:v5.1.1`, and
`patch-package-acceptance:v5.1.1`. I cite the owner's scope decision, the
landed #1609 checks, the exact-candidate test-quick and version checks, the
passing hosted examples receipt for every required platform, and the package
and smoke-test receipts. I store my reviewed claims and release notes under
`docs/release-reviews/release-publication-v5.1.1-C/` on the evidence branch.
I link my CI artifacts and record their digests in the review. I include a
one-line record of the reviewed `SHA256SUMS` digest in that report's evidence
and reference it again as `patch_sha256sums` in the handoff. I place the
matching external `SHA256SUMS`, `nanolang-5.1.1-src.tar.gz`, and
`nanolang-5.1.1-linux-x86_64.tar.gz` beside the external handoff file. I check
their bytes before tagging and verify GitHub's uploaded asset digests before
I record publication. Independent reviews establish what passed. My
controller checks their identities and custody.

I run this on Linux x86-64 from a clean checkout of the landed release
candidate. I use a new or empty output directory and retain the command
output and manifest with my package review.

```sh
scripts/package_release.sh --candidate "$(git rev-parse HEAD)" 5.1.1 /external/package
(cd /external/package && sha256sum -c SHA256SUMS)
```

I revalidate, push one non-force tag refspec with follow-tags disabled,
create the release from pinned notes and assets, and write an external
receipt. I keep both issues open through publication. I refuse conflicting
existing tags and releases. If an asset upload leaves a draft, I retain the
refusal receipt and review the draft and its assets before retrying.
