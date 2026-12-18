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
   - Every required platform in `vteam.project.json` (linux-amd64,
     macos-arm64, windows-arm64 for 5.2.0) must pass the
     `release-platform-matrix.yml` legs at the candidate commit, and its
     promotion gate job must pass. `scripts/release_platform_gate.py` refuses
     partial-platform promotion (#1684). [`docs/PLATFORMS.md`](../../docs/PLATFORMS.md)
     shows the current state.
   - The pinned literate-ai 1.5.2 cycle (`litai-sdlc.yml`, or `make litai-sdlc`
     locally) must produce a passing receipt on every required platform, and
     `scripts/litai_sdlc.py verify --require-platforms` must accept the three
     receipts at one commit (#1687). The authority stage requires
     `src/version.h` and `litai/literate.project.json` to carry the same version.
3. I update changed user-facing prose and version metadata as ordinary release
   work. I use [`documentation/`](documentation/SKILL.md) and
   [`presentation/`](presentation/SKILL.md) for authoring. I keep
   `make docs-site-check` (`mkdocs build --strict` of `docs/`) and
   `make userguide-html` clean. Timestamp freshness,
   link checking, API generation, slide counts and separate documentation review
   attestations no longer block publication.
4. I publish through `scripts/release.sh` only after the remaining acceptance
   requirements pass. I preserve authentication, exact candidate identity,
   non-force updates, existing-tag collision refusal and recovery checks.
   - My local release test gate is `make test-quick`, the suite CI runs on
     every PR; `scripts/release.sh` runs it by default (#1380). The full
     `make test` exceeds four hours and is not CI-qualified (#1378), so it is
     not a release gate until that issue closes. I opt into it with
     `RELEASE_TEST_TARGET=test`. On failure the script prints the last 40
     lines of the gate's output.
   - The script waits for the release PR's checks to register before it
     watches them: every context the `main` rulesets and branch protection
     require, or at least one check when none is required. It waits up to
     `RELEASE_CHECKS_WAIT_SECONDS` (default 1800) and names any required check
     still missing. If it stops there, I finish the merge, tag and release by
     hand from the same release PR.
5. I publish the deck to the existing Google destinations only when explicitly
   authorized. A repository release grants no authority to write a personal Drive.

## My ruleset change

I use the exact proposed payload in my inventory for owner review under #1051.
I preserve unrelated repository protections. The 5.1 branch also updates its
merge-context declaration and final publication controller. I do not import
that branch's unqualified compiler changes into main to land this policy.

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
