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
3. I update changed user-facing prose and version metadata as ordinary release
   work. I use [`documentation/`](documentation/SKILL.md) and
   [`presentation/`](presentation/SKILL.md) for authoring. Timestamp freshness,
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
   - The script runs that gate with the deadlines of CI's "Run test suite"
     step: `BOOTSTRAP_NANOISA_TIMEOUT=5400`, `NANO_SHADOW_TIMEOUT_SECONDS=120`,
     `NANO_VM_EXAMPLE_SHADOW_TIMEOUT_SECONDS=60`, `TEST_TIMEOUT=3600` and
     `CMD_TIMEOUT=1800`, each overridable from the environment. With the Makefile
     defaults, bootstrap Stage 1 (over 30 minutes on a 4-core host) and the
     10-second shadow deadline fail a release that CI passes.
   - The script waits for the release PR's checks to register before it
     watches them: every context the `main` rulesets and branch protection
     require, or at least one check when none is required. It waits up to
     `RELEASE_CHECKS_WAIT_SECONDS` (default 1800) and names any required check
     still missing. If it stops there, I finish the merge, tag and release by
     hand from the same release PR.
   - After the tag lands I package it with
     `scripts/package_release.sh X.Y.Z OUTDIR` from a clean checkout of the
     tag. It refuses any commit but `vX.Y.Z` and any drift between
     `src/version.h`, `package.json` and the newest `CHANGELOG.md` heading,
     writes the source archive, the `make install` binary archive and
     `SHA256SUMS`, and smoke-tests the binary archive from a fresh extraction.
     I attach all three to the GitHub release.
5. I publish the deck to the existing Google destinations only when explicitly
   authorized. A repository release grants no authority to write a personal Drive.

## My ruleset change

I use the exact proposed payload in my inventory for owner review under #1051.
I preserve unrelated repository protections. The 5.1 branch also updates its
merge-context declaration and final publication controller. I do not import
that branch's unqualified compiler changes into main to land this policy.
