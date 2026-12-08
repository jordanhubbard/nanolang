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
5. I publish the deck to the existing Google destinations only when explicitly
   authorized. A repository release grants no authority to write a personal Drive.

## My merge contexts

I declare eleven proposed productive/native contexts in
`.github/merge-gates.json`. Toolchain construction and sanitizer Stage 1 remain
prerequisites of the sanitizer consumer; they are not extra required statuses.
My existing exporter removes only the named retired statuses, adds the declared
contexts, and preserves unrelated rules and retained producer bindings.

Issue #1051 requires owner approval of the exact settings payload. I prepare it
with `scripts/ci_merge_gate_policy.py --observed-ruleset <snapshot.json>
--payload <proposal.json>`. The exporter never applies settings. The inventory
includes a retirement-only payload that removes nine live contexts and adds
none. Its separate eleven-context proposal includes still-pending 5.1 native
and sanitizer restoration; I do not apply those nine additions in this audit.
The live ruleset remains distinct until approved and applied. #1049 and #1053 still track native and sanitizer blocking restoration.
Missing, failed, skipped, neutral or conditional documentation aliases do not
establish native execution. I do not tag an unfinished release.

## My final publication entry point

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
