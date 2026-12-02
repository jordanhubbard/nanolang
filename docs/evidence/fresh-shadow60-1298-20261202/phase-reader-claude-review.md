**Verdict:** I found no blocker where the reader accepts a bad archive inside its stated scope. The pins, archive digest and CRC check, run.py-to-workflow equality, source hashes against Git, phase re-parse and interval recomputation all do what they claim. The counts are consistent: 6264 − 5 host − 11 images − 1 `run.py` = 6247. I only read the code you supplied and did not run it.

There is one claim/check mismatch you must fix before citing the output, and one provenance gap I'd fix next. The rest is hardening.

## Fix before citing

**1. The printed summary does not come from this code.**
- The script's `limits` string says "complete archive digests/member CRCs … recorded source guards".
- The observed summary says "every retained member CRC/digest, recorded source guard".
- The two texts differ, so the observed output was produced by another revision of the script.
- "Every retained member … digest" is also an overclaim. Members are checked by archive SHA-256, `testzip` CRC, and specific named members against recorded identities, not by a per-member digest.
- Rerun the current code and record its output.

**2. `seed_sha256` is mislabeled in final-cleanup mode, and that binary has no provenance check.**
- The field is `rooted['bin/nanoc_c']`. In production-phases mode that equals the restored seed.
- In final-cleanup mode it is a different binary (`a0d2…` vs `6e47…`), not the seed.
- The only check on it is `(rooted['bin/nanoc_c']==original_hash)==(mode=='production-phases')`. Any non-seed bytes pass, including something unrelated to the observed sources.
- The final-cleanup timings, including the 0.92 s journal retirement, are attributed to a compiler nothing here links to `observer-sources`.
- `original_hash` is also not asserted equal across the two modes, or pinned to a constant. Each mode is compared only to its own self-reported `original-factory.json`.
- **Fix:** report `compiler_sha256` and `seed_sha256=original_hash` separately, and assert `original_hash` is the same in both modes (ideally pinned). State that the final-cleanup compiler is recorded but not provenance-checked, or tie it to its build inputs.

## Hardening, not blockers

- **Source guard set is self-selected.**
  - The names come from the run's own `identities-*.json`. Only the count (6247) and six required names are pinned.
  - Any file the compiler reads that the run did not list is invisible.
  - Executable bits and symlinks are not checked, since only blob content hashes are compared.
  - Either compare `sources.keys()` to `git ls-tree -r PRODUCT` minus an explicit exclusion rule, or describe the 6247 as "whatever the run recorded".
  - The 5 host identities are neither named nor checked. Pin their keys so the exclusion is explicit.
- **Observer-modified sources are only partly audited (final-cleanup).**
  - `main.c` is accepted by hash pin alone. There is no diff or hunk check, and it is the likely home of the supervisor and phase emitter. The reader trusts the instrumentation by hash only.
  - The observed `value_journal.inc` is not hash-pinned. It is trusted through `audit_clones` plus the equality `clone-proof.json['proof']==proof`.
  - I can't see from the supplied code whether `audit_clones` raises on a bad clone or merely returns a summary. If it only returns a summary, that equality is weak.
  - Pin the observed `value_journal.inc` hash as well.
- **Archive membership is not whitelisted.** The member counts (52 and 61) are only reported, so unexpected extra members are never noticed. Assert the exact name set.
- **Command and environment are only partly checked.**
  - Only `command[:3]` is compared; the output path and any later flags are not.
  - Only two env vars are checked, so other `NANO_*` or cache variables pass. This matters for your "no host-cache claim" disclaimer.
  - `run.py` being pinned to the workflow makes this low risk, but comparing the full argv is cheap.
- **Phase-label rules are loose.**
  - `cleanup-journal-progress` and the other extras are allowed in production-phases mode, which should have no cleanup events.
  - `journal_entries` (1,541,251) is taken from the start event and never reconciled with the progress events.
  - GC events are parsed with `startswith` on lines, while phase events use `find`. Interleaved stderr could make the GC parse miss an event. That fails closed (false refusal), not a false accept.
- **Self-reported provenance is not cross-checked.**
  - `source-artifact.json` and `original-factory.json` are compared to constants in the script, but nothing ties `retained-original-nanoc_c` to the 84 MB artifact's bytes.
  - The pinned `artifacts-api.json` lists only this run's artifacts, so it cannot confirm the seed artifact.
  - You already disclose this in the limits text, so it is acceptable as long as no claim leans on it.

## Checked and fine

- **API and archive pins:** the API JSON pins, artifact size and digest, and the `workflow_run` binding.
- **`GIT_NO_REPLACE_OBJECTS`:** it is set on the `git()` helper.
- **Phase events:** they are re-parsed independently of `phase-readback.json`.
- **Intervals and ordering:** intervals are recomputed from raw monotonic times and monotonic ordering is asserted.
- **Phase ordering for cleanup:** the `required[3:3]` insertion matches the `cleanup` timing definition.
- **Native binaries:** none is executed. The emitter gets only an ELF/x86-64 header check, which is adequate for a not-run artifact.
