**Short answer:** yes for the narrow questions. The static-field guard and unknown-regression questions are closed for the changed domain. Integration is still open on a few specific gaps.

**1. Existing boundary difference (not introduced)**
- In the 16 dynamic cases, the 6 absent GET/HAS/DELETE cases show VM miss-success against native `SIGABRT`: `key-{1,5}-missing-1-{get,has,delete}` show `same_acceptance: false` in `runtime-result.json`.
- The 2 absent SET cases are refused by both, with VM exit 1 and native `SIGABRT`.
- Baseline and candidate C are byte-identical in every one of the 16 (the script asserts it). This is the pre-existing VM/native key-tag mismatch, so it belongs under #1083 and is neither a regression nor an equivalence claim.
- This is consistent with the source. The VM `HM_GET/HAS/DELETE` (`vm.c:4632, 4701, 4728`) treat a mismatched key as a miss. `HM_SET` traps on a tag mismatch (`:4662`). Native key emission (`nvm2c.c:5809-5811`) aborts through `nvalue_require_*`.

**2. Static-field guard (closed, with one scope limit)**
- The guard lives in AGG_GET emission, not in the HM op. At `nvm2c.c:6547-6560`, a field whose resolved kind is STR or INT aborts unless the record kind byte matches, or the slot is a boxed VALUE with the right `vk` tag; STR also requires non-NULL. The unknown-kind and VALUE-kind paths (`:6524-6533, 6542-6546`) are guarded as well.
- Resolution comes from the final shape (`resolved_shape_kind`, `:6462`). `sim_push_slot` feeds AGG_GET results into the graph with the directed `shape_field_kind` flow (`:1255-1258`) rather than an exact constraint. A widened producer therefore emits through a guarded path, and widening cannot create an unguarded static read from an AGG_GET result.
- Evidence: `nl_usekey` returns 0, 0, `SIGABRT`, `SIGABRT` for direct, boxed, absent and wrong, for both key tags. The two harness compile failures were harness-only and corrected without touching the emitted bodies.
- **Scope limit:** this covers AGG_GET-produced keys. Keys from parameters, globals, calls and array reads that widen are covered only indirectly by the same directed-flow rule.

**3. Unknown regression (closed by construction)**
- The patch changes behavior only for `key.kind` of STR or INT. For VALUE or UNK it is the identity, since those kinds already used the checked view.
- The three unknown probes (byte-equal, accepted by both translators) are consistent with that. They are sanity checks only, and they did not execute any path.

**4. What the evidence does not show**
- **No exercised divergence.** Every small program, including the static-field and unknown probes, translates byte-identically under baseline and candidate. None reaches code the patch changes, because none was refused by baseline. All behavior on previously refused inputs therefore rests on three things:
  - the HM-root trace of the original module;
  - the SAN test of the verbatim emitted prefix functions;
  - the source reading above.
- The full 11.4 MB output has not been compiled or run, and no VM comparison exists for it.
- **Value side untouched.** The patch is key-only. SET values and the GET result keep the direct `shape_equal`, so the same refusal class could recur there.

**5. Remaining work before integration** (no redundant tracing needed)
1. **A divergence reproducer:** a minimal program that baseline refuses and candidate accepts. A STR key field widened to OPTIONAL by another producer, followed by an HM op, would do it. Run it under VM and native for present, boxed, absent and wrong. The present case must pass. Absent and wrong are expected to abort natively; compare against the VM and keep any difference under #1083.
2. **Non-field producers:** repeat the above for a param, a global and an array-read key.
3. **Value side:** either add the same treatment or show it cannot recur, and fix the stale comment about runtime-tag extraction.
4. **Corpus equivalence:** byte-identical C across all already-accepted nvm2c fixtures, with each difference explained. `full_original_corpus` is still false.
5. **Compile and run:** a native build and run of the full output under approved limits, plus timing (the 9 s refusal against the 15.43 s success).