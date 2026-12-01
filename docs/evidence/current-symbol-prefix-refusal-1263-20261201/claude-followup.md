**Verdict:** the key-only candidate is a credible minimal fix for this one refusal, and the evidence supports that much. It does not support integration, and none of the "does not show" items below were run.

**What the evidence supports**
- The patch is one hunk in `nvm2c.c`. It drops the `key.kind == VALUE || UNK` condition, so every HM key gets a fresh `nvm_shape_checked_payload` view. `candidate-result.json` records `key_only_inverse_equal: true`.
- The original module (814,560 bytes) went from refused in 9 s to translated in 15.43 s, producing 11.4 MB of C. Both runs are well inside the 60 s diagnostic limit and the original 600 s translation limit. The extra roughly 6 s is the cost to track for the HM-wide change.
- `graph-control.c` plus its SAN stdout is a good minimal shape control:

  | Case | Result |
  |---|---|
  | Direct unify | "aggregate storage string to optional at nodes 7/10" |
  | Checked | accepted, with the key staying STRING and the field widened to OPTIONAL |
  | Int into the string-keyed use | refused, "int to string" |
  | Nested optional | refused, "optional to string" |

  The direct-unify message matches the refusal class. It does not prove the real trace goes through this site; node IDs 7/10 are synthetic.
- In the emitted function (`focused-emitted-prefix.c:2017-2026`), the guard path is real:
  - The key is built as `nmap_key_kind(m[0]) == 5 ? …nvalue_require_string(v[1]) : …nvalue_require_int(v[1])`.
  - `nvalue_require_string` aborts unless the tag is 5 (lines 871-874).
  - The field read (line 2022) aborts unless the record kind byte is one of the admitted tags.
- The separate SAN harness is consistent with that: the present and direct-string cases pass, and the absent and wrong-tag cases abort with `SIGABRT` and no sanitizer error. The generated-C hash matches `focused-source-proof.json`, and the three function bodies are verbatim.

**What it does not show**
- **Interpretation.** The emitted key took the VALUE path even though analysis saw a different kind. The old guard condition was therefore already true at emission, for example because emission re-simulates with the final converged kinds. That suggests analysis-time and emission-time kinds can disagree. It makes the hunk's effect harder to reason about and needs an explicit trace.
  - **Unguarded case.** Any site where the kind is still STR or INT at emission, but the producer's shape was widened to OPTIONAL, emits direct `s[k]` or `t[k]` with no tag guard. The focused test cannot reveal that, since it only exercises the VALUE-emission function.
  - **Local marking.** `mark_string_operand` and `mark_origin` (`nvm2c.c:2543-2544`) still run before the checked view. A local marked STR could then hold a producer whose shape is OPTIONAL.
- **Stale comment.** The patch keeps the comment "Emission extracts the exact runtime tag", which is not true for static STR or INT kinds.
- **Scope.** The patch covers keys only. SET values and GET result unification are untouched and have the same potential pattern.
- **Inference.** If the key shape alone constrained an otherwise-UNKNOWN producer, that constraint is now lost. The graph control only covers a producer that gets other conversions.
- **Native build.** Both full-output compiles timed out at 60 s (ordinary and full-wrapper SAN). The 11.4 MB output has not been compiled or run by anything. `native_output_compiled` and `native_output_executed` are false.
- **VM comparison.** None. The abort behaviour for absent or wrong-tag keys has not been compared with the interpreter's.
- **Harness.** Unused-function references were added with `(void)` address references. That does not affect the bodies.
- **Qualification.** `qualification` is false, `candidate_integrated` is false and `runtime_guard_safety_established` is false in `candidate-result.json`. I agree with all three.

**Needed before product integration**
1. A trace tying the original refusal's node IDs to this HM key site. The existing conversion dump gives it.
2. Compare translations of every already-accepted nvm2c fixture before and after the change. Output must be byte-identical, or each diff explained.
3. Add a source-level focused test: a STR-kind and an INT-kind key whose producer widens to OPTIONAL, run under the VM and under native, covering present, absent and wrong-tag. Cover SET, GET, HAS and DELETE. Prove the guard exists wherever the final emission kind is STR or INT, or make HM emission take the VALUE path whenever the producer shape is OPTIONAL.
4. Run a negative corpus: string key into an int map and the reverse, nested optional, same field used as both a string and an int key, and a `map_plan` with a non-STRING key.
5. Decide whether values (SET and GET) need the same treatment, and update the stale comment.
6. Get a complete native compile (ordinary and SAN) of the full 11.4 MB output under longer, explicitly approved limits, plus VM-versus-native comparison. That is separate from this evidence.
7. Record a timing baseline. The 9 s refusal path and the 15.43 s success path are not comparable.