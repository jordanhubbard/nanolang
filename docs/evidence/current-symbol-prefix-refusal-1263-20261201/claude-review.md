**Verdict:** the proposal fits the code. It is a plausible fix for the case, but I can't call it the root cause. I have not read the refusal text in the baseline `result.json` or any node trace.

**Mechanism (`nvm2c.c:2507-2580`, `nvm2c_shape.c:280-284, 486-503, 554-569`)**
- For a statically STR or INT key or value, the code now calls `shape_equal(child(map), key.shape)`. That unifies the producer's own shape with the map's exact STRING/INT child. When `map_plan` is set, `private_map_shape` already pins that child exactly.
- If global convergence later widens the producer (a record field) to OPTIONAL, unification fails, or the producer is frozen at STRING. That would match the STRING↔OPTIONAL refusal.
- With `nvm_shape_checked_payload`, `flow_one` seeds the pair as `exact=1`. It unwraps one OPTIONAL at the conversion root (lines 491-494) and re-evaluates on every pass. The producer stays free to widen, and the map child stays exact.
- Because the pair is exact, the non-exact widening branch (554-569) is not taken. That branch is where the "cannot widen an exactly constrained" message comes from. The new flow therefore cannot raise that error.

**Risks**
1. **Refusal turned into silent acceptance (main risk).** Emission at `nvm2c.c:5805-5830` keys off the sim `key_kind`, not the shape.
   - For STR or INT it emits `s[k]` or `t[k]` with no tag guard.
   - Only VALUE gets `nvalue_require_string/int` and the `nmap_key_kind` check.
   - If the producer's shape becomes OPTIONAL while the sim slot is still STR or INT, the check moves to whatever extracted `s[k]` earlier. If that site has no guard, an absent or other-tagged field is read as a string or int where previously a shape refusal occurred.
   - The proposal changes only the shape graph. It does not add the runtime guard. For static kinds, verify that the extraction site guards, or have the HM op force the VALUE path.
2. **Loss of inference.** Today, `shape_equal` against the map child forces an otherwise-UNKNOWN producer to STRING or INT. `flow_one` returns early on UNKNOWN (line 493), and a fresh variable doesn't bind the producer.
   - A producer constrained only by the map use can stay UNKNOWN.
   - That would give new "unresolved" refusals, or different output elsewhere.
3. **"At most one optional" is only partly enforced.**
   - `flow_one` unwraps one OPTIONAL, then applies the record-variant and provenance unwraps (495-502). Those only apply when the target is RECORD, ARRAY or MAP. A STRING or INT target is therefore safe.
   - A nested OPTIONAL still has to fail afterwards. Test this explicitly.
4. **Cost.** The proposal adds up to 2-3 conversions per HM op on an 814 KB module. Each is re-flowed per pass with `final=0` and then `final=1`. The 9 s diagnostic run is the baseline to compare.
5. **GET result.** `shape_equal(child 0 of the pushed VALUE, map child 1)` stays exact. Check that the GET result still unifies correctly after the producer widens.

**Positive controls**
- A `global<string,int>` `map_set` with key `(at symbols index).name`, where another constructor or return path forces that record field to OPTIONAL. Cover SET, GET, HAS and DELETE.
- The same pair with an INT key (`.id`), and with STRING and INT values.
- Each case must translate, compile and run with output equal to the VM.
- The existing nested `STR/INT/VALUE` map fixtures must produce **byte-identical** C. Compare translations of already-accepted corpora before and after the change.

**Negative controls**
- A STRING key into an INT-keyed map, and the reverse, must still give "conflicting hashmap key representations".
- A wrong-kind value must still refuse.
- An OPTIONAL-of-OPTIONAL field must still refuse.
- A `map_plan` run with a non-STRING key or a value tag other than INT/STRING must still be refused by `private_map_shape`.
- A producer that is OPTIONAL and absent at runtime must trap the same way the VM does. It must not pass a garbage pointer or int into `nmap_*`. This is the decisive control for risk 1.
- A producer that stays UNKNOWN must produce the same refusal, or an explicit refusal, not a silently different one.

**Before treating this as the cause**
Take the node IDs from the `result.json` refusal ("nodes %u/%u (conversion %u/%u)", `nvm2c_shape.c:559`) and the debug conversion dump near `nvm2c.c:5776`. Confirm the failing conversion or unify originates at the HM_SET key `shape_equal` at `nvm2c.c:~2560`. Without that, this is a hypothesis.