**Verdict: I found no concrete source blocker in the four hunks.** The map is semantically equivalent to the vector for the cases you listed. Several properties depend on code I wasn't shown, and execution still has to confirm them.

**Equivalence, by case**
- **Last duplicate:** `begin` inserts in ascending order and `map_set` overwrites, so each name maps to its highest index. That matches the vector's backward scan. The `dup` → 3 and `Dup` → 2 shadows cover it.
- **Index zero:** `tc_global_prefix_last` checks `map_has` before `map_get`, so a stored 0 is not confused with a miss. Missing names return -1. Both are the same as the vector.
- **Inactive prefix:** the `tc_global_prefix_active` guard comes first in both versions. The `count > 4294967295` early return leaves the prefix inactive, as before.
- **Case and exact match:** string-keyed lookup is exact, as the vector's `==` was. This assumes `HashMap<string,…>` compares by content and not by pointer. The `Dup`/`du` shadows test that.
- **Empty-string key:** the `""` → 0 shadow depends on the map accepting `""` as a key. This is the case most likely to differ from the vector.
- **Cleanup:** `clear` runs at both ends of `typecheck_advisory_core` and at the start of `begin`. It resets the active flag, the count and the names, and I see no stale path.
- **Unchanged parts:** `env_lookup` is untouched. Empty-print counts depend only on `target`, which is unchanged. The local-tail scan, alias and live `Symbol` semantics, growth, and the shorter-than-prefix fallback are the same. The shadow assertions behave identically.

**Snapshot lifetime**
- Both versions snapshot names only, so `array_set` renames or aliasing after `begin` leave a stale prefix name. Those scenarios are the same in both versions, so it is a shared risk and not a regression from this delta.
- The vector's alias and growth cases are pinned by the same shadows. The map adds no extra aliasing, because nothing else holds the map handle.

**What the delta does not do**
- It removes the name search inside `tc_global_prefix_last`, and nothing else.
- `env_lookup` still runs its `skipped` print loop, which is O(prefix size − target) per call. The loop is unchanged and still linear, so I infer no asymptotic or deadline gain.
- `begin` may also behave differently, depending on whether `array_push` copies. I can't tell from this source. That too is a runtime question and not a source finding.

**What I couldn't verify from this source (execution items)**
1. **In-place `map_set`:** the candidate calls `(map_set …)` as a statement and discards the result. That is correct only if `map_set` mutates the handle in place. The vector uses functional `set … (array_push …)`. If `map_set` returned a new map, every insert would be lost and every lookup would fail. The shadows would catch this, but I haven't seen the builtin's signature.
2. **Module-level global:** `let mut … : HashMap<string,int> = (map_new)` needs a non-constant global initializer and `HashMap<string,int>` available in this module. This must compile under the stage0/stage1/stage2 bootstrap subset and transpile correctly. The C compiler is the likeliest place for this to fail.
3. **Old map disposal:** `clear` now allocates a fresh map on every call, and `begin` calls it again. Whether the old map is reclaimed, via GC, refcount, or manual free, is not visible. Strict SAN or leak checking should confirm it. Allocations per compile are bounded, but your open issue #1295 suggests HashMap ownership is a known sensitive area.
4. **Key ownership:** `map_set` keys are `(at symbols index).name`. The runtime must either copy the string or keep it alive for the prefix lifetime. This is the same shared assumption as the vector's retained names, except that a map might copy where the vector retains. It is still worth checking under SAN.

**Execution that remains necessary:** the complete shadow run of this file, covering the empty key, duplicates, alias and growth shadows, with both bootstrap stages built from the candidate. After that come strictSAN and leak checks on the map's lifetime, and the paired original and fresh-producer reports for the five routes. The platform and 10-second deadline acceptance stays separate and unclaimed.
