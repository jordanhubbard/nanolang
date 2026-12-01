Actual Claude static review, session `b1dccb61-6f55-44e9-b98e-2f02d84d7616`. No execution claim follows from static review.

# Review of `proposed-public.patch` and the binding file

**Bounded acceptance.** I found no semantic or build blocker in the proposal. I would not publish to draft PR #1297 until the pending local checks finish, and I'd add one local step that is currently missing (item 2 below). This is read-only; I did not apply or run anything.

## Semantics

- **`src/eval.c` hunks.** They are identical to the reviewed candidate diff. The flag is declared before the loop (`:7`). It is set only for a top-level `AST_RETURN` whose value node is `AST_STRUCT_LITERAL`, with a non-null `VAL_STRUCT` result, no control flag and `eval_has_tracked_record` true (`:14-18`). Only the `VAL_STRUCT` copy branch gains `&& !fresh_literal_record` (`:27`). The binding's `src/eval.c` sha256 `604ef187…` matches `source-base.json` and `cseed-image.json`.
- **Observable change to document in the PR text.** Strings in a record returned through the eval_call path now come out gc-managed instead of raw `strdup`. The earlier controls showed `escaped_string_managed` flipping false to true. The public `call_function` path already returned gc strings for directly constructed records, but a host that `free()`s such fields from a nested-call result would notice.
- **Counts change by design.** Each eligible return drops one journal and carrier registration. In the fixture that was 140 fewer.

## The test file (`tests/test_eval_fresh_record_returns.c`)

- **Matches the reviewed control.** It uses the relative includes `"test_eval.c"` and `"../src/eval/carrier_runtime.h"`, the same convention as `test_eval_result_lifetime.c`. The hunk header `@@ -0,0 +1,101 @@` matches the 101 added lines.
- **It closes the gaps I listed.**
  - It asserts `!env_journal_owns` on the exported child, and `!env_owns_shadow_array` on the host array (`:121`).
  - It checks distinct record, text and callable pointers for the child versus the flat escapes (`:122-124`).
  - It checks refcount 1 for the flat text (conditionally, `:130`, `:135`) and unconditionally for the child text (`:138`).
  - It checks the post-close borrowed-array identity, write-through and single host free (`:140-142`).
- **`#1213` carve-out.** The header comment names `#1213`, and the carrier lane blanks only the two field stores (`:102-105`).
- **Remaining weakness.** The final zero-GC assertion is still vacuous (`:148-149`); the printed pre-shutdown survivor counts are the real signal. `!env_journal_owns` is vacuous in carrier mode.

## Build hygiene (`Makefile.gnu`)

- **New object rule.** It adds `carrier_values_frame_metadata_test.o`, built with the same `$(CFLAGS) $(DEPFLAGS)` plus the existing `eval_frame_metadata.h`. The header dependency, order-only `$(OBJ_DIR)` and tab-indented recipes match the sibling rules. The hook applies to the carrier destructor object for this test only.
- **New test target.** It mirrors the sibling `test-eval-*` targets: same prerequisites and filter-out list (plus `eval/carrier_values.o`), run with `@$(OBJ_DIR)/…`, and a separate `test-units:` line. Nothing existing is edited.
- **Hunk header.** `@@ -1882,6 +1882,17 @@` matches 3 context lines before and after plus 11 added lines.
- **Format.** The patch has no `index` or `new file mode` lines. `git apply` handles `--- /dev/null`, but run `git apply --check` first and confirm the new file lands as 100644.

## Items before publishing

1. **Pending local checks.** Wait for stage2-native and the 17/equality/native12 acceptance, so the exact-source CI run is not spent on an unfinished bootstrap.
2. **Run the unrun eval test-units siblings.** The 13-target set does not include these, yet `test-units` runs them:
   - `test-eval-carrier-active-roots` is directly exposed. Its fixture has top-level literal returns (`tests/fixtures/carrier_active_roots.nano:7` returns `RootItem {…}`, `:60` returns `RootBox {…}`). It asserts `middle.live == end.live`, `peak_live <= 32` and zero retired live objects. The candidate should only lower the counts, but it has not been run.
   - Also run `test-eval-string-reference-mode`, `test-eval-legacy-record-lists`, `test-record-list-iteration`, and the other eval and carrier unit tests that reference journal or carrier counts.
3. **Pre-image binding.** The binding records only post-apply hashes. Before applying to the PR #1297 branch, confirm its pre-image `src/eval.c` and `Makefile.gnu` equal faeddf, and that the post-apply sha256 of each file matches the binding (`604ef187…`, `fb2e22fb…`, `ac67e39b…`). If the branch has drifted, the line offsets and the exact-source claim no longer hold.
4. **PR text.**
   - Link #1298 and #1213, with `#1213` stated as open and unfixed.
   - Say that nothing closes a SAN, platform or release gate.
   - Include the representation note.
   - Update `docs/ROADMAP.md` evidence per the repo rules. The patch carries no docs.
5. **Repo hygiene tests.** I did not check `tests/test_make_timeouts.py` or the fast-gate preparation tests against the new target. The new recipe follows the sibling unit-test pattern with no timeout wrapper.

Pushing to the draft PR is outward-facing, so it needs your explicit go-ahead.
