I read the script statically and did not run it. The chain is sound: script pins the API bytes, the API digests pin the ZIPs, ZIP members bind to Git blobs, and rows bind to the expected counts. But the "source/Git bindings" claim is only as strong as the input sets the workflow chose to record. The blockers below are false-acceptance paths or overclaims. Each is a one-line fix and none needs product execution.

## Blockers

1. **Guard coverage is never asserted.**
   - Each guard value is checked against Git, but nothing requires `guards[role].keys()` to cover `pair['compiled_baseline']` or `pair['candidate']`.
   - A guard set that omits `src/eval.c` passes. Then `before == after` and the Git match say nothing about the file under test.
   - Fix: assert `guards['baseline'].keys() >= compiled.keys()` and `guards['candidate'].keys() >= candidate.keys()`. Also assert that both contain `src/eval.c` and that the two roots differ.
   - The per-role `cwd` comes only from the first command. Assert that all four commands of a role share one `cwd`.

2. **`BASE` is unbound, so `remaining_changes == ['src/eval.c']` only covers the workflow-declared file set.**
   - The script never checks that `BASE` is an ancestor of `HEAD`.
   - It never enumerates `git diff --name-only BASE HEAD`. A change to a header or parser file outside the recorded set would pass.
   - Fix: assert `merge-base --is-ancestor BASE HEAD`. Require every path in the BASE→HEAD diff to be in `OVERLAYS | {src/eval.c}` or in an explicit, justified non-build allowlist (docs and similar).

3. **The eval-io-features evidence is not bound to Git.**
   - `feature['inputs']` is compared only to `feature['after']`, never to `candidate_git`.
   - The script checks only flags, return codes and the `selected` sequence. It does not check which file was compiled or which compiler was used.
   - Fix: require the input hashes to equal the HEAD blobs for `eval_io.c`, `eval.c` and the test. Require the argv to reference those paths. Require the compiler to match the archive's compiler.
   - This check is `-fsyntax-only`, so it cannot support a runtime macro-preservation claim. Open issue #1318 looks related, but I did not verify that.

4. **"I verify retained images" overclaims.**
   - Images get ELF magic, machine 62, and sanitizer symbol presence for the `san` profile. Nothing ties an image to its `.stdout`.
   - Four byte-identical binaries, or a copied one, would pass.
   - Fix at minimum: assert the baseline and candidate images differ within each profile, and check ELF class and endianness (bytes 4 and 5). Better: assert the case-name strings appear in each image. Otherwise reword to "I record image hashes and sanitizer markers."

5. **"Without changing original assertions" is only a CI step conclusion here.**
   - `tests/test_eval_io_features.py` is an overlay that differs between BASE and HEAD, and the reader never inspects that diff.
   - Either diff it against BASE here, or do not claim that assertions were preserved.

## Smaller hardening (cheap)

- `all(...)` over `admission['disks']` is vacuously true for an empty list. Assert it is non-empty.
- Assert the artifact compiler set is exactly `{gcc, clang}`. Two clang artifacts would currently pass.
- Assert that `build['argv'][-1]` matches the retained image path.
- `source_guards`, `members` and `rows` are echoed from asserted values, which is fine. Compute them rather than writing literals where easy.

## Scoped limitations (acceptable if stated)

- The rows in `.stdout` are trusted as output of the retained binary, since nothing is executed. stderr is not examined; sanitizer failures are covered only by the recorded exit code 0.
- Row values other than `adoptions`, `metadata` and `journal_reclaimed` are never compared. Correctness rests on the binary's in-process assertions and exit code. For adopting rows only strict decrease is checked, not magnitude, so "copy counts" really means those two fields.
- The baseline is a hybrid, not the original BASE: it takes HEAD's Makefile, `eval_io.c` and new test, with only `eval.c` old. Call it "compiled baseline" in the report.
- Sanitizer symbol presence does not prove coverage. The compiler, libc and SDK are unbound, as you scoped.
- The trust root is the pinned API hashes inside the script. Workflow definition, run attempt and artifact expiry are not checked.
- Run it as `python -I script.py <repo> <dir>` with the script outside the data directory.

## Checks that hold up

- Blobs are re-hashed with `GIT_NO_REPLACE_OBJECTS`, and missing objects fail closed.
- ZIP digest and size, CRC, unique members, `source-tree.txt` equal to `ls-tree`, and the 19×2 row matrix per label all check out, as do the command shapes, the baseline-vs-candidate controls and the recomputed `comparison.json`.
- The 304-row count is consistent with 38 rows × 4 labels × 2 archives.
