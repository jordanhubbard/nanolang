**Verdict: no concrete pre-dispatch blocker in the diff itself.** One procedural gate remains: the fixed hash must match the committed file. I read the proposal, its review, `tests/test_eval.c`, the child wrapper, the Makefile target and the qualification script. I could not run a shell, so I did not compute any hash and ran nothing.

## Checked against your list

- **Exit-time full AST retirement:** the callback (`tests/test_eval.c:1921-1928`) calls `free_ast(program)` on the whole root, not a shell. It is registered at line 1963, after `run_program` succeeds and after `free_tokens`, and immediately before `call_function`.
  - The `_exit(90)` and `_exit(91)` paths skip it, so they cannot produce the marker.
  - Only the `exit(EXIT_FAILURE)` at `src/eval.c:344-349` runs it.
- **Cleared owner:** the callback copies the pointer, sets `s_unchecked_match_program = NULL`, and only then calls `free_ast`. A leftover global therefore cannot make the root reachable and hide the leak. `if (!program) abort()` also makes a missing owner loud.
- **Post-free marker:** a single `write(STDERR_FILENO, …)` comes after `free_ast`, with a full-length check.
- **Marker ordering check** (`:2015-2019`): the parent asserts that the marker is present and that `retired > diagnostic`. The diagnostic is written before `fflush` and `exit`, and the marker only after, so the order is deterministic.
- **Original assertions retained:** the pipe and `waitpid` handling, `read_ok`, `!truncated`, the exit-status check, the diagnostic `strstr`, and the 512-byte buffer and 256-byte chunk are untouched. The only deletions in the diff are none; it is additions only.
- **Harness:**
  - It pins the original SHA on baseline and the fixed SHA on candidate and disabled, then copies the candidate file over baseline.
  - The subsequence check (`:81-83`) is correct. `iter()` with `any()` consumes through each match, so it enforces an ordered subsequence of every original line.
  - It no longer claims byte identity: `original_tests_unchanged=False` and `other_original_tests_unchanged=True`.
  - The overlay is recorded in `overlay.json`.
- **Workflow:** the path filter now lists `tests/test_eval.c` and `tests/test_eval_match_miss_child.c`.
- **Build wiring:** `Makefile.gnu:1985` lists both files as prerequisites of the child target, so the child rebuilds.
- **Runtime files:** the diff touches no runtime files.

## Pre-dispatch gates

1. **Commit and push first.** `tests/test_eval.c` and the script are uncommitted. The harness asserts `git diff --exit-code HEAD` in all three roles and requires the disabled checkout at `HEAD` to hash to `MATCH_FIXED_SHA`. Dispatch against the commit SHA.
2. **Confirm both hashes locally.** Run `sha256sum tests/test_eval.c` on the committed fixed file (expect `512e0676…`). On the baseline commit `2332535accb` it should give `23932541…`. A mismatch fails at the first assert, which is cheap but wastes a dispatch.

## Minor observations (not blockers)

- `original_assertions_preserved=True` is hardcoded. It is only reached after the subsequence assert passes, so it is accurate, but it is not a computed value.
- The line-90 comparison for `tests/test_eval.c` is tautological, because the copy happens first. The hash pins are what actually protect it.

## Runtime obligations (only hosted runs can show these)

- **Clean strictSAN LSan result:** the marker only proves the callback ran. That `free_ast` is complete shows up as zero direct leaks, and no new indirect ones now that the root is gone.
- **No double free or use-after-free:** `free_ast` must not free anything the environment also owns. `function.body` stays a borrowed pointer, and `name` is borrowed unless `env_define_function` copies it. I did not audit this.
- **Handler ordering:** the callback needs to run before LSan's exit check. That depends on registration order (LIFO), and GCC and Clang may differ.
- **Parent `!truncated` under a failure:** if a leak remains, the LSan report can exceed 512 bytes. That is the original failure mode, retained deliberately.
- **Corrected Clang/GCC normal and strictSAN, plus the original runtime, candidate and platform gates:** these are all still required.
