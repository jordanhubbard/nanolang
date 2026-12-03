**Verdict:** The exit-time AST retirement is sound as a test-only repair. Four small changes would tighten it, listed at the end. I did not build or run anything, so none of this is runtime acceptance.

## Inspected facts

- **The leak and the child entry**
  - `tests/test_eval.c:1930` parses `program`, and `1932` runs `run_program`.
  - `1948` calls `env_define_function` with `function.body` set to `definition->as.function.body`. That is a borrowed pointer into the AST.
  - `1950` frees the tokens, and `1951` calls `call_function`, which does not return.
  - `1952` is `_exit(91)`, and `_exit` skips both `atexit` handlers and the LSan exit check.
  - `tests/test_eval_match_miss_child.c:7` is a thin wrapper that calls this function.
- **The terminal path**
  - `src/eval.c:344-349` prints the diagnostic, calls `fflush(stderr)`, then `exit(EXIT_FAILURE)`.
  - This is ordinary `exit`, so atexit handlers do run, and an atexit callback is the only hook available.
  - Nothing is lost by freeing at that point, because the failure happens after all evaluation.
- **Other exit handlers**
  - I grepped `src/*.c`, `src/eval/*.c`, `Makefile` and the `tests/*.c` that I searched.
  - The only `atexit` calls are in `src/c_backend.c:1014`, `tests/test_builder_handles.c:170` and `tests/test_eval_tuple_vector_guards.c:31`.
  - `src/c_backend.c:1014` is emitted into generated code, not linked into the child.
  - The two test files are separate binaries. The child includes only `test_eval.c`.
  - So I found no other callback that would touch the AST.
- **`free_ast`**
  - It is at `src/parser.c:6174` and recurses over the node's own fields with a `NULL` check.
  - The AST_PROGRAM case builds `program->as.program.items` at `6152-6162`, and lambda functions are moved into `items` at `6148`.
  - The call-node case frees `checked_signature`. On this unchecked path that pointer should be `NULL`, which I did not confirm.
- **Environment ownership**
  - `src/env.c:1073` and nearby comments say annotations stay borrowed from the AST.
  - The environment is never freed on this path, because `free_environment` (`env.c:1021`) is not called.
  - Freeing the AST therefore cannot cause a double free through the environment.

## Hypotheses, not proven

1. **Handler ordering.** The user's callback runs before LSan's exit check, which would make it LIFO order after LSan's own registration.
2. **Why no other leak is reported.** The baseline reports only the 192-byte root as a direct leak. I infer that the environment, frames and other allocations are still reachable from the live `exit` stack. The same stack exists while the handler runs, so reachability should not change. After the root is freed, any previously "indirect" blocks could surface as new reports. I can't tell without a run.
3. **Names copied out of the tokens.** The comment at `test_eval.c:1949` says the AST has copied the parsed names before `free_tokens`. I did not audit every node type.
4. **GCC versus Clang.** Handler timing could differ between the two, and I did not examine that.

## Answers to the questions

- **Is freeing the graph safe while `call_function` frames still borrow it?** Yes, as long as nothing dereferences it afterwards. Nothing re-enters evaluation after `exit`, and the environment is not freed, so the dangling `function.body` is never touched. The frames only hold stale pointers, and LSan does not follow those into freed chunks.
- **Does any later callback dereference it?** I found none.
- **Does a file-local pointer mask the leak?** Only if it is left set. Taking the pointer and clearing the stored owner before `free_ast`, as proposed, is correct. Marking it `static` and never clearing it would hide the leak by making it reachable.
- **Is there a better pattern?** I don't see a concretely better ownership repair.
  - Freeing before evaluation breaks the borrowed `body`.
  - Freeing only a shell leaks the children.
  - `__lsan_ignore_object` and suppressions are the options you ruled out.
  - A fixture-owner struct holding the program, environment and tokens would add machinery for no additional proof.

## Recommended tightenings

1. **Registration order.** Call `atexit` after `run_program` succeeds and before `call_function`. If registration fails, `_exit(90)`. The `_exit(90)` and `_exit(91)` paths then skip the handler, so those failures cannot produce the marker.
2. **Marker write.** Write the marker with a single `write(STDERR_FILENO, ...)` after `free_ast`, not stdio.
3. **Parent assertion.** Assert that the marker appears after the match diagnostic, for example by comparing the two `strstr` pointers. The 512-byte buffer has plenty of room, since the diagnostic is about 64 bytes. Keep `!truncated` and the other original assertions as they are.
4. **Marker limits.** The marker only proves the callback ran. The proof that `free_ast` is complete is the clean strictSAN LSan result from the corrected run. The marker also won't help if the extra frees expose new indirect leaks, which the gates would have to show.

Your plan to record old and new source hashes, apply one identical overlay to the baseline and both candidates, and update the source verification to name this one fixture overlay is consistent with these findings.
