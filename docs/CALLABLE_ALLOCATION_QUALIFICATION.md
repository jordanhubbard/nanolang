# I qualify scalar callable allocation lifetimes under #1140

I retain my [original Darwin observation and first allocator-header refusal](https://github.com/jordanhubbard/nanolang/tree/3405117b9a9d62fb84db3cb6da03d3a7b4a29d9b/docs/evidence/call-frame-lifetimes-20261109) and my [Linux lifetime fix, sanitizer stacks and original mutation controls](https://github.com/jordanhubbard/nanolang/tree/2fd6dc8a4/docs/evidence/scalar-callable-allocations-linux-20261218) in their original commits. The Darwin report records 649,536/643,840 bytes for clean indirect calls and 725,728/754,816 for metadata-inheriting indirect calls. These were live bytes measured before teardown with fresh evaluator objects and hash-bound cached dependencies.

## I replay the qualification on Linux x86-64

I build my evaluator and all linked providers from source. My test unit is [tests/test_eval_scalar_callable_allocations.c](../tests/test_eval_scalar_callable_allocations.c).

```sh
make -f Makefile.gnu -j2 test-eval test-repl-callable-lifetimes
make -f Makefile.gnu -j2 test-eval-scalar-callable-allocations
obj/test_eval_scalar_callable_allocations 4096 --original-frame

ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
make -f Makefile.gnu -j2 CC=clang OBJ_DIR=obj/1140-sanitized \
  COMPILER_INPUT_ARCHIVE=obj/1140-sanitized/libnano_compiler_inputs.a \
  CFLAGS='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer' \
  LDFLAGS='-lm -fsanitize=address,undefined' \
  test-eval-scalar-callable-allocations

ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
obj/1140-sanitized/test_eval_scalar_callable_allocations 4096 --original-frame
```

On 2026-12-25, GCC 13.3 and glibc 2.39 reported +2,101,248 bytes for the allocator control and returned to baseline. Clang 18.1.3 with ASan reported +2,097,152 bytes and returned to baseline. My first unbuffered glibc variant refused because the observer stayed 656 bytes above baseline. The final diagnostic initializes stdout before sampling, preserves the exact restoration assertion, and flushes before LSan can report.

All 17 default routes measured 0 bytes of growth in both 5,000-call batches on both builds. The focused sanitizer executable exited 0 through teardown. Each route checked returned values and restored symbol counts. The borrowed reduce callback also ran after dispatch, and its caller-owned name and signature survived the batch.

The original interleaved source replay measured 0 bytes in both named and inherited first-class batches. The clean first-class route measured +480 then 0 bytes in the normal build. All eight interleaved sanitizer batches measured 0. The source replay failed LSan at exit with 83 bytes in five allocations from its single setup record under #1116. An earlier version constructed one such record per route and reported 332 bytes in 20 allocations. My strict default replay supplies a host-owned record and frees the original after the environment takes its own copy. I leave LSan enabled in both modes. My unchanged evaluator suite passed 137 checks in the normal build and reached its known terminal match-miss boundary under strict LSan with 9,897 bytes in 386 allocations under [#1149](https://github.com/jordanhubbard/nanolang/issues/1149). The REPL callable suite passed 20 checks.

## I check that the batch detects the intended cleanup failures

I compile private copies of `src/eval.c` with the same GCC evaluator-object command and link each in place of `obj/eval_clock_test.o` in the focused test. Removing the loop that retires fresh builtin callback arguments makes `mapped`, `filtered` and `reduced` retain 1,040,000 bytes in each measured batch. All other routes still meet the bound. Removing both activation-level `struct_type_name` frees makes only `named` and `indirect` retain 160,000 bytes per batch. My initial mutation removed only the host-call free and failed `named` alone. The observed allocator deltas are live-byte measurements.

I checked 115 selected tool, source, object, archive and image files per profile before and after the final focused executable replay. All hashes matched. Selected SHA-256 values follow.

| Input or product | GCC | Clang ASan/UBSan |
| --- | --- | --- |
| Compiler driver | `d32b775cee11c3940d0ae8ca0cac87a0ff7d0506792b036100172134e8c0337c` | `8ef402d453d1ba4902e4ee0f0f847f6cfa01400c95aa43c24e97818b9c0e3f45` |
| Evaluator object | `a4b461807fc724e2ea5affb21f71d9c33296f0ce0b0e831d148f4d5ec342657e` | `81b5e28ceb7fcabcf2fabcdd9765e7bfd58254d2d0dfbca5fceb565092bc79d6` |
| Environment object | `058d66a28042e3472daa36c9a93e1b8992463af3c5dd77fd9e91e6304d65d7ac` | `095d9693ffa4db0d1288cec610e0e7c434f0c429183c94eb69ee42a12085867e` |
| Compiler-input archive | `ef4b906997e4879d33a779ff77bdac87efbbdbea16219f5fa4ebf83f2ee41c9e` | `5ca139083f63cd0a997efc54271b219560afde425d935cf21fa992d363c9d1b1` |
| Focused executable | `e3debfbfbdcd6d8c845cc32b28832413170ef74615e0fda345d161317fffa550` | `7bf4c1caf9374cd8d9f88f45cdcacdf748e02c5afe8f07d07db8c02fd059328e` |

## I retain the C-seed emitter deadline refusal

I built `bin/nanoc_c` with `make -f Makefile.gnu -j2 bin/nanoc_c`, then ran:

```sh
env -u NANO_SHADOW_TIMEOUT_SECONDS -u NANO_SHADOW_TRACE -u NANO_LLM_SHADOW_JSON \
  timeout 300 bin/nanoc_c tests/selfhost_shadow_emitter.nano \
  -o .test_output/1140/shadow_emitter
```

The Linux setup exited 1 with `I stopped shadow execution after 10 seconds.` My before and after SHA-256 values matched for the [source](../tests/selfhost_shadow_emitter.nano) (`0540dbbddf2c22f444be65cd50140932e3b71ffbc0b212bb8eb0fc9aa3435f62`) and the C seed (`bd198c9a67e9e13e9ac2f41619aedc974ba669c4071e3c7256a7c6d8b1656f10`). The worker also ran `check-fast` during this observation. I preserve the deadline refusal under [#1298](https://github.com/jordanhubbard/nanolang/issues/1298).

I run fresh Darwin ARM64 providers and the original evaluator suite in [Scalar callable allocation qualification](../.github/workflows/scalar-callable-qualification.yml). Complete original compiler-source and platform qualification remains open under [#1140](https://github.com/jordanhubbard/nanolang/issues/1140).

## I retire consumed record temporaries under #1116

I retain my [Darwin source, allocator controls and complete shadow reports](https://github.com/jordanhubbard/nanolang/tree/7a709ee6b6c49d3e0680efd7077164072b96a380/docs/evidence/interpreter-record-carriers-20261108) with their installed C-seed hashes. The first probe refused private extern access. The successful print-only run has no retained measurements. The corrected four-shadow run measured +32 and +1,205,728 live bytes. The six-shadow run measured +32 for scalar calls and +1,205,264 and +1,222,992 for two record-local batches. These samples precede teardown. I retain the [construction and binding-copy measurements](https://github.com/jordanhubbard/nanolang/pull/1137) and [rejected source optimization](https://github.com/jordanhubbard/nanolang/pull/1138). This change uses the existing constructor, binding copy and deallocator.

I release an evaluator-owned record after a binding or a spread has copied it. I preserve borrowed reads and pass selected fields on before releasing their owned receiver. Direct STRING field literals release their construction reference after the record copies the string.

On Linux x86-64 with Clang 18.1.3 ASan/UBSan, my original source-owned setup reproduced the 83-byte, five-allocation leak at `147fb0f681d4`. With temporary ownership propagated, the same setup completes eight 5,000-call batches at zero live-byte growth and exits cleanly with LSan enabled. In a separate replay, the allocator registers +2,097,152 bytes for the control allocation and returns to baseline on free.

| Route | Baseline live-byte delta per 5,000 calls | Candidate live-byte delta per 5,000 calls |
| --- | ---: | ---: |
| Read a nested field from a temporary | +1,620,000 | 0 |
| Select a fresh or borrowed record field | +607,500 | 0 |
| Receive and release a nested record in C | +310,000 | 0 |
| Bind a local record and return an integer | +2,055,000 | +790,000 |

I repeat each batch twice. The first three candidate routes pass strict teardown. The fourth is a separate diagnostic and still retains binding copies. I also measure 192 bytes in four allocations when nested values are left in two top-level binding copies at teardown. Both remaining cases belong to [#1116](https://github.com/jordanhubbard/nanolang/issues/1116). My complete evaluator suite passes normally and with ASan/UBSan when LSan is disabled. With LSan enabled the terminal match-miss control still stops the suite after reporting 7,671 bytes in 281 allocations under [#1149](https://github.com/jordanhubbard/nanolang/issues/1149).

`make -f Makefile.gnu test-eval-scalar-callable-allocations` runs my default routes, original source setup and focused record replay. The instrumented build command above runs the same target with leak detection enabled. My exact frame metadata test still counts 48 allocations across 16 calls on its record route, and it now requires all 48 releases.

My C seed publishes the focused source with all four shadows passing at the default deadline. I verify and execute the corresponding NanoVirt product in NanoVM. The original record-array and typed-list targets pass across the C-seed, interpreter, VM and native routes they select.

I replay the original source-emitter command above with a freshly built C seed (`818cb70760441da819251bf01dd0f8b25c27263f43d096774218ee4f2b34f77b`). It exits 1 after 143.001 seconds overall and reports `I stopped shadow execution after 10 seconds.` Both source and provider hashes agree before and after the run. The result leaves [#1298](https://github.com/jordanhubbard/nanolang/issues/1298), paired platform and complete fresh stage qualification open.

## I release fresh callable arguments in computed and call-returned routes under #1140

In `src/eval.c`, computed calls (`node->as.call.func_expr`), module-qualified calls (`AST_MODULE_QUALIFIED_CALL`), ordinary call arguments, and `AST_RETURN` sites now track owned callable results through `eval_expression_with_ownership` (including `builtin_at` and `AST_TUPLE_INDEX`). Computed and module-qualified calls discard any owned callable argument after `call_function_at` deep-copies parameters (and on early return or missing target), while borrowed bindings remain untouched. Ordinary calls and returns adopt owned call-returned callables in addition to fresh function identifiers.

Before the fix on Linux x86-64 (GCC 13.3, glibc 2.39, 5,000 calls per batch):
- `computed` (`((pick_apply) add_one x)`): `+1,078,832` / `+1,078,816` bytes
- `computed_returned` (`((pick_apply) (pick) x)`): `+1,079,600` / `+1,078,896` bytes
- `computed_borrowed` (reusing a local `keep` binding after `((pick_apply) keep x)`): `+0` / `+0` bytes
- `passed_returned` (`(apply (pick) x)`): `+1,040,000` / `+1,040,000` bytes
- `returned_call` (`fn relay() -> fn(int) -> int { return (pick) }`): `+1,040,000` / `+1,040,000` bytes

After the fix, all 22 default routes in `tests/test_eval_scalar_callable_allocations.c` report `+0` / `+0` bytes in both GCC 13.3 and Clang 18.1.3 ASan/UBSan+LSan builds, and the default, `--original-frame`, and `--record-temporaries` sanitizer replays each exit 0 through strict LSan teardown. `test-eval` and `test-repl-callable-lifetimes` (20/20) pass.

Replaying the unchanged C-seed shadow-emitter gate (`tests/selfhost_shadow_emitter.nano`, SHA-256 `0540dbbddf2c22f444be65cd50140932e3b71ffbc0b212bb8eb0fc9aa3435f62`) with freshly built `bin/nanoc_c` (`dcba37d821233329246ee813e98f1e92df922b72f3d9e5d52e2848be1db235f0`) at the default 10-second shadow deadline exits 0 and produces a working native emitter binary. Selected SHA-256 identities:
- GCC evaluator object (`obj/eval_clock_test.o`): `9d55774f2465f330fcf9502f0689d64b41a4de8740ea8f4c33c4c12ce79d78bf`
- GCC focused executable (`obj/test_eval_scalar_callable_allocations`): `746a3e6571ad0f5899426847bfe77c0acb273a81f355649510d6b84647856f9a`
- Clang ASan/UBSan evaluator object (`obj/1140-sanitized/eval_clock_test.o`): `1d089fb8dbdc90ce94ca3d325c83e2659e8b5e3311c13bfa4708562c746e4055`
- Clang ASan/UBSan focused executable (`obj/1140-sanitized/test_eval_scalar_callable_allocations`): `eca08616c2500da065e0dd3a1d4441f5ec5f569d533f0ddc8a29408323d55329`

Fresh Darwin ARM64 qualification remains queued in `.github/workflows/scalar-callable-qualification.yml`.
