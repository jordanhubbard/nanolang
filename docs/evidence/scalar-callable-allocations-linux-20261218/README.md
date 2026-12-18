# #1140: scalar first-class call allocations in the C interpreter (Linux, 2026-12-18)

I measure live allocator bytes across 5,000-call batches of scalar first-class
calls with fresh env/eval objects per route, then fix the two lifetime defects
that the measurement and LeakSanitizer locate.

- Source base: `e649355b058530464836de75f750daeaf198ea34` (branch `vteam/nanolang-work`).
- Host: cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0; ldd (Ubuntu GLIBC 2.39-0ubuntu8.13) 2.39; Linux 7.0.0-1014-aws x86_64.
- Fixture: `tests/test_eval_scalar_callable_allocations.c` (includes the original
  `tests/test_eval.c` harness unchanged); target
  `make -f Makefile.gnu test-eval-scalar-callable-allocations` (in `test-units`).
- Allocator observer: glibc `mallinfo2` `uordblks + hblkhd` (normal build) or
  `__sanitizer_get_current_allocated_bytes` (ASan build). Each run first
  allocates and frees 2 MiB and refuses to continue unless the observer sees it
  (+2,101,248 / +2,097,152 then +0). The first attempt to do this refused: at
  `-O3` the compiler deleted the probe allocation (`probe: +0 then +0`), and a
  2 MiB block is `mmap`ed, so `uordblks` alone missed it. I kept the
  refusals and fixed the probe instead of dropping it.
- Every call's scalar result is checked, and so is the restored symbol count
  after each batch. No record literal is constructed in these calls.

## Unfixed observations (`normal-unfixed.log`, base `src/eval.c`)

| route | per 5,000-call batch | per call |
| --- | ---: | ---: |
| direct named call | 0 | 0 |
| bound (`let f = add_one`, `(f x)`) | 1,040,000 | 208 |
| returned (`(pick)` then call) | 2,080,000 | 416 |
| passed (`(apply add_one x)`) | 1,040,000 | 208 |
| recursive with bound callee | 1,040,000 | 208 |
| escaped / block-local return | 2,080,000 / 1,040,000 | 416 / 208 |
| forwarded parameter return | 2,080,000 | 416 |
| nested `fn() -> fn(int) -> int` | 16,320,000 | 3,264 |

The second batch equals the first in every route, so the bytes are linear
retention and not warm-up. LSan (`asan-unfixed-diagnostic.log`, an earlier
five-route version of this fixture) reports them as *direct* leaks from
`function_signature_from_function`, called from the function-identifier read
in `eval_expression`. These bytes are unreachable, not retained by any cache.

## Lifetime boundaries I fixed (`src/eval.c`)

1. `eval_scoped_block` released STRING bindings on scope exit but never
   VAL_FUNCTION bindings, so every block-local callable lost its name and
   signature. It now releases them. A `return` of that exact binding moves
   ownership to the call boundary, and a non-return block value is copied
   before the binding is released.
2. A function identifier that names a function (not a binding) evaluates to a
   fresh, unowned value. Parameter binding and both return sites
   (`eval_call_impl` and the host `call_function_at`) deep-copied it and dropped
   the original. They now adopt a fresh value, and still copy every borrowed
   value (parameter, local or global binding). Freshness is decided per
   expression (`eval_fresh_function_identifier`); a return's owned value is
   identified by name-pointer identity, saved and restored per call frame.

## Fixed observations

- Normal (`normal-fixed.log`) and ASan/UBSan with LSan **enabled**
  (`asan-fixed.log`, exit 0 through teardown): every route adds 0 bytes in both
  measured batches.
- Identity controls in the same fixture: two `(pick)` results are independent
  allocations with the correct `fn(int) -> int` signature; `(pick_maker)`
  keeps the nested `return_fn_sig`; a caller-owned callable passed to `apply`
  is unchanged afterwards and is released by the caller.
- Mutation controls (`mutant-*.log`): no scope release fails 7 routes; always
  copying arguments fails `passed`; never adopting returns fails 3 routes.
- Original evaluator: `make test-eval` 134/134 normal. Under ASan/UBSan all
  134 pass in both the unfixed and fixed trees, and the leak report at exit
  shrinks from 19,656 B / 972 allocations to 19,247 B / 952. The
  `function_signature_from_function` stacks disappear and no new stack
  appears (`asan-original-eval-*.stacks`; the other differences are line
  shifts). The remaining leaks belong to the separate legacy aggregate/record
  classes under #1116/#1065, so that broad run still exits 1. I did not
  relax LSan to make it pass.
- `make test-repl-callable-lifetimes` 9/9, `make check-fast` OK.

## Scope limits

These are pre-teardown live-byte observations on Linux x86_64. They are not a
Darwin reproduction of the issue's 649,536 / 643,840 and 725,728 / 754,816
figures, an exact allocation count, or a fresh-provider qualification of the
complete compiler/source/platform gates. Builtin callback calls (`map`,
`filter`, `reduce`) that receive a fresh function identifier are outside
this fixture. Record carriers, owned type-metadata cleanup and source
reliability remain separate open requirements.
