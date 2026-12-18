# #1139 call-frame metadata fix, ported to current main (2026-12-18)

Base: `vteam/nanolang-work` at `2fd6dc8a4` (main plus #1140). Source of the port:
draft PR #1141 head `f92237c52` (`fix/5.1-call-frame-metadata`). That PR stayed
in draft because the GCC and Apple source-factory ten-second shadow deadlines
fail. Its own six-attempt comparison shows the baseline fails that gate too
(0/3 baseline, 1/3 corrected).

## What changed

- `src/eval.c`
  - The named-call (`eval_evaluated_call`) and first-class (`call_function_at`)
    parameter cleanup loops now free the binding's owned `struct_type_name`.
    That copy is duplicated by `env.c:921` when a parameter shadows a same-name
    record global.
  - The effect-handler parameter scope is now restored through
    `eval_pop_binding_metadata`.
  - Every for-in exit is restored through `eval_pop_binding_metadata`. Main's
    `eval_for_in_pop` freed only the name, so it was removed. The range path on
    main already used the helper.
  - Values, borrowed `type_info` and declaration facts are untouched.
- `tests/support/eval_frame_metadata.h`, `Makefile.gnu`
  - Private test objects (`eval_frame_metadata_test.o`,
    `env_frame_metadata_test.o`) forward `strdup`/`free` to a counting ledger.
    Production objects are unchanged.
- `tests/test_eval.c`: `test_eval_owned_frame_metadata` covers named, indirect,
  local, recursive, string, record, callable, handler, range, array, early,
  break, continue and empty cases. It also covers both borrow kinds, record,
  string and callable return-escape, and static, dynamic, empty and legacy
  List int/string/bool loops. Each case checks the exact allocation count, the
  release count, the value, the restored `symbol_count`, and that the caller's
  `shared` metadata pointer is never freed.

## Adaptation versus PR #1141

Since #1141 branched, main's `create_struct` strdups `struct_name` (no packed
names), and `release_struct_carrier_names` no longer exists. The ledger counts
every `FrameMetadataOwner` strdup in `env.c`, so I attributed each allocation by
call site, using return addresses resolved with addr2line:

- `metadata_record`: 3 allocations per call.
  - 1 binding metadata copy from `env_define_var_with_type_info`
    (`env.c:921`). It is released.
  - 2 carrier names from `create_struct` (`env.c:1413`): the returned carrier,
    which the test releases through the ledger, and one intermediate record
    carrier that is retained. That retention is the separate #1116 carrier
    finding. The test pins it at exactly 16 names over 16 calls and does not
    count it as call-frame metadata.
- `metadata_return_record`: 2 allocations (binding metadata plus the escaped
  carrier copy). Both are released.

## Results

| Control | Result |
| --- | --- |
| `make -f Makefile.gnu test-eval` (O3, -Werror) | all eval tests pass; **0 unreleased activation metadata** ([log](test-eval-fixed.txt)) |
| same test, `src/eval.c` reverted to `2fd6dc8a4` | refused: `metadata_named: 16 allocations, 0 releases` ([log](test-eval-eval-c-reverted.txt)) |
| ASan/UBSan O1 `test-eval`, `ASAN_OPTIONS=detect_leaks=0` | all pass, no UBSan reports, 0 unreleased metadata ([log](asan-ubsan-detect-leaks-0.txt)) |
| ASan/UBSan with LSan, fixed | stops at pre-existing `eval_match_miss_is_terminal` exit: 18553 B / 787 allocations ([summary](lsan-asan-eval-summary.txt)) |
| ASan/UBSan with LSan, baseline `2fd6dc8a4` | same stop: 19247 B / 952 allocations ([summary](lsan-asan-base-summary.txt)) |
| `make -f Makefile.gnu check-fast` | OK |

The LeakSanitizer stop at the terminal match-miss path is the original
evaluator sanitizer contract tracked by #1149. It is not introduced here. The
fix reduces it by 694 B / 165 allocations.

Sanitizer builds ran in a separate copy of the tree, with complete
`CFLAGS`/`LDFLAGS` on the make command line. The log contains 130
`-fsanitize` compile lines.

## Not claimed

- That record carriers are reclaimed (#1116).
- That this explains first-class callable retention (#1140).
- That it explains the historical supervision or deadline failures.
- Full original source/platform acceptance or 5.1 acceptance.
- Darwin was not run in this session.
