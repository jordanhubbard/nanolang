# Issue #1085 Fresh Failure and Correction Evidence (2026-12-27)

Base integrated commit: `ae417b17905a0e3ada61bbc42da329e0c20cd57a` (PR #1866)
Branch checkpoint: `vteam/nanolang-work-01a274ef-ce4`

This directory retains the fresh pre-fix failure reproduction and corrected fail-stop ASan/UBSan replay for issue #1085 (`src/eval/call_arguments.h`, `src/eval.c`, `tests/test_eval_call_arguments.py`, `tests/test_native_call_argument_order.py`) so any reviewer can independently verify every artifact directly from the repository.

## Contents

- `environment.txt` — host, kernel, commit SHAs, and compiler versions (`clang`, `gcc`, `python3`).
- `build.log` — explicit-flag fail-stop Clang ASan/UBSan build (`-fsanitize=address,undefined -fno-sanitize-recover=all`) of `bin/nanoc_c`, `bin/nano`, `bin/nano_virt`, `bin/nano_vm`, and `obj/eval.o`.
- `sanitizer-symbols.txt` — `nm` verification of `__asan_*` and non-recovering `__ubsan_*_abort` references in `obj/eval.o`, `bin/nano`, and `bin/nanoc_c`.
- `providers.sha256` & `providers-after.log` — SHA-256 digests of built providers before and after test replay (all `OK`).
- `seventeen_args.nano` — exact 17-argument test source (SHA-256 `396402e48156cf503c5832fc6b341adb073c672c3d5e43d106c11b401e1a8474`).
- `seventeen_args.nvm` — NanoVirt-emitted module verified and executed by `bin/nano_vm`.
- `prefixed-asan-failure.log` — fresh pre-fix failure reproduction compiling an isolated copy of `src/eval.c` with the original unbounded 16-slot `Value inline_args[16]` buffer and executing `seventeen_args.nano` under fail-stop Clang ASan/UBSan (`ERROR: AddressSanitizer: stack-buffer-overflow`, `WRITE of size 40` in `eval_call_impl`, exit code 1).
- `seventeen-args-replay.log` — corrected replay of `seventeen_args.nano` across `bin/nano` (exit 0), `bin/nanoc_c` + native binary (exit 0), `bin/nano_virt --emit-nvm` (exit 0), `bin/nano_vm` (exit 0), and deliberate shadow failure (exit 1 with prior output preserved byte-for-byte).
- `test-eval-call-arguments.log` — all 4 methods in `tests.test_eval_call_arguments` passing under fail-stop Clang ASan/UBSan (16/17/64 arities × direct/lexical/computed across interpreter, native, NanoVirt+NanoVM; early handler return; prior-output preservation on shadow failure; standalone carrier inline/heap/denial/negative-size checks).
- `test-native-call-argument-order.log` — all 6 methods in `tests.test_native_call_argument_order` passing under fail-stop Clang ASan/UBSan.
- `carrier-lsan-clang.log` & `carrier-lsan-gcc.log` — standalone carrier allocation, denial, and cleanup checks with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` passing under both Clang and GCC.
- `SHA256SUMS` — SHA-256 manifest of all unpacked evidence files.
- `issue-1085-qualification.tar.gz` & `issue-1085-qualification.tar.gz.sha256` — self-contained archive of the evidence files and manifest.

## Verification

```bash
cd docs/evidence/shadow-call-arguments-20261227
sha256sum -c SHA256SUMS
sha256sum -c issue-1085-qualification.tar.gz.sha256
```

## Pending Release Gates

Full issue #1085 closure remains gated on terminal success of:
- Full bootstrap CI: https://github.com/jordanhubbard/nanolang/actions/runs/52063939591 (`ae417b17905a0e3ada61bbc42da329e0c20cd57a`)
- Release platform matrix (Linux AMD64, Darwin ARM64, Windows ARM64): https://github.com/jordanhubbard/nanolang/actions/runs/52066548689 (`ae417b17905a0e3ada61bbc42da329e0c20cd57a`)
