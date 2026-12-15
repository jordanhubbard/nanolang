# #1298: native shadow-emitter setup on current `main` (2026-12-15)

I measure the unchanged C-seed emitter setup command on current `main` and
profile its shadow child. I change no product source, limit, fixture or
assertion. This is diagnosis only; it repairs nothing and accepts no gate.

## Inputs

| Item | Value |
| --- | --- |
| Source | `main` at `4abe3b44` (clean worktree) |
| Build | `make -f Makefile.gnu -j4 bin/nanoc_c` (default `-g -O3 -ftree-vectorize`), 59.7 s |
| `bin/nanoc_c` SHA256 | `88946cfbcd59ccb624d5b05b1f47e9fd14fa0ca55556efddc9d6641b5af39d8d` |
| `tests/selfhost_shadow_emitter.nano` | `0540dbbddf2c22f444be65cd50140932e3b71ffbc0b212bb8eb0fc9aa3435f62` |
| `src/env.c` / `src/main.c` | `dee26362…f746866` / `95fe193e…bfe9` |
| Host | Linux x86_64, 4 vCPU Intel Xeon @ 2.20 GHz |

Product `src/` and `src_nano/` differ from `69c56c6a` (2026-12-08) only by
#1322 (`daa4aafb`), so this is not a new regression on `main`.

## Results

1. **The original gate fails.** `bin/nanoc_c tests/selfhost_shadow_emitter.nano -o …`
   with the default 10-second shadow limit exits 1 twice in a row:
   `I stopped shadow execution after 10 seconds.` (`original10-run1.log`,
   `original10-run2.log`).
2. **Diagnostic 60 s run** (`NANO_SHADOW_TIMEOUT_SECONDS=60`, owner-approved
   diagnostic ceiling) exits 0 in 127.4 s wall. With `NANO_SHADOW_TRACE=1`:
   - the front end runs about 91 s before the first shadow; this time is
     outside the shadow deadline;
   - 1,026 shadows complete with zero failures; their body times sum to
     **27.595 s** (`shadow-trace-60s.jsonl`), 2.8× the 10 s limit.
   - By module: `nanoisa_codegen.nano` 8.64 s, `typecheck.nano` 7.95 s,
     `nanoisa_borrows.nano` 7.02 s, `parser.nano` 2.65 s.
   - Slowest shadows: `tc_validate_layouts` 2.84 s, `nisa_emit_function` 1.34 s,
     `parse_unsafe_block_recursive` 0.95 s, `parse_block_recursive` 0.94 s,
     `nb_owner_array_mutation_fixture` 0.74 s.
3. **gdb sampling profile** of the running shadow child (60 stacks at ~0.2 s
   intervals, `stacks/`):
   - `env_define_var_with_type_info` is on **37/60** stacks (via
     `env_define_var` from `eval_call_impl` argument binding at `eval.c:5037`,
     and from `let` at `eval.c:6040`).
   - **~21/60** are in `create_struct` called at `env.c:717`: every non-borrowed
     record bound to a variable or parameter is deep-copied, including a
     `malloc` + `strdup` of every field name and a fresh string for every
     STRING field, recursively.
   - **~14/60** are at `env.c:773-774`: the string alias refcount check scans
     the *entire* symbol table for every string definition, which is O(symbols)
     per binding and grows with recursion depth.
   - The rest is spread through `eval_expression`, `env_set_var`, symbol lookup
     and allocation.

## Interpretation

The deadline miss is distributed interpreter cost, not one runaway shadow.
Removing both identified costs entirely would still leave roughly 11-12 s on
this host, so no single local repair is enough to pass the unchanged 10 s gate,
and hosted Darwin has previously measured 2-3× slower than local hosts.

Both costs are ownership-bearing:

- the record copy at `env.c:717` is the ordinary copy-on-bind contract
  (caller roots, shared arrays, borrowed parameters);
- the alias scan guards against string use-after-free on reassignment.

Any repair must keep those contracts and pass the full normal and leak-enabled
sanitizer suites. Candidates in order of expected gain and risk:

1. Interned or shared, immutable field-name vectors for `create_struct`
   (removes per-field `strdup`; needs every `field_names` free site audited).
2. An alias index (pointer → count) for STRING symbol values, maintained on
   define, set and pop, replacing the full scan at `env.c:773`.
3. Reuse of the existing return-copy elision work (PR1297) for directly
   returned fresh record literals.

## Gate status on `main`

`make test-native-shadow-emitter` exists in `Makefile.gnu` but is not enrolled
in `test-units`, any CI workflow or the scheduled full suite, so `main` CI does
not exercise this gate. I do not enroll a known-failing gate and I do not raise
the 10 s limit or the 300 s setup budget. #1298 stays open.
