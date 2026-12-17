# My #1229 terminal-phase diagnosis on current PR #1168 source (sparky, 2026-12-16)

This is a bounded, uninstrumented terminal-phase diagnosis on **current** source
`bc4fae87502780dcfbc771fa2a046b43a1cfe781` (head of `feat/5.1-service-module-integration`, PR #1168).
It runs in a new host-local root on sparky (Linux 7.0.0-1025-nvidia, aarch64, 20 CPUs, gcc 13.3.0).
I change no production source, assertion, corpus, deadline or default. My only addition is
an external `/proc` observer (`observe.py`). It samples the compiler's children every 0.5 ms
and adds no code to the compiler. I run the C seed's existing `NANO_SHADOW_PHASE_TRACE`
phase trace, as in the earlier receipts.

## Guards

| Item | SHA-256 |
|---|---|
| `bin/nanoc_c` (source-built C seed, unchanged across provider builds) | `6e83d39c2b91dff283d125f853778e93d1069cf42bcbcad032277f87f564ec78` |
| `bin/nano_vm` | `6c2cdf4c07f2aadc671557d3ed30a418eeb2da2ac59dfc0c5971cc0796946ec8` |
| `bin/nvm2c` | `684f13fdb0df713ece01afa0ffc59cc34dec7c141721b749413f1691a682360c` |
| `bin/nano_as_capture.so` | `ddd3611b87d28c360a180eacedb7d532901a9582abfde246d930fc2b6e79b702` |
| `src_nano/nanoc_v06.nano` | `fd54ffb26bc27143ab04f38f16a36a78d15270897a04dffa3a8986ed1cdf22af` |
| `src/main.c` | `908c405112604540dec960d9a0d2b5f967c8381cefab4e81549abc17e9292dd1` |
| `src/runtime/shadow_timeout.h` (includes the #1249 late-reap check) | `3c84a327a9fa85838a1b288a8c1c0b31bf4a0b613271389d05344083370c636d` |
| `src/runtime/shadow_observation.h` | `2d8636c7f91e397c041478559b85660c48651e2ccd43a8aa6f9bb742ae67335c` |
| published seed `run2/nanoc_seed` (not archived; 26 MB) | `350edb682561bfa2b32af349f1d9148d38e87a1328de3b2b0c8b159eb93cbefb` |

The checkout was clean (`git status --porcelain` empty) after every step.

## Runs (both with the original 600 s outer limit and the default 10 s shadow deadline; `NANO_SHADOW_TIMEOUT_SECONDS` unset)

1. `run1-missing-providers`: **setup refusal, preserved.** I had built only `bin/nanoc_c`.
   The `compiler_tool_root` shadow requires `bin/nano_vm` and `bin/nvm2c`, and fails with
   2 assertion failures at `nanoc_v06.nano:598`. The child exits 1 with completed=false and
   parent_timeout=false. The command exits 1 after 75.867 s and publishes no seed. The
   deadline is not involved.
2. `run2-qualified`: after building the two providers (the C seed's hash is unchanged), I run
   the same command once. **It passes.** It exits 0 after 60.370 s, and all 1348 selected
   shadows pass (`dispatch-returned` = 1). The supervisor records reaped=true, exit 0,
   signal 0, completed=true, parent_timeout=false, clock_failure=false and deadline 10. It
   publishes a seed.

## Terminal-phase observations (run2; shadow child pid 29522, parent pid 24927)

| Interval | Duration |
|---|---:|
| parent start to `flush-end` (dispatch, 1348 shadows, report, completion byte, flush) | 4.349 s |
| `flush-end` to first observed zombie (child still `R` in kernel exit) | 210.8 ms |
| zombie to parent reap observed (10 ms WNOHANG poll) | 3.8 ms |
| parent start to reap observed | 4.564 s of 10 s |
| child peak VmHWM | 4 247 860 kB (~4.05 GiB) |

In this run, almost all of the post-flush gap is the child's own exit, while the kernel tears
down its ~4 GiB address space. The parent is sleeping in its poll and sees the zombie within
one poll interval. That matches the reaping order and the #1249 rule that a late reap fails.

## What this does and does not establish

* It does establish that current-source C-seed qualification of `nanoc_v06.nano` completes
  within both unchanged limits on this host, with 5.4 s of shadow-deadline headroom.
* It does establish that, at current source, the post-flush terminal latency is dominated by
  child exit teardown, not parent scheduling or report/flush cost.
* It does **not** establish the cause of the historical refusals (the 140.893 s one at
  checker pin `15e725c2…`, or the 128.888 s one at `63248db641`, where flush-end was at 9.795 s
  and the reap was seen at 10.279 s). Those runs had less than 0.21 s of margin, so a
  teardown of a few hundred ms is enough to push the reap past 10 s. The two cases are
  consistent, but this later pass cannot prove which mechanism acted then.
* It does not cover paired Darwin, the private full-source gate, or #1149/#1116/#976.
* The seed works: `run2/nanoc_seed hello.nano` exits 0, and the program prints `42`
  (`logs/smoke2.*`). My first smoke attempt failed at link time because the
  `bin/nano_aot_runtime.o` provider was missing (`logs/smoke1.err`). I preserve that log.

```sh
python3 -I docs/evidence/issue-1229-terminal-phase-sparky-20261216/read_evidence.py
```
