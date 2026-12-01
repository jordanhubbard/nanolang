**Short answer:** this confirms that the sampled run reached final cleanup. It does not measure the completion gap, and it identifies no source repair that is justified. I read the three files plus `main.c` and `env.c` in the current worktree. I executed and edited nothing.

## Corrections to my previous answer
- I withdraw the 9.94s figure. It came from the old keyed-slot candidate, not this faeddf profile. I should not have used it as this run's report time.
- Perf and app clocks are unqualified and must not be aligned. My "before/after report-returned" re-bucketing suggestion assumed they could be.
- I also withdraw any inference that reaching all 1139 bodies means they passed. This profile does not show pass or fail.

## Callsite and source consistency
- **Return-address arithmetic holds.**
  - `compile_file+0x1fdf` at `…6b27f` and ELF `0xab27f` give a bias of `0xbc5da7bc0000`, which is page-aligned.
  - `env_clear_variables+0x33` at `…34803` is plausible against that.
- **The offset in your message disagrees with the JSON.** Your message says `compile_file+0x21df`. The raw stacks and `compile_file_offset` in `final-cleanup-callers.json` say `+0x1fdf`. Correct the prose to `+0x1fdf`, or explain where `0x21df` comes from, before publishing.
- **Source lines match the current worktree.**
  - `main.c:601` is `if (callback_status == 0) env_clear_variables(env);`, directly after `run_shadow_tests_scope` at 598. `main.c:1393` is the `check_interpreted_shadows` call.
  - The DWARF path names the `journal-reusable-metadata` source tree while the binary is under `current-journal-cpu-hardware-faeddf`.
  - I only compared line numbers. Publish a hash tying the sampled ELF (`39dca83e…`) to that source's `main.c`.
- **The frame order is consistent.**
  - `check_interpreted_shadows` is a static function inlined into `compile_file`, so its frame is absent from the raw stacks.
  - The sampled `child_pid` is the forked child, so these stacks are in the child.
- **The caller is a return address.** Confirm that `addr2line -i` was run on `0xab27f`. A return address can sit on the next statement, which is line 602. The result says 601 with discriminator 1, so it is probably fine. An optional static check on `0xab27e` would settle it.
- **The sample arithmetic is correct.**
  - The nine periods sum to 657,322,351, which is 2.7555% of 23,855,311,287.
  - The span from 236766.372852 to 236766.534420 is 0.161568s.
  - The 5+4 split matches: five samples are in static-array release and four are in `journal_retire_entry` → `gc_release` (three `gc_is_managed`, one `_int_free`).

## What the evidence supports
- **Final cleanup ran.** The profiled child reached `main.c:601`, so `run_shadow_tests_scope` returned. Pass or fail is not shown, because line 601 runs either way.
- **Cleanup is inside the deadline window.** It runs after the child arms `alarm(shadow_seconds)` at line 592 and before `dispatch-returned` and the completion write. Its cost counts against the 10s deadline. This follows from the source layout, not from the profile.
- **The 0.16s span is a bound on sampled stacks only.** It is not the cleanup duration, the gap, or a deadline share. Stacks truncated at 8192 bytes and optimized-away frames leave the rest unknown.

## Does it justify a source repair?
No.
- **No magnitude.** The only magnitude is "at least 2.76% of child cycles, non-exhaustive", and the gap is unmeasured, so no change can be shown sufficient.
- **The restrictions bite hard here.**
  - Static-array retirement is the larger share of the nine cleanup stacks (5 of 9).
  - The candidates in the retirement path are skipping or reordering cleanup, a GC bypass, or moving cleanup after completion. All of those are forbidden.
  - Speeding up `gc_release`'s `gc_is_managed` lookup would be a new GC-table change. Four samples cannot justify that.
- **The earlier verdict stands.** The cached-key slot is still not justified, and no other source candidate is.

## Blockers to publishing the limited offline result
1. Fix the `0x21df` versus `0x1fdf` offset discrepancy.
2. Tie the sampled ELF hash to the exact `main.c` bytes, and state which tree the DWARF paths name.
3. Say that the result is conditional on correct unwinding.
4. State the claim as only "sampled final cleanup after `run_shadow_tests_scope`, inside the child's alarm window." Do not state a duration, gap, share of the deadline, pass/fail, or speedup.
5. Remove any 9.94s reference, any perf/app clock alignment, and any "all 1139 passed" wording.

With those fixed, it is publishable as a limited offline observation. The release gate stays failed.

The existing phase observer (`nl_shadow_observe_phase`, with `dispatch-start`, `dispatch-returned` and `completion-written`) would likely give the missing phase timing in the approved one-shot 30s diagnostic. That diagnostic remains unrun without your explicit approval.
