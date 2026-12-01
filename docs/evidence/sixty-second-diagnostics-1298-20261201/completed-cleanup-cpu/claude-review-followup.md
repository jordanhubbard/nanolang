The limited-diagnostic framing holds up. Three items block publication; the rest are wording fixes. This is a static read only.

## What now checks out
- **Cleanup callsite:** the disassembly shows `ab27c: bl env_clear_variables` directly after `run_shadow_tests_scope`. `compile_file` starts at 0xa92a0 (0xab268 − 0x1fc8), so 0xab27f is `compile_file+0x1fdf`. 0xab27f is the return address 0xab280 minus 1, the usual perf frame convention, so say that in the text.
- **Resource callsites:** the same convention gives 0x73927 and 0x739d3.
  - `+0x47` is the only `free@plt` site that runs for the default (`JOURNAL_FREE`) release kind (`bl free` at 0x73924).
  - `+0xf3` is the `gc_release` call (`bl gc_release` at 0x739d0).
  - Release kinds 2 and 3 go to `free_function_signature` and `eval_hm_free`.
- **Reconciliation:** the leaf percentages in `same-event-reconciliation.json` sum to 100%. The one-sample gap between `malloc_consolidate` and `_int_free_maybe_consolidate` equals the `_int_malloc` weight, so one sample's consolidation came via an allocation.
- **Pid accounting:** the other 1467 samples are `cc1`/`cc`/`sh` and short-lived processes. That corrects my earlier "unaccounted" remark. The child, pid 3364037, forms the denominator.
- **Inline names:** `gc_is_managed` is `gc_hash_contains` inline, and `env_clear_variables` includes `env_journal_clear`. The text can say the leaf is the chain walk, not that chains are long.

## Blockers
1. **`review.json` is not a review of the final bundle.** It is my first-turn `--print` output.
   - It predates the reconciliation and contains superseded statements: "1467 unaccounted", "`review.json` is empty", and the unverified ELF.
   - It also carries `session_id`, cost and `credential_expires_at`, which must not be published.
   - Either label it "initial review, superseded" and redact it, or produce a final review keyed to the artifact hashes.
2. **The line numbers 396 and 399 are not bound to the sampled build.**
   - `addr2line` resolves them in `journal-reuse-singlelookup-1298-20261201/.../value_journal.inc`.
   - `main-source-binding.json` binds only `main.c`, from a third tree (`journal-reusable-metadata-1298-20261201`).
   - The earlier `journal_include_unchanged` proof covers the phase-observer run, not this ELF.
   - Add a sha256 for that `value_journal.inc` against faeddf, or label the lines "per DWARF line table, content unbound". The disassembly alone supports the callsite claims.
3. **The `free` figures don't reconcile.** The free-internal leaves total 108 samples: 28+29+19+15+11+6. Only 100 samples have `+0x47` as their direct caller. Likewise, `cfree` inclusive is 71.3% against 66.775% for `+0x47`. Publish where the other roughly 8 samples and 4.5 points enter.
   - Also publish the `+0xf3` subtree sample count. Then show `+0x47`, `+0xf3`, `+0x64` and "other" as a partition of 149.
   - Do not present 100 plus 33 as a partition.

## Wording to retain
- State that the 21 unresolved child events carry weight in the child denominator. Publish their raw period.
- Name 149 as a lower bound, because truncated or absent frames stay unclassified.
- State that there is no stack-unwinding control and that the classification is conditional on the exact `compile_file+0x1fdf` frame.
- Report cleanup as 31.2% of child cycles, 7.2% of all samples, and 25% of child samples. Never describe it as a share of elapsed time.
- Keep the perf run and the phase run (3.146 s of 13.10 s) separate. Don't mix their numbers.
- With n=149, leaf differences of 22.8% vs 18.7% vs 18.2% are not resolvable. Say so.
- Keep the limits that the PMU covers one core type, the build is incremental and not reproducible, and sampling perturbs timing.
- Redact absolute `/home` paths.

## Counts diagnostic
Run it in two separate runs, one for counts and one for timing.

- **Entry metadata only:** release kind, part, field, `count` and `resources_pooled` per entry. Do not dereference aggregate bodies.
- **Public GC counts:** `gc_get_stats()` `num_objects`, `current_usage` and `total_freed` at cleanup start and end. The `num_objects` delta across the retire loop gives the number of zero-refcount destructions without touching any pointer.
- **Hash load:** at or above 2M objects the table is at its 1,048,576-bucket cap. `hash_bucket_count` is private, so infer load from `num_objects`.
- **Hits versus misses:** `gc_is_managed` hashes the address and never dereferences, so it is safe on stale pointers. Read `ref_count` only after a hit.
- **Skip `malloc_usable_size` for now.** Role counts do not need it.

The reader already names the `+0x47` frees as the `JOURNAL_FREE` branch only. The counts won't split that branch by role, which would need body access, so don't claim it.
