Actual Claude static review, session `3724977d-524f-400e-892e-a2fde01841a1`. No executed qualification is implied.

I found no blocker in the candidate. I read all six files, plus `gc_struct.c`, the `Makefile.gnu` flags and a grep of `gc_is_managed` users. I ran nothing and edited nothing.

## Candidate semantics

- **Equivalence to the original:** `gc_release` now computes `link` only if `gc_state.initialized`. Otherwise `link` is NULL, so an uninitialized or unmanaged pointer returns before any header dereference. That matches the old `gc_is_managed` guard.
- **Double release:** the assert and refcount decrement come before the link is consumed, same as before.
- **Link lifetime:** `*link = entry->next; free(entry);` sits exactly where `gc_hash_remove(ptr)` was. The list unlink comes before it, and stats and `gc_destroy_object` come after.
- **No dangling link:** after the free, `link` and `entry` are never touched again.
  - Finalizers and `gc_struct_free` can re-enter `gc_alloc`, which can call `gc_hash_prepare_insert` and move entries between buckets. They only run after the link is gone.
  - Nested releases do their own fresh lookup.
- **Allocation and free order:** the free is still of the same `GCHashEntry` at the same point, so allocation and free order are unchanged. `gc_hash_remove` is untouched, so `gc_shutdown` visibility and order are unchanged.
- **Unchanged surface:** the diff adds no `GCHeader` or API change, no change to hash geometry, and nothing in the allocator or payload.

## Provenance gaps to close before reading the emitter result

1. **Candidate source is not tied to the diff.** `control-candidate` builds from `normal/source/src/runtime/gc.c`. `run-stage.py` hash-checks that file against `source-base.json`. The `candidate-gc.c` I reviewed and `candidate.diff` are not checked against it. I could not run `cmp` or a hash here. Please confirm `candidate-gc.c` equals the lane's `gc.c` and that applying `candidate.diff` to `original-gc.c` produces it.
2. **Baseline is unverified.** `original-gc.c` is outside `inputs()`, so nothing proves it equals the base-head blob of `src/runtime/gc.c`. Check that blob hash.
3. **Inputs and binaries aren't recorded.** `lookup-differential.json` should also record the sha256 of `original-gc.c`, `control.c`, `control.mk`, `run-stage.py` and the two control binaries.
4. **Baseline passes the controls.** `run-stage.py` runs `control-baseline` as well as the candidate, which shows the controls aren't candidate-specific. Keep it.

## Control quality

- **Collision removal:** `collisions()` removes the real head, middle and tail of a bucket with three or more entries, with retained refs, stale and uninitialized releases, and a singleton bucket.
  - It finds the collision by probing the bucket table, so which allocation hits it depends on ASLR. With ≤0.5 load and up to 4096 allocations, `assert(found)` failing is vanishingly unlikely. I'd note it as a theoretical flake.
  - The middle selection is exact only because the search stops at the first chain of at least three. That holds.
- **Finalizer growth:** `finalizer_growth` forces a rehash (512 allocations from 32 buckets) during a root finalizer, with a nested release of another owner. This is the case that would break an implementation holding the link across the finalizer.
- **Trace mode skips collisions:** `collisions()` runs only when `argc == 1`. The byte-identical differential therefore covers `state_model` and `finalizer_growth`, with only incidental collision removals. That is fine, because the forced collision cases run separately against both builds.
- **Trace determinism:** the trace prints ordinals, sizes and stats, never addresses, so it compares byte-for-byte across ASLR. The `live` table is cleared on free, so reused addresses are handled. The final `live[]==NULL` leak check is vacuous in non-trace runs. In trace runs it covers hash entries and headers.
- **Trace hook is fragile, not wrong here:** `trace_free` asserts on any pointer it didn't allocate. `gc_destroy_object` frees `arr->data`, which `dyn_array.c` allocates outside the hook. The traced phases only use OPAQUE and STRING objects, so it isn't hit. Any future ARRAY or STRUCT use in trace mode would abort.
- **Not exercised by `control.c`:** `GC_TYPE_STRUCT` children releasing through `gc_struct_free` while the parent's link is already consumed. The design handles it, and the required unchanged `test_gc_struct` is the coverage for it.
- **Optional hardening, not blockers:**
  - Build the control once with `-fsanitize=address,undefined`. `Makefile.gnu` already defines `SANITIZE_FLAGS` and uses that pattern elsewhere.
  - Run one mutant that consumes the link after the finalizer, to show the controls would catch it. I could not tell whether `finalizer_growth` alone fails on that mutant.
- **Build flags:** the control compiles with `$(CFLAGS)`, which is `-Wall -Wextra -Werror -std=c99 -O3 -fPIC`, plus `-UNDEBUG`. I saw no obvious warning that would fail the build.
- **Include resolution:** `gc.c` includes `"gc.h"`, `"dyn_array.h"` and `"gc_struct.h"`. Those resolve via `-Isrc/runtime` even though `original-gc.c` sits in the temp directory.

## PIC and symbol binding

`gc.c` is built `-fPIC` and ends up in `libnano_session.so`. Under default semantic interposition, the old `gc_release` called `gc_is_managed` through an interposable symbol. The candidate calls a static helper directly, so it no longer honors an interposed `gc_is_managed`.

I found no documented contract for that. The grep shows 28 files calling `gc_is_managed`, but none I could identify as defining a replacement. I would not add a requirement here. `gc_alloc_opaque` and the external wrapper still call the public `gc_is_managed` (lines 473 and 505), and it still goes through `gc_hash_find_link`.

## Concurrency

The candidate adds no new shared state and no new guarantee. It changes the order of reads and writes inside the same unsynchronized critical section the original had. Your reading of the thread-creating files (`vm_ffi.c`, `vmd_server.c`, `nsi_fabric.c` call no `gc_*` directly) is consistent with keeping the serialized, process-owned contract unchanged.

Once items 1–3 hold, a full original emitter result can be interpreted against this candidate. The emitter stage's invocation is right: untraced, default 10s shadow timeout, 300s outer command, with no trace or timeout environment variables.
