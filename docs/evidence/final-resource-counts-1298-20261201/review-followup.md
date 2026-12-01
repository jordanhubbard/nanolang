Actual Claude static review, session `6f58b962-5540-416e-8a16-b13a72c3e48f`. No executed qualification is implied.

I've finished reading and am writing up the review now. The one thing I couldn't settle is thread use. Three files create threads (`vm_ffi.c`, `vmd_server.c`, `nsi_fabric.c`), and I didn't check whether any of them call `gc_*` concurrently.

## Count interpretation: consistent, with limits

- **Totals reconcile.**
  - 1,319,126 string calls = managed hits = `ref_one`, with no null, unmanaged or `ref_zero`.
  - The object delta (2,810,466 → 1,491,340) is exactly 1,319,126.
  - The byte delta is 66,030,137 in both `total_freed` and `current_usage`.
  - Item totals sum to 6,520,141: 4,991,615 owned FREE, 1,319,126 owned STRING, 1,523 owned HASHMAP and 207,877 unowned.
- **The journal phase reclaims no other GC objects.** The delta equals the counted string releases, so the 1,523 hashmap frees reclaimed none. That is evidence for this workload only.
- **It shows nothing about the 1,491,340 survivors or the ref>1 path.** Every journal string is `ref_one`, so the real workload never exercises the retained-reference branch. Those cases must come from synthetic controls.
- **Chain length is unmeasured.** Live objects (2.81M at cleanup start, 1.49M at journal end) exceed the 1,048,576-bucket cap, so the average chain is above 1. The counts say nothing about per-lookup steps.
- **The counted run is not a baseline.** It does three chain scans per freed string (counter, `gc_release` membership, `gc_hash_remove`). The original does two. Timing from it can't be used for any claim.

## The candidate is a supported narrow one

In `gc_release`, `gc_is_managed` → `gc_hash_contains` finds the node, and `gc_hash_remove(ptr)` rescans the same chain at `gc.c:349`. Both scan from the bucket head and return the first match, so a located `GCHashEntry**` link identifies exactly the node that remove would. The window between the lookup and the removal is only the `ref_count` checks, the decrement and the `prev`/`next` list unlink. Those write `GCHeader` fields, not hash entries. No callback, allocation or table mutation occurs in it. Table growth happens only in `gc_hash_add` and shutdown clear.

The candidate would look like this:
- Add a private find helper that returns the link.
- Make `gc_hash_contains` and `gc_is_managed` a thin non-NULL test of it.
- Have `gc_release` keep the link and use it only in the zero-refcount branch, as a private unlink that does the same `free(to_free)`.
- Leave `gc_hash_remove` as is for `gc_shutdown`, where it intentionally runs before `free(current)` after the finalizer.

Constraints that must hold, because they are what makes the change a pure lookup reuse:
1. The link is consumed before `gc_destroy_object`. Removal today precedes the finalizer, so the finalizer already sees the pointer as unmanaged. A link must never live across a finalizer or `gc_struct_free`, which can re-enter `gc_release` or `gc_alloc` and split the table.
2. The `free(to_free)` stays at the same point: after the list unlink and before the stats updates and `gc_destroy_object`. The order of frees stays exact.
3. The early returns keep their order: NULL, then uninitialized or unmanaged with no header deref, then the `ref_count == 0` double-release assert (or wrap under `NDEBUG`), then the decrement. A non-zero result discards the link.
4. `GCHeader`, the `GCHashEntry` layout and the public API stay unchanged. No node is allocated or freed that wasn't before.
5. The single-thread assumption is unchanged, but the link is now a stored pointer that goes stale on any concurrent table change. Confirm that nothing mutates GC state concurrently in the process under test before treating this as safe.

## Controls that are meaningful

- **Collision position.** Force several pointers into one bucket (bucket count is deterministic; pick addresses by `gc_hash_ptr`, or allocate until a chain of at least 4 forms). Release the head, a middle node and the tail in separate trials. Assert the survivors are still found, the chain order is as predicted, `num_objects`/`current_usage`/`total_freed` match, and `gc_is_managed` is false for the released pointer.
- **Pointer-to-pointer correctness.** Release a bucket's only node, so that `hash_table[idx]` itself becomes NULL, and then the head of a longer chain.
- **Retained refs.** Retain to ref 2, release to ref 1 (no unlink, still managed, chain untouched), then release to 0. Run the same sequence interleaved with allocations that split the table, to check no link survives across `gc_hash_add`.
- **Double release and stale.** Release an already-freed pointer, which is stale and unmanaged and must be a no-op. Also release before `gc_init` and after `gc_shutdown`, which must be a no-op without touching the table.
- **Finalizer and destructor order.** Use an opaque object whose finalizer records `gc_is_managed(self)` (must be false, as today), allocates, releases other objects, and frees on a recursive path. Also use a `GC_TYPE_STRUCT` with children, to exercise `gc_struct_free` recursion through `gc_release`. Compare the sequence of frees, finalizer calls and stats against the original on identical input.
- **Allocation and free trace.** Interpose `malloc`/`free` and compare the full sequence against the original binary on one deterministic script. The sequence should be byte-identical, because no allocation or free is added, moved or removed.
- **Differential test.** Run a seeded random alloc/retain/release workload through the original and candidate `gc.c`, comparing `GCStats` and membership after every step. Include shutdown.
- **Existing tests.** `test_gc_registry_growth_failure`, `test_gc_registry_working_set`, `test_gc_allocation_failure` and `test_gc_struct` should pass unchanged.

## Framing for private evaluation

No performance claim. The first scan leaves the chain nodes warm in cache, so the second scan may be much cheaper than its step count suggests. The benefit is unknown until measured against an uncounted original build. Chain-step counts for the real workload are not in the evidence either. The 10 s gate, the original fixtures and `qualification: false` stay as they are. No table redesign, allocator steering or deadline change is involved.
