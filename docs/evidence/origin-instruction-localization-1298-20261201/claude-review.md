# Review of the compact-tag journal index proposal

This is read-only. I read `analyze.py`, the first 1,337 of 1,602 lines of `result.json` (the rest covers other targets), the `objdump-journal_new_handle.stdout` lines around the sampled addresses, and `value_journal.inc:64-175`. I executed nothing.

## What the instruction localization actually shows

- **45 of 54 `journal_new_handle` samples are the initial probe.** All 45 map to `journal_slot` called from line 139. The other 9 are line 160 (rehash reinsertion) and `journal_key`.
- **The disassembly splits the 45 into two different loads.**
  - 15 + 5 samples (offsets `0x2dc`, `0x2e0`, 0.93e9 cycles) sit right after `ldr x0,[x8,x2,lsl#3]` and its `cbz` at `69c98-69ca0`. That is the first `slots[slot]` load, a cache miss on the slot array.
  - 25 samples (offset `0x334`, 1.18e9 cycles) sit at `69cf4`, immediately after `ldr w1,[x5,x1]` and `ldr x3,[x3,#16]`. Those read the entry's type and key from `values[index-1]`, which is the dependent deref the tag would avoid.
- **Skid caveat.** Samples land a few instructions after the stalled load (`analyze.py:53` lists it), so the attribution is to the nearby load, not a certain one.

## Is the design sound?

The design is correct as proposed, with these points to enforce.
- **Encoding.**
  - On 64-bit, `slot_count` is a power of two at most 2^31 under `UINT32_MAX`, and growth happens at `count >= slot_count/2` (`:153`). So `index+1` is at most 2^30 and fits the low 32 bits. An occupied slot is always non-zero, so empty (zero) and `calloc` initialization stay valid.
  - Guard the shift with a compile-time `SIZE_MAX > UINT32_MAX` test. Shifting a 32-bit `size_t` by 32 would be undefined behavior.
- **Same probe sequence, same history.** Compare the tag first, then confirm the exact key through `values[index-1]` on a tag match. Equal pointers have equal tags, so the newest-wins and history behavior stay as is, including when rehash reinserts older entries first (the later equal-key entry overwrites the slot).
- **All slot access is in one file.** Reads are at lines 80, 89, 140 and 163, writes at 160 and 173, and sizing and free at 153-158 and 466. No other source file touches `slots`, and the original storage test reads only `slot_count` (`test_journal_resource_storage.c:80,87`). The decode and encode points are therefore enumerable.
- **The transition is natural.** `slot_count` is updated before the reinsert loop (`:158`), so the new mode applies to the rebuilt table.
- **Tag bits must be independent of the home-slot bits.** The current hash keeps only the low bits (`:73-77`). Use the high half of the full multiply (or a second mix), not the masked value, otherwise entries in a probe cluster share their tag and it filters nothing.

## Risks

1. **The fallback path is effectively dead code on 64-bit.** The unpacked mode starts at 2^32 slots (32 GB of slots), which no test can reach. It needs a test-only compile-time threshold override to exercise it, and a compile check for 32-bit.
2. **Collision handling is only tested if you force it.** A 32-bit tag collides among about 65k random pointers by the birthday bound, so a test can search fake pointer values for two keys with the same tag and distinct addresses.
3. **Tag compare adds a little work per probe.** The change helps only where non-matching occupied probes previously dereferenced `values[]`.

## Controls needed before any claim

- **Differential model test.** Run the old index and the new one on identical random sequences of new handle, find, reuse, same-key-different-type, shared or owned flags, and history, across every growth boundary. Compare slot, entry identity, `old`, `reuse` and found results after every operation. Include adversarial keys that share low hash bits and keys with forced tag collisions.
- **Mode-transition test** with the lowered threshold, checking packed to unpacked growth.
- **Unchanged-allocation checks.** Slot array bytes unchanged (`slot_count * 8`), and the original allocation-failure test still failing at the same points.
- **Original suites** under normal and strict sanitizers, including `test_journal_resource_storage` (it pins the 120-byte `JournalValue`) and `test_eval_value_journal`.
- **Output equality on the emitter fixture.** The final journal entry count (1,537,492) and the retire counts must be identical, since the semantics are meant to be unchanged.
- **Compare with the same instruction-localization method**, not wall time alone.

## Does the evidence warrant a private experiment?

Yes, as a small, low-risk, semantics-preserving experiment, but with a modest ceiling stated up front.
- The deref samples (25) are about 4.0% of the child's sampled cycles (1.18e9 of 29.43e9). The first `slots[]` load (20 samples, about 3.2%) is untouched by tags. The rehash probes add roughly another 1% at most.
- A realistic gain is below the upper figure of about 5%, and it depends on how many of those derefs are non-matching probes versus necessary matches.
- That is well short of the roughly 14% Linux gap and says nothing about Darwin's evaluation-phase cost. Treat it as one small piece of a stack, and as an experiment, not a repair.