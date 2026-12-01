**Verdict:** the new instruction evidence does not justify a cached-key-slot candidate on top of `faeddf`. I see no source candidate that the evidence supports. I read the files you listed. I executed and edited nothing, and I did not touch `module_builder.c` or #1252.

**What the new evidence shows**
- `analysis.json`: 469 child samples, 381 of them in the mapped image.
- `gc_hash_add` is 62 samples (13.2%), all at `gc.c:106`.
- `journal_slot` is 82 samples (17.0%), at `value_journal.inc:80`, 45 of them with discriminator 1 and 37 without.
- Everything else is at or below about 3%.
- Line 80 is the probe-loop condition, not the hash computation at line 79. The two hot spots total about 30% of one cycle profile.

**Why that is not a basis for a new candidate**
1. **It is the same approach.** The cached-key slot is the 16-byte slot in `journal-slot-key-1298-20261201`, which removes the dependent `values[...]` load and `journal_key` switch from the compare. That experiment already failed 10s.
2. **The base difference does not matter here.** It ran on `847a0010ce3`, before `faeddf`'s reusable resources and single lookup. Those changes do not touch the probe loop at line 80, so rebasing would be near-identical to the failed run.
3. **The probe-count lever was already tried.** The GC mixer cut mean successful probes from 2.15 to 1.51 and p95 from 6 to 4, and it failed 10s. Mixer, compact handles, byte tags and the combined candidate all failed too.
4. **The new data cannot rank a mechanism.** It confirms a function-level hotspot you already knew and narrows it to the probe loop. With ARM skid and optimized DWARF, it cannot say that the key compare dominates, or what fraction of runtime a cheaper compare would recover. A candidate built on it would be a layout guess.
5. **The ~30% is the wrong quantity.** The deadline gap is unknown, and this profile cannot place samples before or after the report-returned point:
   - The retained evidence says all 1139 bodies and report-returned happen at 9.94s, and the miss is on completion.
   - The profile is user cycles over the whole child, and `analysis.json` carries no timestamps or phase markers.
   - Some of the 30% may be in work that cannot affect the gap. Nothing here says what runs in the completion tail.

**The same logic covers `gc_hash_add`.** The hot line is the bucket head load and node store. The matching changes are allocator hints, pooling payloads, bypassing GC, or a different table shape, and you have ruled out the first three. The fourth needs the same missing evidence.

**Concrete next action:** only evidence that bounds the completion gap can justify a candidate. There are two routes, and the evidence supports neither as source work:
- **Offline, no product run:** if the raw capsule perf data (`observations.tar.gz`) has per-sample timestamps, re-bucket the 469 samples before and after the 9.94s report-returned point. This would show whether `journal_slot` and `gc_hash_add` fall in the window that decides the miss. It is a read-only re-analysis and can be done now. I did not check whether the raw data carries timestamps.
- **Runtime:** the one-shot 30s completion-gap diagnostic is the only thing that would measure the gap directly. It stays unrun until you approve it explicitly.

If the timestamps are absent and the diagnostic is not approved, there is no justified source work. The original 10s gate stays failed.
