**No concrete blocker found in the targeted correction. I haven't run or tested anything, so this is a static read only, and I'm not claiming runtime acceptance.**

**Tree comparison (`scripts/qualify_private_record_storage.py:49-62`)**
- **Needs no BASE object in the candidate repo.** `tree()` runs `git ls-tree -rz <revision>` separately in each repository: BASE in the baseline checkout (`:58`) and `head` in `root`. Each shallow checkout holds its own commit's tree, so no cross-repo object lookup or deep fetch is needed.
- **Parsing is sound.** With `-z`, each row is `<mode> <type> <oid>\t<path>`. `row.split(b'\t', 1)` splits on the first tab only. The metadata can't contain a tab, so paths with odd characters survive intact.
- **Detects mode, type and content changes.** The value stored per path is the full mode/type/blob-id string, so any of those changing counts as a change.
- **Catches adds and deletes.** The union `old_tree.keys() | new_tree.keys()` covers added and removed paths, because `.get()` returns `None` on the missing side.
- **Fails closed.** The allowlist assertion at `:61-62` prints the offending `changed` list. Differing object formats (SHA-1 vs SHA-256) would make every path differ and trip the assertion rather than pass silently.

**Minor, not blockers**
- `name.decode()` at `:56` raises on a non-UTF-8 path. That also fails closed, so it is only an odd failure message.
- The comparison covers committed trees only. `Makefile.gnu` (`:64`) and the fixture (`:70`) are read from the working tree. That is fine on a clean CI checkout, but locally a dirty tree isn't reflected in `changed`.

**Poison-log check (`:144`, `:162-164`)**
- `NANO_RECORD_STORAGE_POISON_LOG` is set per role before the control run.
- For the candidate with the `san` profile, the script requires the log to be a file containing `use-after-poison`.
- This is consistent with the `__asan_poison_memory_region` and `__asan_unpoison_memory_region` symbol check at `:143` and the row-level `poisoned_slot_control` / `expected_asan_detection` count at `:160-161`.
- Whether the fixture actually writes ASan's report to that path is a runtime matter I can't confirm from these lines.
