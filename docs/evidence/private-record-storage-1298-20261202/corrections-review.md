**Verdict: one concrete pre-dispatch blocker remains, and it is a workflow/script defect, not allocator logic.** All four earlier blockers and the preparation-object hazard are corrected in the code I read. I edited, built and ran nothing, and this is not a runtime acceptance claim.

## Blocker: the diff-allowlist check will fail on a shallow checkout

- `scripts/qualify_private_record_storage.py:49` runs `git -C root diff --name-only BASE head`.
- The workflow's first checkout sets no `fetch-depth`, so `root` is a depth-1 clone holding only `github.sha`. `BASE` (`2332535…`) exists only in the separate `.test_output/private-storage-baseline` repository.
- The diff should therefore die with `bad object`. `check_output` raises, and all four matrix jobs fail only after the 20-minute apt step and the 15-minute assembler step. Your no-unchanged-retry policy makes that expensive.
- **Fix, any one of these:**
  - Set `fetch-depth: 0` on the first checkout.
  - Add `git fetch --depth=1 origin <BASE>` before the script runs.
  - Compare `git -C baseline ls-tree -r BASE` against `git -C root ls-tree -r HEAD`, since blob IDs are comparable across repositories and each object is local.

## Previous blockers

1. **Refusal controls: corrected.**
   - The hooks write `'m'` or `'c'` to a pipe on injection. The parent requires exactly one marker, the exact stderr text and `SIGABRT`.
   - The marker kinds match the allocators: stage 0 is `calloc` of the arena (`record_storage.inc:52`), stage 1 is `malloc` of the page (`:58`), stage 2 is `malloc(sizeof *record)` (`env.c:2176`), and stage 3 is `malloc` of the names block (`env.c:2161`).
   - The messages match: stages 0 and 1 give the `journal_failure` text (`value_journal.inc:55`), stages 2 and 3 give the `struct_carrier_allocation_failure` text (`env.c:2125`).
   - The script requires `allocation_refusal` rows 0–3 and the `poisoned_slot_control` row under `san`.
   - Residual nit: the script's check of the `aborted` and `injection_observed` fields is tautological, since they are fixed strings. The real proof is the C-side asserts, so this is not a blocker.
2. **Lifecycle controls: corrected.**
   - `full_page_reentry` fills a page and confirms it leaves its class list. It then discards one slot and confirms `available` is restored, and re-acquires the same payload pointer with `pages == 1`. That covers `record_storage.inc:76-79` and `:89-93`.
   - `partial_page_detach` builds three full pages, each pinned by one shared record. It checks `owner == NULL` and `live == 1` after the creator clears, then exactly one page free per owner clear, in both orders.
3. **Candidate-only difference: logic correct, but see the blocker above.**
   - The allowlist is explicit, with the evidence directory by prefix.
   - Only the new target and fixture are overlaid onto the baseline Makefile, and `nanolang.h` plus every pre-existing test are byte-compared.
   - The candidate must still be committed and pushed before dispatch. The tree is currently uncommitted, and the script uses `git ls-files` and `HEAD`.
4. **Time budget: arithmetic now fits.** Three roles at 600+60+600 s is 63 min inside a 70 min compare step, and 20+15+70 = 105 min inside a 115 min job. The margin is thin: about 7 min for three admissions, `nm`, image copies and hashing, plus about 10 min for checkouts and upload. The artifact now also carries the preparation-object trees. I would not add more work to that step.

## Mixed-profile preparation objects: corrected

- Each existing `obj/` tree is hashed and moved aside before any build.
- The `lib/libnano_compiler_inputs.a` archive left over from preparation is rebuilt, because its inputs (`COMPILER_INPUT_OBJECTS`) live under `obj/`, which is gone.
- `bin/nano_as_capture.so` is also left from preparation, but it is a separate loadable and not linked into these tests.
- The disabled role's `override CFLAGS +=` correctly appends to the command-line `CFLAGS`.

## Non-blocking notes

- The `finally` guard can mask the original exception.
- The expected-poison log is not asserted to exist.
- The reviewed `#define malloc` before including `env.c` also covers the ASan header, which declares no bare `malloc`, `calloc` or `free` tokens.

I wrote no plan file, since you asked for a read-only review.
