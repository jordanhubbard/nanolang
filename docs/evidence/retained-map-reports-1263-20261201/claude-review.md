I found three real flaws in the diff and a handful of weaker points. Nothing was executed, and I read only the working-tree files because I had no git or Bash access. I could not diff against `c1ae09557e0`, so everything below is a review of the current tree, not of the change itself.

## Flaws

1. **The teardown can record acceptance and then fail the run.** `tests/test_late_map_key_storage.py:164-171` saves `retained_module_24_reports_accepted` and `component_accepted` as true and only afterwards compares `digest(cls.module)` with `MODULE_SHA256`.
   - `cls.module` is not in `cls.inputs` (lines 41-45), so `input_guards_equal` and `after == cls.before` never cover the extracted module.
   - A run where the module was mutated mid-run therefore leaves `state.json` saying accepted, while the process exits with an error. A reader of the evidence would see the wrong verdict.
   - Fix: add the module to the guarded set, or compute `module_unchanged` before setting the flags.

2. **The ROADMAP row states a result that this review could not confirm.** `docs/ROADMAP.md:3` says "My bounded existing-VM preflight matches all24 reports".
   - You said the VM method is still only planned. Nothing in the tree backs that sentence, so it reads as a past-tense claim ahead of its evidence.
   - Reword it as pending, or fill it in only once the run has produced `state.json`.

3. **The fixture README now contradicts the test.** `tests/fixtures/late-map-key-storage/README.md:7` still says the regression does "not … invoke the external report arguments" and "does not establish the original24-report" result.
   - The test now invokes them on all three routes. The README should say the 24 pairs run, and that fresh-producer, paired five-route, platform and release acceptance remain open.

## Weaker points

- **Workflow path coverage is incomplete.** The `paths:` filter (`.github/workflows/scalar-map-aot.yml:7-19`) omits `tests/native_process.py` and `scripts/ci_qualification_storage.py`, which the job relies on. It also omits `src/nanovm/**` and the other `src/nanoisa` sources, so VM-only changes no longer trigger the 24-report VM route.
- **The step timeout is shorter than the worst-case bounds.** The step has `timeout-minutes: 40` (`scalar-map-aot.yml:154`), but the frozen limits sum to about 100 minutes: 600 s translate, 2×600 s compile and 72 report runs at 60 s. A slow runner would be cancelled before `tearDownClass` runs, leaving `phase` at `running`. That fails closed, so it is not a correctness problem. The timeout kill itself is evidenced, because `command()` records the exception and any partial streams.
- **The limits are not tied to the provenance file.** The 600/60 values at test lines 113, 135 and 145 are literals, and `provenance.json` is only checked in `setUpClass` (lines 49-56). The metadata can't drift from them undetected, but nothing makes them the same source of truth.
- **The corpus guard is weaker than the claim.** `REPORT_CORPUS_SHA256` (line 20) pins the current file's bytes, but the test cannot show those bytes equal the 8fa original. `provenance.json` records no corpus hash either, so "identical to the 8fa source" rests on a constant in the test.

## Checked and sound

- **Per-case assertions** (lines 111-122) use stdout equal to `case['expected'].encode()`, empty stderr and a byte-for-byte input recheck.
  - They are stricter than the original `tests/test_typecheck_scope_copy.py:39`, which only compares decoded stdout. The extra empty-stderr check could fail under sanitizers; that is an unverified risk, not a flaw.
  - The VM argv `module --` plus the path matches `tests/nanolang_translator_routes.py:22`. `get_argc == 2` reaches the report path in `tests/typecheck_scope_copy.nano:271-273`.
- **Failing or missing subcases** are accounted for correctly.
  - A row is appended only after every assertion passes. `subTest` lets a failure continue to the next case, and the failed case is simply absent.
  - A profile that never ran has no rows, so the name-list comparison at lines 160-163 fails and acceptance stays false. This holds for the VM-only local run.
- **Input and output evidence** is saved per command, including `exit_code`, `seconds`, and stdout/stderr, plus `exception` and partial streams on timeout. Writing state after every case keeps the trail even on early abort.
- **Guards preserved:** the module size, hash, expected stdout and 600/600/60 provenance checks, the 24-distinct-names check, and `full24_report_qualification` and `release_accepted` staying false.

## Not verified

- Whether the 8fa-era module's report output matches `case['expected']` for all 24 cases.
- Any native translation, compilation or sanitizer behaviour.
- Any hosted GCC or Clang result.
