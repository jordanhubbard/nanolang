# My partial-array payload checkpoint

Under #1266/#976 I repair a demonstrated nested-record leak in my isolated prototype. My retained 36,841,749-byte archive contains 254 members and six actual Linux ARM64 executable images, with exact source, full streams, source guards, commands and actual Claude reviews. This checkpoint does not accept the whole issue or release.

The identical fixture passes all five leak-enabled sanitizer controls at immutable prior `bbff85ada64`: scalar, string, shallow record, nested record and first-element nonlocal return. At prototype parent `0b447a81cbe`, four still pass, but the nested-record case reports **82 bytes in three allocations**. My C caller supplies an explicitly borrowed `Point`/`Leaf` value; I skip its runtime initializer and assert its strings survive clear, then release the caller's own record tree. This avoids assigning unrelated binding-root cleanup to the partial array.

The old prototype keeps initialized payloads until registry retirement. The existing registry struct-element destructor does not traverse the copied nested `Leaf`. I restore the established immediate cleanup for initialized strings, callable values and record copies. For a registered partial array I then set length to zero and retain only its header/data for registry retirement. Nonregistered arrays keep their old immediate cleanup, and the private-carrier early return is unchanged. This does not repair general completed-record or binding-value cleanup.

Both fresh ordinary O2 and leak-enabled ASan/UBSan O1 builds pass all eleven cases:

- The five partial-construction cases above. Later-element return retires exactly one registered array; first-element return precedes allocation and retires zero. Prior inline raw frees are not included in the environment retirement counter, so prior expectations are zero. The semantic, caller-survival and sanitizer checks remain the same.
- Normal/resuming and nonlocal-return cases for `map`, `filter` and `reduce`. Each callback constructs an array. I require exact counts: map 5/4, filter 5/3 and reduce 4/3 for normal/escape respectively, plus the expected callback count and return result.

I preserve the fixture's unused-variable warnings. Passing sanitizer stderr contains only those warnings. The failed prototype's LeakSanitizer exit occurs before buffered stdout is flushed, so its retained stdout is empty; I verify its actual exit/diagnostic rather than invent a missing JSON record. Positive cases retain their exact reclamation JSON.

At the same revised product source, both profiles pass the unchanged 21 default/private ownership records, REPL 512-result control, seven older escape controls and seven public-entry/reentry controls. Normal full original evaluator/effect targets pass. Full evaluator sanitizer still **fails with 5,745 bytes in 149 allocations**, and the original effect/handler sanitizer target still **fails with 3,023 bytes in 85 allocations** under #1149. I retain both actual failed executables and grant no broad sanitizer acceptance. Equal totals with the parent do not establish identical frames or a cause.

Actual Claude review `3bd0b106-e81e-49b8-8e52-4f630e67cb33` finds no concrete double-free/use-after-free in the corrected path. Its opening wording implies another new leak; its retained follow-up explicitly corrects that statement and reports **no concrete defect in the corrected partial-array path**. Callable-field/general-record concerns remain unproven source hypotheses for bounded #1149 localization. Untested combinations do not become new release requirements from a review suggestion. Source review is not proof, and all original required selections still apply.

My six retained images are prior/prototype partial executables, revised ordinary/sanitizer partial executables and failed evaluator/effect sanitizer executables. Other original-control executions have retained build/result/stream records; I do not claim their image bytes in this archive. My reader binds product sources to prior `bbff85ada64`, parent `0b447a81cbe` and the exact final `src/eval.c` overlay. All three stages consume the same new fixture bytes. Host dependencies are fingerprinted, not made hermetic; frozen lease records never grant execution authority.

I add one build-only target without changing any original mandatory selection. My controllers actually execute the eleven cases per profile. Complete #1266 acceptance still requires its remaining inventory, broader scaling, real-child and affected original platform checks, mandatory registration and the full sanitizer gate. Puck retains #1252; canonical integration remains `bbff85ada64`. My approved release split and future formal backlog are unchanged.

```sh
python3 docs/evidence/ephemeral-shadow-partial-20261130/verify.py --check-current
```

My reader verifies archive/member/image identity, ELF ARM64/sanitizer markers, the five prior successes/one prototype failure, final eleven-case profiles, unchanged original-control observations and still-failed broad sanitizer targets, source overlays and guards. Changed-manifest, changed-part and changed-current-source controls must refuse.
