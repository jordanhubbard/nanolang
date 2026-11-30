# My nested-array retirement checkpoint

Under #1266/#976 I repair a reproduced stack overflow in my isolated ordinary-shadow prototype. My retained 33,906,452-byte archive contains 231 members and six actual Linux ARM64 executable images. I retain baseline source/image/streams, revised source, build and execution records, source guards, metadata-refusal output and actual Claude reviews. This checkpoint grants neither complete #1266 acceptance nor release acceptance.

At parent `2b28d0499ba`, the same leak-enabled ASan/UBSan executable retires 2,001 arrays at depth 2,000, then fails with an actual ASan stack-overflow at depth 250,000. I preserve the default 8 MiB stack, assertions, original build/case limits and sanitizer settings.

I replace recursive array-edge destruction with an explicit work list. I record each array in the shared freed set before queuing its descendants. I capture child pointers before releasing parent payloads; the parent now retires before its queued children, with siblings visited in reverse order. I keep the existing registry-only ownership admission and unrestricted symbol-root policy. Struct/union/tuple binding-root traversal outside array edges still uses its earlier recursive policy; this change does not claim general aggregate-graph retirement.

Both my ordinary O2 and leak-enabled ASan/UBSan O1 profiles pass:

- Six depth controls: 2,000, 20,000 and 250,000 array edges, each through a symbol binding and through registry-only retirement. Every count equals depth plus one, with the same 8 MiB stack. At depth 250,000, measured retirement takes 0.022/0.043 seconds ordinarily and 0.097/0.119 seconds with sanitizers for binding/registry respectively. These are observations on one host, not a complexity proof or platform acceptance.
- Six graph controls: self-cycle, shared-child diamond and Array→Struct→Array cycle, each in binding and registry modes. I require exact reclamation counts of 1, 4 and 2, respectively.
- Eleven isolated metadata refusals: registry owner/table/growth, retirement queue/queue growth/freed set/set growth and export queue/queue growth/visited set/set growth. I assert allocation kind/count/width, normal child exit 1 and the exact ownership diagnostic. The parent subsequently retires all 33 recovery arrays. These fatal-path controls do not establish leak-free recovery inside a child that exits.

My revised product also passes the unchanged 21 default/private ownership records, REPL 512-result control and seven existing escape/foreign-child controls under leak-enabled sanitizers. Those runs precede the final test-only output correction; `src/env.c` is identical across them. My normal original evaluator passes. The complete original evaluator sanitizer target still **fails with 5,745 bytes in 149 allocations** under #1149; I retain its actual failed executable. I claim equal aggregate totals with the previous checkpoint, not identical stack frames.

Actual Claude review `238618be-bd86-4347-9264-a9610d35b437` finds no concrete defect in the iterative product change. Its first follow-up accepts the stronger refusal/graph tests but misses inherited stdio-buffer duplication across fork/exit. My first receipt reader refuses the duplicated stage records. I retain that reader failure, earlier manifest/source and duplicated streams. I make stdout unbuffered before the first fork and repeat both profiles, requiring exactly one record for each stage 0–10. Claude's final follow-up acknowledges the missed harness bug and reviews the correction. All review conclusions are source review, not formal proof.

My archive retains six images: baseline sanitizer depth failure, revised ordinary/sanitizer depth and refusal executables, and the failed original evaluator sanitizer executable. Other focused executions have retained build/result/stream records; I do not claim their executable bytes in this archive. Earlier interim refusal sources are identified by their source hashes; the exact retained refusal source versions are the final eleven-case fixture and its immediately preceding buffered-output version.

I add build-only depth and isolated refusal targets without changing any original mandatory selection. Final registration and remaining partial-construction/callback, adapter/public-entry, broader scaling, real-child and original affected platform acceptance remain open. Puck retains #1252. My canonical integration stays at `bbff85ada64`; this prototype is not a release candidate.

I inspect the capture without native execution:

```sh
python3 docs/evidence/ephemeral-shadow-depth-20261130/verify.py --check-current
```

My reader checks archive/member/image hashes, ELF ARM64 and sanitizer markers, original failure, final exact counts, source overlays against Git parent `2b28d0499ba`, source guards and the still-failed broad sanitizer result. Host system dependencies are fingerprinted, not a hermetic closure. Changed-manifest and changed-part controls must refuse; the buffered-output observation is a separate actual semantic refusal.
