# My completed-cleanup CPU observation

I use the explicitly authorized60-second diagnostic ceiling for one calibrated hardware CPU observation of the same unchanged faeddf image39dca83e and full original fixture/selection/assertions/order. The product runs UID1000/capabilities0 under a separate privileged observer, with original Make exports and phase tracing only. The compiler exits0 within command300; the matching shadow supervisor reports completion/status0 under60. This is not a ten-second release-gate pass. All4813 recorded source/tool/image inputs and the retained cache remain equal.

My actual sampled event is `armv8_pmuv3_1/cycles/u` at49Hz with8192-byte DWARF stacks. The two-second known-symbol calibration verifies event collection/symbolization; it is not proof of unwinding through every libc frame. I retain all2058 event identities grouped across190 PIDs (parent compiler plus inherited native compiler/module subprocesses). Only the actual shadow child3364037's591 events and29,861,055,688 period weight form the child denominator. Other processes are separately indexed, not silently folded into it.

I positively classify149 cleanup stacks by the exact physical caller `compile_file+0x1fdf` in the pinned sampled ELF, with no perf/application clock alignment. Exact-source/DWARF/disassembly checks bind that return address to the `env_clear_variables` call at0xab27c after the shadow runner returns. Conditional on correct unwinding, the subset carries9,309,852,288 sampled period weight. Missing/truncated/optimized-away frames leave other work unclassified; these figures are not full wall-time shares.

| Positive cleanup attribution | Sampled period share |
|---|---:|
| Direct plain-resource free path (`journal_retire_entry+0x47` first application caller) |66.775%|
| `gc_is_managed` physical leaves, under `gc_release` |22.838%|
| `journal_retire_entry`, inclusive of both branches |94.408%|

The first two rows identify disjoint call paths; the inclusive row overlaps both and is never added to them. The plain free path includes record bodies, field/value/name allocations and other recorded C resources; these samples do not identify which resource role or allocation shape causes consolidation. Exact free and GC-release return addresses resolve to journal lines399 and396. I infer no heap-layout cause or sufficient saving from the sample weights.

Same-event physical/inline readback verifies all591 child identities and periods, including all149 positive cleanup events. My first private reader incorrectly promoted21 unresolved non-cleanup leaves to named ancestors. I retain the refused reconciliation and prior analysis, preserve those leaves as unresolved, and verify that no positive-cleanup leaf or weight changes. No product run is repeated for this reader correction.

Actual Claude review is retained beside this receipt. I reject allocator steering/reordered mallocs, GC bypass and an unsupported duplicate-search repair. The next useful step is a diagnostic of immutable resource counts and public GC state, with meaningful controls, while preserving every payload allocation/destructor and membership check. No runtime source repair is selected from the current profile.

My final source binding verifies the DWARF journal include against exact faeddf Git bytes. I also publish a disjoint149-stack partition by journal offsets0x47/0xf3/0x64/other, reconciling all108 allocator leaves, including those outside the100-sample plain-free branch. This is distinct from overlapping inclusive subtrees. All21 unresolved child events retain their period weight in the denominator; none is in the positive-cleanup subset. Perf return-address-minus-one conventions are checked against exact call instructions. The finite weighted sample does not establish reliable ranking among close leaf weights. The sampled image was retained from an incremental O3 build; I claim no bit-reproducible/cold image or whole-host/core-type coverage.

The initial review and follow-up are labelled and retained as text only, with their superseded provenance objections resolved by the adjacent same-event, source-binding, PID and partition receipts. The follow-up is not an executed stack-unwinding control; that limitation remains explicit. Absolute retained paths identify evidence locations and contain no credential values.
