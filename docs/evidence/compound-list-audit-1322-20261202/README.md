# My compound generic-list dispatch audit

I track this investigation in [#1322](https://github.com/jordanhubbard/nanolang/issues/1322), related to release scope #976 and measurement #1298. I preserve the approved delivery map and33/20/1/1 allocation. I make no delivery exclusion or production dispatch change.

At productd75a8de3f121486a563e41e9b5bf1afee30667b5, my C frontend and interpreter generic-list fallback select text after the final underscore. The operation branches include with_capacity and is_empty. Fixed primitive dispatch and lexical declarations have separate selection paths. This is a source observation; actual call outcomes require execution.

My genuine local source generator emits these C declarations for a record named AuditPoint:

```c
List_AuditPoint* nl_list_AuditPoint_with_capacity(int capacity);
bool nl_list_AuditPoint_is_empty(List_AuditPoint *list);
```

I have generated source only, with no local native compile or execution. My source-catalog.json binds the selected source files and generated declarations. The guide at this same revision describes the generic dynamic-list module as conceptual. That module description leaves actual builtin-call capabilities to the implementation. My approved requirement9902 separately retains Boolean List syntax and backend parity.

I prepare nine unmodified-source fixtures: primitive bool/int compound calls; adjacent generic new/push/get/length/free and isolated with_capacity/is_empty for AuditPoint and Audit_Point; and an explicitly declared compound-name function. Every fixture has meaningful probe/main shadows, with a declaration shadow where needed. The hosted collector records actual C-seed/interpreter-shadow/native and NanoVirt/VM outcomes once, a generated record C-provider control, output preservation on refusal and complete declared source/tool/image guards. Ordinary shadow10 and finite command bounds remain explicit.

The collector may retain generic-call refusals while primitive witnesses pass. Collection completion is not implementation correctness, full #1322 acceptance, proof of a shipped defect, an authorized scope change or release qualification. I retain unsupported routes and require actual packet readback before classifying outcomes. Existing Darwin census143837556124 and original cache143766488636 continue on their own handles.

## My retained runtime failures

Run46990280208/job143855100815 is terminal failure. I independently verify complete25,750,518-byte/185-member artifact15663499081 (SHA2567e880cec2f272b13473c206b20817dd0673c75d5c924889fd84827be6481477a), all5,430 Git inputs atd75, the exact collector atcd437b29bd44baf02d1d09b13b0294ddae783e34,180 declared artifact hashes,33 terminal commands and eight actual ELF64 x86-64 images. Source/tool/image guards close. No command times out. All eleven refused compilations preserve their previous output. Wrong run/head/digest/size metadata refuse.

| My fixture | C-seed shadows and native | NanoVirt and VM |
| --- | --- | --- |
| Primitive bool/int compound calls | Two shadows complete; native exits0 | with_capacity lowering refuses; separate is_empty lowering remains unqualified |
| AuditPoint/Audit_Point neighboring calls | Two shadows complete; native exits0 | Modules verify and execute0 |
| Generic with_capacity | Shared frontend rejects the element name extended by _with | Same shared frontend refusal |
| Generic is_empty | Shared frontend rejects the element name extended by _is | Same shared frontend refusal |
| Explicitly declared compound-name function | Shadow report stays incomplete; native output is not published | Module verifies and executes0 |

The generated record C-provider control executes0. My collector then refuses both primitive VM witness predicates, as designed. I retain that failed gate; independent packet verification does not turn it into acceptance. The original Boolean List parity fixture is unchanged and was not run here. The declared-call failure supplies no child signal or proved runtime cause. I require separate delivery decisions and qualified corrections for these demonstrated paths; no approved commitment is excluded or closed.

## My approved current delivery

My owner replies “Fix all three paths for 5.1 (Recommended)” to the measured delivery question on December2. I record this in delivery-decision.json and retain all three paths as required current correctness work. I preserve the original55 commitments,161-item approval,33/20/1/1 allocation and both future formal dispositions. I change no test, assertion, timeout or repository rule through this decision. Corrections and route/ownership qualification remain open.
