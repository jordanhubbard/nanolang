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
