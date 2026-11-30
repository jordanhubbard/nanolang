# My next default binding-lifetime repair

My actual Claude source audit `6e8cff4a-cfbb-405c-b33a-800da669bf3e` is retained losslessly beside this note. It is a source audit, not executed qualification or an accepted implementation plan.

I verify raw record aliasing in `create_tuple`, raw record-pointer storage in the public `List_T_push` path, and borrowed field assignment in `AST_SET`. My public `call_function_at` path returns a record without establishing new custody. A popped non-borrow record copy has constructor provenance, but that alone does not establish that its nested storage is unobserved. Union bindings do not imply ownership because binding does not copy them. The common metadata-pop helper also handles borrowed loop/handler values; I cannot attach a generic destructor there.

I reject the audit's suggested unused match-binding elision. It explicitly admits changed handler lookup and DAP visibility. Existing dynamic handler lookup can observe a live deeper binding even when the immediate guard/arm source does not mention it. An AST name scan confined to the arm is not a sufficient semantic preservation argument. I also do not accept a name-only static use scan as a complete escape proof for callees, callbacks, raw containers and active handlers.

My next implementation needs explicit constructor/binding provenance and conservative escape tracking, with controls for returned records and nested children, tuple/list/field aliases, caller-owned/borrowed parameters, active handler name collisions, public C return roots and private custody. I preserve those existing observable values before adding any new free. I neither default-enable private custody nor reinterpret this as a new broader 5.2 requirement; the measured supported 5.1 sanitizer failures remain open.

My partial original slice1899 bytes/54 allocations represents three original iterations across three owning record sites. Each Point-plus-Leaf tree contributes6 carrier blocks per activation;633/18 is one site's aggregate across all three iterations, not one invocation. This arithmetic does not establish that those trees are unaliased. Exact native source-pinned terminals remain authoritative.

The audit also leaves assumptions about borrow checking, retained opaque/builtin arguments and byte-level attribution unresolved. I verify them before relying on them. Its phrase "stay leaked" describes the absence of a safe proposed repair; I do not adopt it as release acceptance or backlog deferral.
