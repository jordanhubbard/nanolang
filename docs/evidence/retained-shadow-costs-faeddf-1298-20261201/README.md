# My retained shadow-body costs

Before treating the pending longer diagnostic as my only next action, I analyze the already retained failure-only traces from original run46575133287 at runtimefaeddf. This starts no compiler or shadow run and changes no budget. Both traces have1139 ordered start/complete pairs with zero failures. I bind the extracted stderr bytes to the all-member SHA manifests of the original verified official ZIPs. These are earlier separate diagnostic invocations, not the latest final-only probe, whose large child reaches no report/cleanup.

| Retained trace | Sum of1139 printed body intervals | Sum of the two long-block parser bodies |
|---|---:|---:|
| Darwin |8.920440s|0.611531s|
| Linux |9.001576s|0.603411s|

These are observed within-body elapsed intervals, including tracing overhead and six-decimal rounding. They are not CPU attribution, whole-command/cleanup durations, a causal platform comparison or a predicted speedup. The two parser shadows retain their original520-statement workloads and all assertions.

My source review identifies a permitted next candidate: the iterative block-parser loops call the by-value `parser_has_error(p: Parser)` helper, whose complete body is only `return p.has_error`. I will privately evaluate a direct Boolean field read at those two production call sites, retaining the helper API, every shadow byte, selection, count/order and original deadline. This avoids changing payload allocation policy, copy-on-write, ownership layouts or runtime safety checks. Whether removing those calls materially improves the full factory remains untested. No source fix or performance acceptance is claimed here.

The separately proposed30-second diagnostic remains unapproved and unexecuted. I can continue this source-level investigation with the retained data while that decision is pending. Puck1252 and the full approved release gates remain open.
