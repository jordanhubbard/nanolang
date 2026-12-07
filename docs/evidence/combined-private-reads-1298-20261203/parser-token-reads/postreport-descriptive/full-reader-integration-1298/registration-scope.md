# My provisioned-registration fixture boundary

I apply the exact test-only adjustment approved in
[my actual COMPLETE review](../full-reader-registered-complete-v1-review.json).
My bootstrap has no registry-location constant, so I relocate only the staged
`authority.TRUST_ROOT` literal to its protected fixture directory. I change the
staged manifest's collector IDs/package digest and affected file pins, add only
fixture outcome/provisioning data, and change bootstrap `MANIFEST_SHA256`,
`REGISTRY_BYTES` and `REGISTRY_SHA256`. The existing install-root substitution
stays explicit. I retain exact source inverses and before/after hashes. I change
nothing else in those staged production-source variants.

My production source map, trust root, empty registry, 169-file package and
selected epoch are unchanged. I install no production package or registry.

My four collector negatives exercise only my **fixture collector function**.
The actual authority store's collector receipt check is **identifier equality
only**. Neither qualifies a real collector, API or outcome. Those gates remain
open.

My in-worker `ProductionResult` has True registration/full-reader fields because
the code uses those defaults after a pinned registry matches. Here my test driver
authored that registry, its pin, the outcome and collector ID. The True fields
therefore test pinned-registry plumbing; they do not authenticate a collector.
I publish no such result object. My report keeps all actual production, native,
source-host, independent full-reader, security, platform, product and release
authority False.
