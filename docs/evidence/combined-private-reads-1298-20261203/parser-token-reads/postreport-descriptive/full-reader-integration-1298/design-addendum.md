# My authoring constraints after the actual design review

I author under the actual design-v2 approval. This addendum resolves its required
receipt and loader details before CODE freeze; it grants no execution authority.

I choose the review's receipt option (b). collector_receipt_sha256 is an opaque
identifier pinned by the administrator's registry. I do not open or semantically
validate a receipt body in this reader. Actual collector/API/wait/artifact origin
authentication belongs to the separately reviewed provisioning gate. I remove any
claim that comparing that identifier authenticates a receipt. My initial registry
has no records, and no current production positive is claimed.

My project loader opens every ancestor and source by descriptor, rejects symlinks,
requires root ownership and no group/other write, reads each bounded regular
single-link source once, and compares its exact length/hash and descriptor identity
before/after. It compiles those same retained bytes and executes that code object.
It never reopens a pathname through Python's source loader or uses a .pyc. The
trusted launcher uses -B; project loader behavior independently ignores bytecode.
The production reader entry is Linux-only in this integration. A later macOS
reader needs its own reviewed platform/custody path handling.

The module identity is one instance per (namespace, pinned relative file), even
when multiple frozen dynamic-load aliases name it. An alias is an exact pair of
call-site name and canonical pinned file path. The importlib root proxy exposes
only the util facade. Each module receives _bundle_data before execution. Its data
map contains only the exact frozen binding/review/invocation/contract names; no
artifact paths or unlisted fallback. CODE review freezes the complete map.

Loaded pure parsers and schema-source-only producers are distinct. I do not import
observer_file, native_controller or product_controller. Their literal custody,
negative-report and successful/error packet key sets are extracted from pinned AST
and frozen in the integration. Cleanup-assigned success keys are classified too.
Only the listed pure parser callable exports may be used by the integration;
bind_finalized/check_owner_manifest/path-reading exports remain inaccessible.

Every frontier not explicitly checked stays record-only with its original
obligation. owner_manifest_readback is publication consistency only; disk_guard,
fixture disk guards, final_custody and held-writer clocks retain host/clock/owner
provenance obligations after data comparisons. OBLIGATIONS and DISCHARGED stay
unchanged. I never discharge actual_owner_caller_host_clock_credential_and_outer_provenance
or whole_main_native_security_platform_and_release from modeled data.

The canonical file inventory authenticates files, not directories. Empty-directory
names remain unauthenticated. I restrict them to the fixed producer-created set
and its required ancestors, frozen in CODE review; arbitrary names below a prefix
refuse. Tree and ZipTree adapters must expose their bounded, verified directory
sets without treating a file-only inventory as directory evidence.

My test-only AST bootstrap variant changes only fixed registry location/digest
constants to exercise registered-entry plumbing against an otherwise valid modeled
record. Its exact diff is pinned, and it is absent from the production loader map.
Any positive ProductionResult produced by that variant is labeled model evidence,
never a real production qualification. The trusted fixture package and registry
are root-owned, so no owner-check bypass is needed. Peak RSS and VM size are measured
per exact mode, and process allocation/limit failures publish no result.

Original source commit 9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3:src/main.c
creates emitter.c only with --keep-c, which the fixed product command does not use.
I therefore remove emitter.c from the fixed command's optional collected output
roles. The default temporary C and generated wrapper paths are below product/tmp;
unexpected retained files there refuse until explicitly modeled from that source.
This source inspection ran no compiler or native helper.
