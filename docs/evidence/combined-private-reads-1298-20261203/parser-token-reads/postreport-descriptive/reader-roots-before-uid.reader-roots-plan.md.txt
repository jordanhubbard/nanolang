# My producer-root and reference-frontier reader

I continue #1298 from074840c92d70ea955d9517876d993a7799ad6643. I implement producer
roots/reference-frontier validation inside full-reader step2. I add reader_roots.py
and check_reader_roots.py, leaving all existing runtime/native/C/Puck source and
reader modules unchanged. Actual restricted design approval precedes runtime edits;
source/model review precedes landing. All55commitments/allthree#1322paths5.1,
original9d, failedjob144958147517, bounds and full-reader/native/release gates remain.
No native helper/product/C build/preprocessing/execution, workflow or hosted dispatch.

## My pure boundary

verify(ready_raw,run_raw,manifest_raw,bundle_inventory_raw,index_entries,
expected_manifest_sha256) receives four exact byte strings, the exact immutable
(path,size,SHA256) tuple inventory returned by separately trusted reader_tree.index,
and a caller-supplied manifest SHA256 string. I expose no filesystem/process/network/
exec/callback/CLI or public cap override. The caller must later authenticate the
pin through trusted launch/policy provenance; a matching supplied pin is only a
DATA relation. No artifact manifest, outside pathname or approval boolean confers
that authentication. I execute no captured code. The future trusted package must
pin reader_roots, reader_source and reader_git_tree/stdlib before importing them.

My four whole-root JSON inputs are bounded at2MiB each. A string-aware preflight
caps object/array depth16, structural tokens100000 and encoded string bytes4096
before JSON allocation. I reuse the unchanged reader_source._pairs for duplicate
keys and4096-byte strict-UTF8 decoded strings and6000-key object cap. I supply a
separate integer parser bounded to signed128bits (source-host inode fields may
exceed signed64); floats/NaN/infinity refuse. Arrays are required by these root
schemas; I do not widen the source reader's four subobject languages or mutate
its private limits. Schema checks are explicit and independent of producer methods.
This bounds inputs/structure, not exact allocator/RSS or a malicious interpreter.

I validate index entries as exact tuple triples, unique canonical ASCII relative
paths matching the byte-store limits (24components/200bytes/component/4096path),
no case-fold aliases at any path prefix,16384files/1GiBfile/8GiBtotal and lowerhex
SHA256. Integers are exact, not booleans. I reject publication temporary basenames
.owned-capture-* anywhere in the supplied inventory. Index data itself is not proof
that files were read: real-filesystem models separately use actual Tree custody.

## My complete root schemas

I validate exact entry-ready and run-envelope key sets, kinds/classifications,
original product, literal six-control order, one body/product authorization,
required True snapshot/normal-return flags and all original False acceptance flags.
I independently spell out the fixed64stage trace from the unchanged producer:
11preparation stages,7per control,7product stages and4final stages. No skipped,
reordered, duplicated or extra stage passes. The ready snapshot/manifest flags
must agree with the envelope and its declared verified bundle. They still grant
no trusted outer exit, authenticated host identity or whole-main approval.

The ready run-envelope reference matches supplied run bytes and inventory. Its
three exact provider-input references use fixed entry-inputs paths, positive byte
counts, caps and digests matching inventory; provider.zip additionally has original
73993603bytes/SHAf2b8ca59e9a943d4f28d46808cb66af62fd2fce5ddd9ea76560ebcfd804cdca3.
Metadata/job bytes are reference frontiers, not provider API outcome validation.
I validate the three original source-host file9-tuples and parent5-tuples as data:
exact integer shapes, regular file/directory modes, one file link, no group/world
write, matching file/parent UID and distinct source file(dev,ino) pairs. I never
compare these source-host records with downloaded inodes or open their paths.

The run documents are exactly prepared+six controls+product at fixed documents
paths, with size/hash inventory bindings. Resources are exactly six+product with
fixed paths and digest bindings; their sizes come from the indexed bytes. The two
preparation-input refs are exactly restore-intent and original-resources at fixed
paths with size/hash bindings and1MiB limits. Raw resource/control/prepared/product
semantics and nested references remain explicit next frontiers, not accepted data.

I independently validate the public Git-custody projection's exact key set,
fingerprint algorithm/hex/counts,64origin rows/9integer metadata fields/scopes and
original True/False claims. Fingerprints and source-host metadata are custody DATA,
not proof of config contents, remote identity or native process execution.

The declared bundle inventory is identical in the envelope and supplied retained
inventory.json. I check exact kind/fields, supplied external/manifest pins, manifest
byte size/hash, False completeness/bound-bootstrap flags, and sorted unique file
rows. The retained manifest schema is exactly1/native_controller.py/files/python_files;
code names are sorted/unique/subset, entries have exact positive byte/hash rows,
512files/16MiBfile/128MiBtotal. Required controller/run/Git roles are code, while
observer_entry.py and observer_bootstrap.py are data. Each file's exact retained
path/name/role/size/hash matches its manifest declaration and supplied index. Ready
entry/bootstrap hashes match those manifest data copies. No retained source executes
and no complete transitive dependency or native-image validity claim follows.

## My reference frontier, not a wildcard escape

I return a frozen-slots Result containing immutable reference tuples plus scalar
counts/pins and every unresolved inventory path. I close these root namespaces
exactly: entry-ready.json/run-envelope.json, entry-inputs/, documents/, resources/
and verified-bundle/. Missing/extra/unreferenced files there refuse. All other
paths must belong under fixed-preparation/, one of the six controls/ labels, or
single-product/. I ENUMERATE them as unresolved; I do not silently accept '**'.
The future full reader must consume every unresolved path through the remaining
producer schemas and raw semantic checks before final closure. Unknown root paths
or foreign control labels refuse. Even correctly referenced control/resource/API/
source bytes still need their semantic validators. This result therefore keeps
full_artifact_reference_closure_checked, manifest_pin_authenticated, trusted_outcome,
provider_packet, raw_control_product, independent_full_reader, whole_main, native
and release flagsFalse. It exposes no full-reader acceptance result or authority token.

## My validation and landing

I test a representative actual FixedRun.execute plus actual Entry.ready model.
I reuse the trusted check_observer_run.fixture as a test-only authored variant
whose sole name-list addition is observer_entry.py as a declared data input; I pin
and check that exact one-line inverse. All production source remains unchanged.
Native preparation/control/product/Git stages remain modeled. I invoke Entry.ready
with a modeled continuity shell and actual publication to generate its exact JSON.
I restore its imported exception hook. An actual Tree indexes/reads/verifies/closes
the model artifact on private tmpfs, using original pinned provider/API bytes, before
any outside result publication. Temporary storage fails rather than falling back
from tmpfs. I label the model independently of real host/native acceptance.

Pure mutation controls use that shape and supplied-index DATA; they do not pretend
self-reported hashes are authenticated file reads. I pair each mutation family
with a passing control and use guard-disabled authored variants for duplicate
JSON, stage order, reference digests and namespace closure. I vary otherwise-valid
roots so unrelated count/schema refusal cannot mask a missing guard. I test unknown/
missing/alias/temp files, wrong roles/pins/code sets/False flags, tuple/size/number/
UTF8/JSON limits and source-host versus reader identity separation. FD models catch
late mutation and close/refusal with no success publication. Four isolated Python
modes plus actual restricted source review and independent readback precede commit,
pull/rebase/push and issue evidence. Full-reader steps2through5 remain open beyond
this root frontier until the deeper schemas, outcome, semantics and transport pass.
