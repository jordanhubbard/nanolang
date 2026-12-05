# My reported-source reader binding

I continue #1298 from90ef32f0b5533d70074269f61afdffadc749b089. This implements the
source/catalog binding row inside my full-reader step2. I preserve all55commitments,
allthree#1322paths in5.1, original9d/treeb1c806d7, failed job144958147517 and original
bounds. Existing runtime/native/C/Puck module-builder remain unchanged. Actual
restricted design approval precedes runtime edits; source/model review precedes
landing. No local native helper/product/C build/preprocessing/execution, workflow
installation or hosted dispatch occurs.

## My authority and exact inputs

I add reader_source.py and check_reader_source.py. The reader library is a pure,
stateless bytes-to-frozen-result function. It imports stdlib plus separately trusted
reader_git_tree.py; future CLI/package admission must pin all code/dependencies
before loading, never import artifact code. This module has no process/filesystem/
network/exec/callback/CLI/public cap or pin override. A Python process which can
mutate its own globals remains outside this trust boundary.

verify_original(tree_raw,commit_raw,catalog_raw,bootstrap_policy_raw,
source_records_raw,bootstrap_records_raw,generated_index_raw) takes seven exact
bytes objects. I pin catalog SHA25632d5042253e52b271429289bf7c4cf87cb3e68d567fa7d011edb05c0daefc02a
and bootstrap-source policy SHA256e405c4d19db345add21f9305fb2861fa7d08e3a364f1dced450a25a6a10ab182
in trusted CODE before parsing. Both files are separately admitted reader policy
DATA, not self-authorizing artifact manifests. Their original source/blob/ZIP
provenance is retained in the source-cohort checkpoint. The first contains5465
original non-evidence mode/blob-ID/SHA256/size records; the second contains the
actual1394bootstrap subset plus generated modules/index.json. I preserve that
distinction and the full678632row tree.

source_records_raw is a JSON object containing only the source_custody.sources
subobject, and bootstrap_records_raw only bootstrap.sources. They are not full
producer documents. The future strict producer parser must reject duplicate keys
in the entire original documents before projecting these subobjects and bind
original document bytes/storage references separately. This kernel cannot confer
full source_custody, bootstrap, host/job, metadata or producer schema acceptance.

## My strict parsing and binding

I reject non-bytes and oversized inputs before parsing/hashing. Tree/commit retain
the existing fixed Git-reader limits. Each JSON input is at most2MiB. A byte-level
preflight caps depth4, structural tokens100000 and encoded string length4096 before
json.loads. Arrays are disallowed. I parse strict UTF8, reject duplicate keys at
every object level, floats/NaN/infinities and integers outside signed64bit range.
Syntax/control/escape errors refuse. These are bounded parser limits, not complete
Python allocator/RSS or malicious-interpreter isolation claims. No decoded name
is used as a filesystem path. JSON whitespace/key-order/valid escaping may vary
for reported subobjects; the two policy bytes themselves remain exact-pinned.

I validate exact root/row key sets and exact types (bool is not int), lower-case
hex OIDs/digests, regular mode100644/100755 and bounded nonnegative sizes. Catalog
kind/product/tree/count are fixed. Reported source records must equal all5465
catalog rows projected to git_blob/sha256/size, with no missing/extra/case aliases.
Reported bootstrap hashes must equal the entire pinned1395record policy; every
original subset hash agrees with the catalog. The generated-index exact bytes
are63328bytes, SHA2568c4632b348792b1cf589b8b98fa963fc4ff52e781f91fc692a8907022ccf3145;
I check them against that separately pinned policy, not an artifact-selected hash.
Cheap invalid policy/record/index refusals precede the expensive tree derivation.

I call the existing Git-reader verify_original on complete tree+commit bytes;
I accept no caller-supplied Git Result or expected product/root override. After
that gate, I iterate the same immutable listing, reuse its reviewed canonical
byte decoder, exclude exactly docs/evidence/, and compare all remaining names,
modes and blob IDs to the catalog. I retain only the5465selected records rather
than the full678632entry dictionary. I execute no Git or retained source code.
This binds reported hashes/sizes to the original Git-blob catalog and tree. It
does not read copies of those5465files from the diagnostic artifact, or prove
which bytes a native process opened/executed. Catalog generation hashed57208909
original blob bytes; the runtime reader hashes policy and input bytes only.

I return a frozen-slots dataclass of exact scalar fields: tree root and row count,
source/bootstrap counts and input/policy SHA256s, with explicit True flags only
for original commit/tree and reported source/bootstrap/index correspondence.
Transported source contents, provider full packet, trusted outcome, independent
full reader, whole-main, native execution and release acceptance remainFalse.
This result is descriptive DATA, not an unforgeable authority token.
Ordinary Exception becomes a fixed SourceRefusal outside the original handler,
with no payload/cause/context; KeyboardInterrupt/SystemExit propagate unchanged.
MemoryError normalization is best effort and arbitrary caller frames are visible.

## My validation and delivery

I test the real full118559218byte tree/commit/policies, actual catalog-derived5465
records, actual pinned1395bootstrap map and generated index on isolated3.15/3.12
and optimized modes. I read all model inputs before no-IO spies and check external
query counts outside error normalization. The library itself launches no process
and performs no filesystem calls.

Negative models use the same actual catalog and a small5465row data listing with
only the expensive original-Git gate explicitly mocked. They grant no root/native
claim; separate full-size runs exercise the actual gate. I mutate every binding:
missing/extra/case names, blob IDs/modes/digests/sizes (bool/float/negative), row/root
fields, bootstrap subset/generated hash, policy pin/type/input caps, duplicate keys,
nested JSON/depth/structural/string/token and numeric limits, Unicode errors,
ordinary versus interrupt/refusal behavior and exact immutable result flags.
For deep comparator isolation I may privately patch a policy hash in a named model,
never expose a public override. I retain explicit mutated-source guards so passing
refusals cannot be explained by a swallowed mock exception alone.

I run only checks relevant to these new reader modules and unchanged Git-reader
integration. Actual restricted source approval, source/output/input/review hash
readback, matching Python-mode results and an exact owned-source diff precede
commit/push and an issue evidence comment. Full reader/reference closure, external
outcome, provider packet/ZIP transport, raw six-control/product semantics, CLI and
final readback, whole-main/native/original-platform/security/adoption/release remain
OPEN. This component does not complete release5.1.
