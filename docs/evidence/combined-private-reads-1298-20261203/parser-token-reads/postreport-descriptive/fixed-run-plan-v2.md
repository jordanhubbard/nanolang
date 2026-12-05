# My fixed run body: controlling decisions

I preserve fixed-run-plan.md and its actual first design review. This correction
controls every ambiguity below; all original scope/nonexecution boundaries and
remaining whole-entry/admission/reader/native/workflow gates stay in force.

## My early manifest admission and retention source

Step0 is the first boundary action, before output creation, Git module load or
Git/context/prepare calls. I use the ACTUAL bundle._manifest_raw (bytes),
bundle.expected_sha256 (the externally supplied digest) and bundle.verified_bytes.
Private registry/raw access is explicit, as with GitContext's _modules access.
I parse the exact raw body with core.product.phase.unique_object, require its
SHA256 to equal expected_sha256, schema1, entry native_controller.py, sorted
unique python_files and exact files metadata. I require the bundle's raw snapshot
names/code role sets to equal the declared sets; no second invented inventory.
I cross-check each declared body size/SHA against verified_bytes. Count<=512,
file<=16MiB and<=RestoredFiles.MAX_FILE's1GiB, total<=128MiB, every name matches
[A-Za-z0-9_][A-Za-z0-9_.-]{0,199} and is not dot/dotdot. Any zero-length body
refuses here. These are pure in-memory checks after the boundary's existing disk
custody check; Git and prepare must both have zero calls for an empty-input test.

observer_bootstrap.py is required in files and forbidden in python_files:
it is already trusted by the launcher and retained only as data through this
hook, not scanned/executed by its own restrictive importer. observer_run.py and
main_git_context.py must be code roles. The core controller must be the sole
executed matching module object; this FixedRun's class must belong to the sole
executed observer_run module. No already executed Git-context module is allowed.
The known fixture floor is91files/27Python roles/42actual module instances; the
bootstrap is additional data, never an extra imported instance. This is a known
floor, not complete transitive closure. The future launcher must externally pin
the changed bootstrap before any execution; listing it as data does not do that.

After prepare I retain only those already admitted nonempty bytes under
output/verified-bundle/files/<flat-name>, plus output/verified-bundle/manifest.json
and inventory.json. The directory must be absent and is distinct from
output/fixed-preparation and its inputs tree. RestoredFiles exclusively writes
ALL files with mode0600 including code roles and the manifest; the inventory is
published/read back with mode0600. Inventory is fixed schema: external digest,
manifest body size/SHA, sorted name/code-or-data/size/SHA/relative destination.
I recheck original bundle custody, retained bytes/identity/mode and inventory
readback after installation and before the final envelope. No recursive collection
or undeclared developer receipt/capture scan exists. All bytes are bounded before
prepare, not first discovered during this retention step.

## My exact fixed paths and calls

O = admission.ROOT/'.test_output/postreport-descriptive-native', fixed and fresh.
Its parents must be canonical non-symlink directories; O is disjoint from bundle
root and RUNNER_TEMP. I do not accept an output override. Layout creation is a
separate post-step0 action. P = O/'fixed-preparation', absent for prepare.
C = O/'controls', R = O/'resources', D = O/'documents'; these parent directories
are created exclusively once. Each native control creates its own absent child:

| label | exact call | output | resource dir |
|---|---|---|---|
| live | core.live_fixture_control(context,path) | C/live | R/live |
| wrong-parent | core.identity_fixture_control(context,path,kind='wrong-parent') | C/wrong-parent | R/wrong-parent |
| nonfatal | core.identity_fixture_control(context,path,kind='nonfatal') | C/nonfatal | R/nonfatal |
| alarm | core.alarm_fixture_control(context,path) | C/alarm | R/alarm |
| forced | core.forced_fixture_control(context,path) | C/forced | R/forced |
| held-writer | core.held_writer_control(context,path) | C/held-writer | R/held-writer |

The source body constructs these literal closures; callers provide no stage list,
lookup name, dispatch callback, output override or alternate product. Pre-existing
C/<label> refuses before the native action even with a modeled stub. Each returned
kind and identity control label must match this table. Unknown/missing top-level
control keys or non-false legacy claim flags refuse. Expected extra keys are
control for both identity results; contract for alarm/forced/held; forced also has
attach_or_suspension_established=False and kill_causation_established=False; held
also has kill_causation_established=False and kernel_delivery_bound_established=False.
All retain remaining_matrix_not_qualified=True; I do not rewrite those component
flags into completed native qualification.

For product I create O/'single-product' exclusively first, with observer/ and
product/ still absent; refresh uses R/product. Exact call:
core.product.capture_product(root=core.admission.ROOT,output=O/'single-product',
 expected_image=context['provider']['images']['nanoc_c'],
 query_executable=context['helpers']['query_identity']['path'],
 environment=context['toolchain'].environment).
I require these context fields and actual environment continuity. The outer
product authorization is consumed immediately before that one boundary action;
a pre-action failure can consume authorization without Popen. There is no retry.
Successful product return requires exact component kind, product_capture_data_valid,
attempt_count==sample_attempt_count==1, original300/10bounds, false descriptive and
all legacy forbidden claim flags. The component's not-yet-whole-main admission
flag remains True in its retained packet. Failure/refusal returns no final envelope.

## My boundary and prepared-state rules

Every run action is individually wrapped in EXACTLY ONE bundle.call_owned_stage,
including manifest preflight, layout, Git load/constructor/evidence/verify,
prepare, prepared_unchanged, resource refresh, retention, control, product and
publication. Boundaries are NEVER nested; execute itself is not wrapped by this
body. Each action closure contains only its one reviewed operation and local
validation, and no call_owned_stage invocation. Prepared/source/resource queries
still run outside all native owner intervals; a boundary does not construct or
own a process. I choose to wrap these source-only checks too so every exception
has the same actual fatal graph policy; this resolves the review's ambiguity
without weakening it into an unwrapped path. Source guard's bounded stdlib calls
remain explicitly unowned and require the future whole-main signal/cleanup review.

The forwarding method DOES accept a callable. The fixed body exposes no callback
parameter and constructs the closures itself. The exact global call_owned_stage
body, existing methods, scanner and all six exec pins stay byte-identical; only
the one-line forwarding method is added. Tests compare the exact source removal
inverse and exercise the actual method/global policy with private fatal classes,
not an impostor class. A GitContextRefusal with a suppressed __context__ pointing
to an actual UnclosedOwnership must trigger mocked os._exit and no later action.
No recovery/finalization/publication is attempted after any ordinary/strong error;
a finally changes only the in-memory incomplete flag. Real os._exit never returns.

The first prepared_unchanged return is a normalized independent JSON snapshot B,
not the mutable context. I require its observer/helpers to equal normalized
context observer/helpers. Every later prepared_unchanged result AND every returned
control prepared_context must equal B. I store B once in D/prepared.json and
reference it; control documents retain their own unmodified prepared_context too.
No mutable object alias can advance B. I separately preserve prepare's retained
source/provider/restore-intent/resource/tool/helper/dependency records through
its existing verified custody; they are not replaced by a new attestation.

## My exact resource refresh

Before each control and the product, sequence individually bounded actions:
Git.verify -> core.prepared_unchanged equality -> fresh resource refresh -> action.
For refresh require R/<fixed-label> absent, create it0700, then call EXACTLY
context['source'].binding.guard.admission(context['source'].root,R/<fixed-label>).
This is the same frozen function as prepare, through its already pinned command
adapter. I retain its original full source in fixed-run-frozen-resource-policy.py.txt
(SHA889be5cb...), as developer proof, not part of the runtime Git projection.
No native owner is alive here. Any assertion/read/publication/guard error aborts.
I snapshot admission.json using core.files.snapshot with1MiB cap and preserve its
bytes/metadata/hash. The baseline is the already retained original resource JSON
in context['retained']['documents']['resource-admission']; require it is valid too.

Dynamic free bytes, available memory and vm_stat are NOT byte-equal across time.
Instead baseline and every fresh document use the same exact schema/policy:
disks list in order [source.root,actual RUNNER_TEMP,'/tmp'], each row exact
path/free/total, typed nonnegative ints, total>0, free>=20GiB and free/total>=.10;
Darwin memory exact MemTotal/MemAvailable/vm_stat/page_size, typed ints and report
string, total>0, available/total>.10. These are the frozen function's actual
thresholds. I compare ordered paths and schema with baseline, not fluctuating
measurements; every fresh output hash is recorded in the envelope. I re-read
its snapshot custody before final publication. I also enforce the already ordered
>1000 free-inode floor on the output filesystem before source retention and each
new artifact/control/product collection, using statvfs; this is not a global
storage repair claim. I do not launch a probe helper for these OS metadata reads.

## My publication, privacy and tests

I normalize documents by bounded JSON serialization/unique-key parse before the
first publish (copied value, no original aliases). 'Canonical' means the existing
publication module's exact json.dumps(value,indent=2)+newline insertion-order
format, not sorted-key universal canonical JSON. The retained control docs may
contain admitted job/host/source identity, as they already do; they never contain
the complete environment or raw Git results. I intentionally retain those admitted
identity fields. The envelope contains fixed references, stage labels, counters,
public Git projection, resource hashes, B's document reference, manifest inventory
and explicit false claims, with no arbitrary context/env/error object dump.

Each D/<label>.json and D/product.json uses existing new-only publication/readback
with64MiB cap and exact relative path/bytes/SHA references. Before the final envelope
I read back ALL documents, resource snapshots and source-bundle custody again.
The final O/run-envelope.json has fixed kind/classification
fixed_run_completed_pending_independent_readback; all descriptive/interior/cost/
speedup/original/adoption/release flags stay false. execute returns only an envelope
and clean storage receipt after final readback; the future trusted entry must bind
actual normal return/exit separately. Partial/failed publication never completes
run state even if final bytes remain. No file alone establishes completed run.
A failed Git context is discarded, not logged/inspected/reinitialized.

Tests add every review-requested isolated case: empty input before Git/prepare,
bootstrap code role refused by actual bootstrap pre-admission, wrong control kind
or identity label, pre-existing control output, each fixed resource path/call and
schema/threshold/refused/readback failure, per-action direct/wrapped fatal and no
later phase, malformed result/false claims, source/retained bytes mutation and
partial final publication. Bootstrap's own scanner may reject bootstrap-as-code
before FixedRun is constructed; that is an acceptable earlier refusal, recorded
honestly. Actual forwarding/global fatal semantics run with exit mocked. No native
or real Git/process/signal runs. Current API source audit is developer evidence,
not proof of normal native closure or complete inventory. Implementation/source
review and all previous whole-entry/admission/reader/native gates remain open.
