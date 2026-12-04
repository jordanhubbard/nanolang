# My corrected bootstrap and fatal-entry design

I continue #1298 from 678dc8b5a81920e94bf4cb56275a89c7368d1878.
I preserve the rejected first design and its actual review. I implement only the
verified bootstrap and fatal-stage prerequisites here. The fixed complete main,
independent reader, CLI/workflow and native admission remain separate open work.
I change no existing runtime, product, C, inverse, assertion or deadline.

I preserve these commitments:

- My original product is 9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3.
- Puck retains module_builder.c ownership.
- All 55 commitments and all three #1322 paths remain in 5.1.
- No native/C helper or product is built, preprocessed or executed locally.
- No workflow is installed and no hosted attempt is dispatched.

## My trust root and input scope

The future launcher must already trust Python/stdlib and observer_bootstrap.py,
and supply an independently reviewed external manifest SHA256. A manifest cannot
authenticate itself, establish review or verify code already executed. I add no
CLI and grant no execution approval. My stdlib-only VerifiedBundle requires the
main thread, one Python thread, real -I -S -B flags and optimize=0.

The manifest covers only the flat bundle directory. Repo-root scripts
scripts/ci_select_capture_clang.py, scripts/ci_current_emitter_cpu.py and
scripts/ci_selfhosted_compound_audit.py, Git, compiler/tools/SDK and their executed
code need separate source/tool admission bound by whole-main. The existing
native_controller Toolchain exec and provider-binding exec/compile paths remain
that separate admission boundary. This component never claims their bytes.

My exact schema is {schema:1,entry:'native_controller.py',python_files:[sorted
unique basenames],files:{basename:{bytes:integer,sha256:lowercase64hex}}}.
Entry must be in python_files, which must be a subset of files with .py suffix.
Only python_files may execute through the verified loader; other .py inputs are
proof data. I reject duplicates, bool numbers, unknown fields, invalid names,
noncanonical paths and wrong hashes/counts. Limits are 1 MiB manifest, 16 MiB per
file, 512 files and 128 MiB total; these are memory bounds, not native admission.

I require these proof inputs before importing any local code:

- death-sampler.before-forced.py.txt
- fixture-checks.before-alarm.py.txt
- observer-file.before-alarm.py.txt
- observer-file.before-forced.py.txt
- product-controller.before-alarm-launch.py.txt

This is a known floor, not a complete transitive data claim. The actual current
inventory audit finds 88 known inputs / 1,157,969 bytes and all 25 loaded Python
files. Final reviewed manifest selection must establish full required inventory.
I verify all declared bytes first with bounded no-follow/nonblocking/CLOEXEC
regular one-link, owner/mode, stable fstat identity/size/timestamp reads. I bind the
root directory and external manifest too; each FD closes on failure. Root and
manifest parents must be canonical. I do not check every ancestor's owner/mode;
ancestor rename and adversarial same-uid writers remain explicit limitations.
Pre/post snapshots are custody observations, not isolation or proof of bytes used
by unhooked readers. The expected digest still anchors the initially read bytes.

I retain verified raw bytes and fingerprints. verified_bytes(basename) returns
those immutable bytes, never a fresh disk read. verify_disk compares current
bytes and metadata to the initial snapshots, including root and manifest identity.
Existing runtime data reads are NOT redirected: observer_paths and approval JSON
reads, sample_report binding reads and repo-root script reads are unhooked.
Whole-main must use verified_bytes or explicitly bracket and bind those reads;
bracketing still does not prove isolation from a hostile writer. I retain this
as an open gate and never describe the bundle as all bytes actually used.

## My verified imports

Before the first local import I AST-scan only python_files. I refuse direct
imports of spec_from_file_location, machinery/disk/extension loaders, ctypes,
nonstdlib or local bare/relative imports, and direct eval/__import__/exec/compile
bypasses. I permit only the six exact AST-hash-pinned exec/compile call sites
already in native_controller.py and provider_binding.py, explicitly outside the
flat-loader guarantee and subject to separate admission. My scanner is a bounded
check of direct syntax, not a proof that arbitrary Python cannot bypass a hook.
The manifest digest and actual source review remain the code authority.

One non-reentrant context owns importlib.util.spec_from_file_location. Requests
accept os.fspath Path objects but only declared local .py paths and ordinary
loader arguments; external/custom/package/__main__ requests refuse. A ModuleSpec
has has_location=True. Its loader compiles retained verified bytes with optimize=0,
never disk/pyc. I preserve real __file__, add no sys.path or sys.modules aliases,
and create a fresh module for EVERY request, preserving current private classes.
I retain even partial module instances, cap them at 256 and reject active file
recursion. The actual-current test requires 40 instances from 25 files; changed
counts require explicit review. My top-level load/controller verifies disk after
nested imports before returning. controller also checks every observer_paths
path belongs to the already verified manifest. Neither replaces pre-import review.

The hook stays active for lazy imports. Cross-thread use, reentry, hook replacement
and inactive/closed use refuse. Context exit restores the exact original hook and
closes its root FD, preserving an earlier exception and bounded secondary cleanup
failure. No existing observer module launches native work at import. Tests verify
that invariant for the actual current graph with process-launch functions blocked.

## My fatal stage boundary

call_owned_stage checks active custody before and after the action. The action's
own reviewed contract MUST close its OwnedPump before returning normally. I do
not enumerate owner instances or claim that this helper detects a violated normal
return contract. A post-action custody failure is ordinary-but-abort. The future
fixed main must abort on every ordinary refusal, ControllerInterrupted and
KeyboardInterrupt, and must not catch BaseException around call_owned_stage.

For a raised exception I obtain the actual UnclosedOwnership classes from all
loaded verified controller_owner.py instances. I inspect the exception's real
cause/context and BaseExceptionGroup member descriptors with iterative DFS,
visited/active sets and a 256-unique-node bound. Shared DAG references are valid;
a genuine active-path cycle or bound/type/classification error conservatively
takes the fatal path. Any actual owner-class or subclass match is fatal; foreign
same-name classes are not. This changes no private-module exception identity.

I latch the bundle fatally BEFORE calling os._exit(70), looking up os._exit at
CALL TIME. I retain the exact top error, nested ownership error, modules and any
classification failure until exit. I perform no formatting, publication, further
cleanup, context exit or next action on that path. Real os._exit discards Python
memory; it publishes no new evidence and abandons any still-live children to
external job cleanup. Existing component files may survive, but this helper makes
no new durability, child-termination or native acceptance claim.

If mocked os._exit returns or raises, a dedicated BaseException retains primary,
matched error, classification and exit failure. The fatal latch never clears;
later load/controller/call_owned_stage uses of the SAME bundle cannot run an
action, even if a broad test catch swallows that exception. A new bundle is not
a recovery/retry permission; real exit cannot return and fixed main will not
catch BaseException. Ordinary errors without a fatal chain re-raise unchanged.

## My checks and remaining work

I test strict manifest/type/hash/path/inventory/bounds; symlink/FIFO/directory/link
and replacement/changed/unstable reads; full preverification before sentinel code;
retained-byte rather than disk/pyc execution; declared code/data separation and
AST bypass controls; nested missing/custom/cycle imports; real __file__, hook
restoration/reentry/thread/flags; fresh private class identities; actual current
40-instance controller graph with no launches; actual private refusal propagation;
separate verified owner copies/subclasses/impostors; cause/context/group/DAG/cycle/
bound cases; no context exit or second action before mocked hard exit; returned/
raised exit and permanent latch; explicit normal-return ownership assumption.
I use Python 3.15/3.12 with -I -S -B and optimized admission refusal, no real
os._exit or native/helper/product execution. Runtime checks use no assert.

I require corrected actual design approval before runtime edits and final source
review after tests and Git receipts. Whole-main data-read/script/tool/SDK/resource
admission, fixed controls/product sequencing, independent artifact readback,
CLI/workflow, real fatal-owner/native kernel/CLOEXEC/race/cancellation qualification
and every original emitter/platform/adoption/release gate remain open.
