# My final entry execution shape

I preserve V1 through V3 and their actual reviews. This file controls their
remaining ambiguities. I have not written observer_entry.py. I preserve all
existing runtime files, original gates and source/model-only authorization.

## My startup descriptors and explicit residuals

After sys-only version/flag checks, I require Python>=3.11, explicit builtin-name
membership for posix and _thread, then import only those two builtins. Version or
attribute failures silently raise SystemExit(70); I use no assert. Before any open
or buffered IO I require posix.fstat(0), fstat(1), fstat(2) to succeed. I additionally
require descriptor2's mode kind to be FIFO, character device or socket, using the
integer mode mask0o170000 and kinds0o010000/0o020000/0o140000. A regular-file stderr
is deliberately refused silently70, including a file anywhere in my source/input/
output trees. I cannot write a later error into an initially closed-and-reused2:
that startup stops before opening anything. I retain the FD2 (dev,ino,mode,rdev)
mark and the fixed writer checks it with posix.fstat immediately before each write.
A missing/replaced descriptor suppresses diagnostics. I do not close/dup/reopen2.
Concurrent malicious replacement after that check is an explicit same-interpreter/
same-user residual, not a Python sandbox claim. Models test closed/reused2 and
changed2, with no diagnostic reaching a custody file. The earlier tiny writer
prototype is evidence of unbuffered write behavior only, not this new FD gate.

Before file-backed imports I additionally require sys._current_frames() to have
one key equal to _thread.get_ident(), _thread._count()==0, and every sys.path entry
to be an exact nonempty absolute str beginning '/'. I then install the fixed hook
and import the remaining stdlib under the outer handler. The later threading and
resolved Path checks still run. Builtin loader failure is a silent70. Trusted
Python/POSIX internals and preloaded modules remain external prerequisites.
I make no raw-thread race or planted trusted-prefix isolation claim.

I accept and record the ancestor rename/swap-and-restore residual. File/parent
identity checks do not prove ancestor continuity or rule out transient same-user/
privileged changes. I add no ancestor-chain requirement. The ZIP claim remains
same identity and bytes before/after the body, whose own provider SHA admission
is unchanged. Metadata/job comparisons recursively require exact builtin JSON
value types before finite canonical serialization; subclasses refuse.

## My with suite, without implicit computation

The exact with suite has nine statements:

    bundle.call_owned_stage(state.admit_roles)
    bundle.call_owned_stage(state.load_controller)
    bundle.call_owned_stage(state.prerequisites)
    bundle.call_owned_stage(state.admit_inputs)
    bundle.call_owned_stage(state.parent)
    bundle.call_owned_stage(state.construct_run)
    state.result = state.run.execute(archive=state.archive,
                                    metadata=state.metadata, job=state.job)
    bundle.call_owned_stage(state.finish)
    bundle.call_owned_stage(state.ready)

Every entry stage returns exactly None; no stage result is computed on in this
suite. The returned core module and FixedRun instance are stored internally by
the stage into the entry's own state object. I deliberately do NOT require those
objects themselves to be recursive builtin JSON: the actual verified FixedRun
constructor must return a FixedRun, and bundle.controller returns a ModuleType.
They never travel through or get interpreted as stage-result data in the suite.

The state object is exactly the trusted entry's own class, created before the with
block, never passed to core/owner/native/run code. Its class has no descriptors,
properties, inheritance override, __getattr__, __getattribute__, __setattr__,
__getitem__, __iter__ or other custom implicit execution. Its plain attributes
are assigned only by trusted entry methods. Its run is the exact verified class
instance constructed under a stage, whose existing _guard binds the sole actual
run module and sole actual controller object. The bundle is the actual verified
bootstrap class instance. The AST test pins these construction sites/classes and
this full nine-statement suite, including exact stage names/order, keywords and
attribute paths. No arbitrary stage-produced object's attribute is evaluated.
state.result is assigned directly without destructuring or truthiness and is
interpreted only inside finish's owned stage. Metadata/job passed by plain state
attributes are exact builtin JSON values validated earlier inside admit_inputs.

I reject every other suite node/statement: no Compare, BoolOp, IfExp, Subscript,
JoinedStr, comprehension, AugAssign, Delete, Await, Yield, Starred, Lambda, loops,
ifs, context manager, arbitrary Attribute or arbitrary Call. Negative AST fixtures
mutate every listed kind and the final ready stage/order. I also reject any custom
implicit-method/descriptor definition in the entry state class and any return
expression other than None in stage methods. Call-record tests require actual
entry stage depth<=1, zero depth on the sole execute, and no subsequent stage on
any failure. Calls made WITHIN trusted stage helpers are already inside the one
boundary, not subject to this suite-only syntax whitelist. No recursive builtin
return restriction is falsely applied to bundle/run APIs inside a stage.

The context protocol __enter__/__exit__ and outer handlers remain explicit
exceptions outside the suite. The successful post-with tail is exactly return0.
ready is the final suite statement; it invokes no foreign/core code AFTER clean
publication/readback except its pinned custody helpers and source checks. On
normal __exit__, bootstrap performs only its own pinned source check/import-hook
restoration/root-FD close. An Exception there maps fixed70; KeyboardInterrupt130;
unexpected BaseException follows the explicit propagate policy. SystemExit(0)
from foreign code cannot run in a later entry stage, because there is no such stage.
Any unexpected SystemExit still requires actual independently checked custody;
status0 alone never qualifies. I claim no protection against arbitrary mutation
of trusted code objects in this shared Python interpreter.

## My source pins and exact handler order

The trusted pre-bundle region has exactly one exec(compile(retained_bootstrap_raw,
real_same_root_filename,'exec',dont_inherit=True,optimize=0),private_module_dict).
An entry-source AST receipt pins that pair's normalized node hash and the origin
of retained bytes. There is no additional exec pin inside the restrictive bundle
hook because the entry/bootstrap remain externally trusted data roles. I snapshot
the external manifest BEFORE compiling bootstrap, bounded1MiB with the same initial
secure nofollow/stable-owned-file algorithm, compare its external SHA, and retain
those bytes. Once the actual VerifiedBundle exists, its _manifest_raw equals my
initial retained manifest bytes and verified_bytes('observer_bootstrap.py') equals
my compiled snapshot bytes. Initial root/file marks and the same-run entry digest
are checked as planned. These do not establish pre-execution entry trust.

My outer handler order is actual captured FatalBoundaryFailure re-raise unchanged;
KeyboardInterrupt ->130; actual captured registered interruption ->strict int
128+s or70; dedicated ParseRefusal ->2; ordinary Exception ->70. The initially
empty and later retained tuples are looked up at exception time, not captured
into except defaults. UTF8 argv encoding failures are recorded as a bool within
the encoding except block; ParseRefusal is raised AFTER leaving that block, so it
does not acquire the encoding exception as __context__. No caught exception is
stored/chained/formatted/wrapped. Handler binding to error is used only for actual
registered interruption.signum; the fixed hook never reads its arguments.

Interruption classes deliberately come from private bundle._modules executed
records, with all V3 exact type/subclass/one-record checks. At interruption handling
I recompute only from the retained record list and compare tuple identities. A
rebound class/changed executed flag/record expansion maps fixed70, never a new
classification/exit. The actual FatalBoundaryFailure clause stays first even if
those retained interruption records are changed; it never performs this query.
A plain actual handler int maps correctly; IntEnum deliberately maps70.

Only sole --help may use static argparse stdout; its final process status is
outside the fixed custody exit map (a closed stdout may yield120). It consumes
no run and never qualifies any receipt. Startup invalid-FD/flag/thread/path and
regular-file-stderr refusals remain silent70 before admission IO. All later fixed
messages use only the checked unbuffered FD2 writer. No retry, recovery, fallback
fatal exit, workflow/native execution, altered deadline or release approval follows
from these source/model contracts.
