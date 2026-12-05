# My trusted-entry controlling corrections

I preserve entry-plan.md and its actual first design review. This file controls
all ambiguities below. No runtime entry file exists yet. All original scope,
source/native boundaries,55commitments/three#1322paths5.1/Puck/product9d/deadlines
and separate launcher/reader/whole-main/native gates remain intact.

## My precise error and hook policy

The public CLI main catches, OUTSIDE the VerifiedBundle with block and in order:
1. The actual verified bootstrap FatalBoundaryFailure class: re-raise unchanged.
2. KeyboardInterrupt: fixed diagnostic, return130.
3. ControllerInterrupted matching isinstance against a tuple captured from every
   executed controller_owner.py module record while the bundle is active: accept
   only type(signum) is int and value in {SIGHUP,SIGINT,SIGTERM}; return128+signum.
   Invalid signum on a registered class maps70. Multiple private module instances
   are supported. No name matching, getattr-based spoof classification or graph
   unwrapping is used. A same-name foreign BaseException class is not matched.
4. Exception: fixed diagnostic, return70.
5. Every other BaseException, including UnclosedOwnership, SystemExit,
   GeneratorExit and foreign same-name classes, propagates. Never catch all of
   BaseException to turn it into an ordinary refusal.

The captured fatal class is available once bootstrap loads; the interruption
tuple is captured immediately after the actual controller imports its owner
modules, before any run. The entry uses only these retained classes after bundle
exit. The actual run imports no additional owner module afterward. The main
handler never queries a failed Git context, source files, errors' arbitrary attrs
or names. It reads signum only on a registered actual interruption class.
An interrupt with unresolved ownership is UnclosedOwnership inside an owned
stage, so the existing bootstrap policy terminates first. The call graph proves
every actual owned/native action is inside the body's _stage; only _guard/local
flags/return are outside. The entry adds NO fallback fatal classification and
NO second os._exit. It never calls hard_exit. Every entry action after bundle
entry uses call_owned_stage once, except pure local computation and the one
unwrapped FixedRun.execute. I enforce this by source-shape and call-record tests.

Before the first bundle stage I install a fixed-text sys.excepthook. It performs
only a best-effort write of a literal diagnostic, never reads/formats the exception
or its traceback/context/attrs and never exits. It remains installed for this
standalone process so an uncaught mock-only FatalBoundaryFailure cannot trigger
the interpreter's full traceback hook. Tests restore their own hook externally
after catching the exception. Failed diagnostic writes, including BaseException,
are swallowed ONLY by that tiny writer and cannot change the intended exit code.
This is not an OS signal handler; the entry installs no signal handlers, starts
no thread and never mutates os.environ. Actual real os._exit never returns, so
FatalBoundaryFailure is reachable only in mocked/impossible exit tests. On that
mock path, bundle.__exit__ may restore its import hook/close its root FD; those
are the only permitted entry-unwind IO besides the fixed hook text. No recovery,
second exit, publication or later action occurs.

Python treats SystemExit specially and can print its message without excepthook.
The entry does not format that message or catch it. Actual source has only the
trusted argparse help SystemExit0 path; every unexpected BaseException is a
non-successful outer outcome and never reader acceptance. I claim no arbitrary
Python isolation. Default OS termination/KeyboardInterrupt after owner handler
restoration remains unqualified. Code70 is ambiguous between ordinary refusal and
fatal bootstrap exit; status alone cannot identify a fatal cause. The independent
reader requires actual custody and outer status, not a claimed error class.

## My CLI and read-only preconditions

Check actual flags/thread before parsing or admission file IO, including --help.
Use argparse allow_abbrev=False, no fromfile prefix, fixed option set with every
required option exactly once. Each token form is --name VALUE; reject abbreviations,
--name=value, repeats, unknown options and positionals before parsing. Help is the
sole --help token, consumes no attempt and uses ordinary static help output.
Argument errors use a custom parser/error path with fixed text and exit2, never
echoing user values. Admission/runtime ordinary errors use70. No output/stage/
timeout/callback option exists. A valid positive parse consumes the process-global
attempt before any admission IO, and no later attempt can be made.

The executing entry/Python/stdlib remain externally trusted before Python starts.
Self-file/manifest equality proves same-run consistency only. Secure initial
bootstrap read uses canonical owned/non-GW root, regular one-link owned/non-GW
file, nofollow FD, bounded1MiB reads, stable metadata and final path resolution.
Compile retained bytes with optimize0/dont_inherit, not a disk-loader reread.
Bootstrap and entry must both be manifest data; no extra exec pin is added.

After controller load, BEFORE mkdir, call core.admission.admitted_environment on
the unchanged actual environment and core.admission.host_identity. Require fixed
canonical ROOT/current-UID/non-GW, canonical existing owned/non-GW RUNNER_TEMP,
and the body output neither inside nor an ancestor of bundle or RUNNER_TEMP.
No GIT_* or NANO_SHADOW_* redirection is inherited. A toolchain provisioning
record remains the existing prepare requirement; entry does not provision it.
Source-model parent creation can succeed with fake native run, but a real missing
.test_output cannot magically satisfy the later selected-toolchain requirement.
The parent is then canonical owned/non-GW or created0700; record and recheck its
dev/ino/mode/uid/gid, permitting existing0755owned. I preserve the default signal
handler requirement of the concrete owner and all environment continuity checks.

## My input/readback precision

All three provider paths are canonical absolute regular one-link owned/non-GW
files, distinct paths/inodes, outside the bundle root and the fixed run output
(and outside any entry-inputs destination). Reject any overlapping/hardlinked input.
Strictly UTF-8-decode API bytes; reject BOM and UTF16/32, duplicates and nonfinite
constants. Recursively reject nonfinite floats after parsing (including1e999).
Both roots must be dicts. Make independent deep copies for FixedRun.execute;
compare those passed copies with fresh parses of the initial retained bytes after
normal return, then recheck the actual input files' bytes/identity. Mutation by
the frozen provider or filesystem therefore refuses. The ZIP is still bounded,
exact original bytes/SHA; a model may explicitly substitute pins in its fake core,
never alter production constants. No original provider assertion is replaced.

After body normal return, validate/read back the actual envelope and false flags
without upgrading it. Explicitly create output/entry-inputs with mkdir0700,
exist_ok=False, then check canonical nonsymlink/euid/exact0700, record its directory
mark and only THEN construct RestoredFiles. Write ZIP/metadata/job as0600 with
exclusive writes and existing exact file verification. Recheck directory mark,
parent, source, original files and all retained bytes at readback and immediately
before ready publication. A narrowed umask leading to non0700 refuses. Preexisting
or replaced entry-inputs refuses. The current f_favail>1000 floor is required for
collection; this establishes no global storage-health claim.

The entry-ready record uses distinct entry-level fields
entry_bootstrap_snapshot_matches_verified_bundle=True and
entry_file_snapshot_matches_verified_bundle=True, scoped to same-run consistency.
The body envelope's retained_bootstrap_bytes_bound_to_executing_bootstrap=False
and complete_transitive_inventory_proved=False are carried verbatim, never patched
or upgraded. The entry record contains only fixed references/digests/counts/
identity, pending outer exit/independent readback and false acceptance flags.
No field claims a future return or process exit already happened. Return0 only
after successful with exit as well as final publication/readback. A __exit__ error
after entry-ready bytes exist uses the same outside fixed-text handler and70;
those bytes remain non-authoritative without actual trusted outer process/job0.

Tests cover each handler order/foreign class/bad signum/write failure and no
second fatal exit; fixed hook behavior; post-publication __exit__ failure; exact
CLI/help/duplicate/abbreviation refusal; input encoding/1e999/mutation/overlap;
parent and retained-dir UID/mode/umask/replacement; actual bootstrap bytes/roles/
module identity and once-only run with all native/process/exit effects modeled.
All original entry-plan guards and separate full-reader/whole-main/native/tool/
config/SDK/workflow/release obligations remain. Source/model success alone cannot
satisfy those gates.
