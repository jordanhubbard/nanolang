# My trusted entry startup and boundary corrections

I preserve both design reviews and both plans. This file controls their remaining
ambiguities. I have written no entry runtime code. My source/model scope and all
separate launcher, reader, whole-main, native and release gates remain unchanged.

## My first instructions and diagnostics

My first import is the built-in sys module. Before any other import or output, I
check the actual isolated, no_site, no_user_site, ignore_environment,
dont_write_bytecode and safe_path flags are 1, optimize is 0, inspect and interactive
are 0, and site is absent from sys.modules. A failure raises SystemExit(70) with no
message, before any admission IO or stdlib import. This silent startup refusal is
an explicit exception to my later fixed diagnostic text. I do not claim that an
already compromised Python executable or preloaded module state is isolated.

After that gate I import the built-in posix module, available on both my Linux
model host and intended Darwin host, and use its write function (the same native
primitive exposed by os.write) for all diagnostics. I assert posix is in
sys.builtin_module_names before that import. Its loader is part of my externally
trusted interpreter, not a file on sys.path. If it cannot load, I silently raise
SystemExit(70); I never format that import error. This makes the fixed writer and
sys.excepthook available before importing ANY file-backed stdlib or local code.
My writer loops over short writes of literal bytes to FD2; nonpositive, non-int
or excessive write counts stop it. It catches BaseException only around that
write loop, never formats an error, touches no Python output buffer, and never
calls an exit primitive. I leave no diagnostic text for shutdown flushing.
Only the static help path may use argparse stdout; it has no custody claim.

All subsequent stdlib imports, main-thread/active-count checks, canonical __file__/
sys.path checks, CLI parsing, bootstrap snapshot/hash/compile and bundle work are
inside the one outer main try. I check sole Python main-thread identity and count
using threading after the flag gate has made ordinary stdlib import safe. I then
use os/Path to reject any sys.path entry resolving to my entry directory or cwd,
and require absolute canonical __file__ named observer_entry.py. The requested
order 'sys only, then threading and resolved path checks, then stdlib imports' is
not implementable with sys alone; the flags-before-imports and builtin-writer
sequence supplies the intended protection without claiming that impossible order.
I install no OS signal handlers, start no thread and mutate no environment.

The outer handler has initially empty fatal/interruption tuples. After bootstrap
load it retains that actual FatalBoundaryFailure class. After controller load it
retains registered interruption classes. Handler order is actual fatal re-raise,
KeyboardInterrupt -> literal130, actual registered interruption -> literal128+s
(strict plain int HUP/INT/TERM, invalid70), ordinary Exception -> literal70.
Parse refusal is a dedicated trusted Exception mapped2 with literal text. All
other BaseException propagates unchanged, including SystemExit and GeneratorExit.
I explicitly choose that rule: unexpected SystemExit(0) may yield outer status0,
so status0 WITHOUT the complete entry-ready receipt and independent checks NEVER
qualifies. CPython's special SystemExit message behavior remains outside my fixed
writer guarantee. My entry does not store, wrap, chain or replace caught errors.
My fixed excepthook receives but never examines its arguments. Mock fatal unwind
may perform only the existing bundle hook restoration/root-FD close, no recovery,
publication or second exit; real fatal os._exit never returns. I add no fallback.

## My closed execution regions

Region A is the trusted pre-bundle phase. It admits flags, imports stdlib, checks
thread/path/CLI, consumes the once-only attempt, snapshots/pins/compiles retained
bootstrap bytes and constructs VerifiedBundle. No core/owner/native code is loaded
and no owned action exists. The with machinery necessarily calls __enter__/__exit__
outside the stage API; these are explicit context-protocol exceptions, not owned
actions. The fixed outer handler also necessarily runs outside that API.

Region B is the with suite. Its only allowed Call forms outside stage callables
are bundle.call_owned_stage(...), and exactly one run.execute(archive=...,metadata=...,
job=...). I place every filesystem/os/Path-IO/json parsing/core/publication/
RestoredFiles/bundle.controller/load action in named stage functions or methods
passed to call_owned_stage. Stage results are assigned directly; no extra calls
are needed in the suite. Pure local assignments, literal dictionaries and attribute
reads are allowed. Function definitions are not executed actions: their bodies
are checked separately to ensure they are invoked only as a stage action, never
directly. No lambda action is executed while defining it. A source AST test walks
the actual with suite, excludes bodies of stage callable definitions, and refuses
any Call except those two literal forms. It asserts exactly one execute and no
nested entry stage wrappers; call-record tests independently require stage depth0
at execute entry and depth<=1 throughout. Helpers containing IO are reached only
inside those recorded stages. controller/load already verify disk internally;
one outer stage around each load is harmless.

Region C, after successful with exit on the success path, is exactly return0.
No publication, IO, cleanup, source query or acceptance upgrade follows it. Error
handlers and the standalone SystemExit(main()) launcher are explicit outer control
flow, not part of this success tail. I test these exact source shapes.

I capture from executed controller_owner.py records only, requiring actual type,
BaseException subclass, neither Exception nor KeyboardInterrupt subclass. The
current audited core has exactly one owner record (alias product_capture_ownership);
I require exactly one, fail closed on any graph expansion, and retain its module
record list. At registered-interruption handling I recompute the tuple purely
from those retained records; a changed tuple maps ordinary refusal70, without IO
or name matching. An unmatched foreign BaseException propagates. Real handlers
receive plain ints; IntEnum signums deliberately map70. A model may call the
actual _receive method with int(SIGTERM), with its clock modeled and no OS signal.
I make no physical-signal qualification claim from that test.

## My exact retained input boundary

Initial provider snapshots AND every post-body recheck use bootstrap.absolute_snapshot,
never core.files.snapshot. I compare bytes/SHA and the full file identity tuple
(dev,ino,mode,nlink,uid,gid,size,mtime_ns,ctime_ns), plus the recorded parent directory
identity (dev,ino,mode,uid,gid). I additionally re-stat the path and compare the full
file identity after the descriptor snapshot; I recheck canonical resolution and
owned non-GW parent custody. The bootstrap primitive enforces regular, one-link,
euid, non-GW file custody. The ZIP limit is exactly
core.admission.provider.ZIP_BYTES, length equals that pin and SHA equals
core.admission.provider.ZIP_SHA. Production pins remain unchanged.

The ZIP claim is precisely 'same file identity and bytes before and after the
body'. The unchanged body reopens the archive by pathname. I do not claim that
entry snapshots prove which bytes the body admitted, or rule out every transient
same-user/privileged race. Its frozen provider admission still checks the ZIP SHA
at the actual read. I retain the original initial raw ZIP and raw API bytes.
Metadata/job deep copies are bound by construction; compare their finite canonical
JSON serialization after body return to a fresh strict parse of initial bytes
so Python's True==1 numeric equality cannot hide type mutation. UTF8 strict decode,
no BOM/NUL/UTF16/32, duplicate/nonfinite constants and recursively nonfinite floats
including1e999 refuse. ValueError/RecursionError/UnicodeError yield ordinary fixed70.
Input swap/restore tests cover unchanged size/inode but changed ctime, and changed
content restored to initial bytes. Parent timestamps are intentionally not identity.

I manually parse exactly14 tokens against the fixed seven-name table. Every option
occurs exactly once, as --name VALUE. All argv text must encode strict UTF8 and
contain no control characters. No abbreviation, -h, --name=value, @file, positional
or extra option is admitted. Sole --help uses argparse only for static rendering,
add_help=False/allow_abbrev=False, color=False when supported by that interpreter.
Digests are exactly lowercase64hex. Parse errors never echo values.

I check read-only env/host/root/temp/disjoint prerequisites before any mkdir.
An absent .test_output is created exclusively with requested0700, then actual
canonical/euid/exact0700 checked, without chmod. Existing0755 owned/non-GW is valid.
After body I check free inodes>1000 at BOTH ROOT and output. I create entry-inputs
exclusively0700 and verify its mark before RestoredFiles. All three retained files
sit directly there, so RestoredFiles creates no subdirectory. I check its exact
mark and files after install, at readback and before ready publication. A narrow
umask or replaced/preexisting directory refuses. I build ready from finite fixed
fields only and normalize with allow_nan=False before unchanged publication.

The independent reader still requires actual trusted outer process/job0 plus all
retained custody bytes. A late __exit__ failure after ready publication gives70;
ready bytes alone do not qualify. All body false flags remain false verbatim.
No workflow, native/helper/C compilation/preprocessing/execution, main merge, tag,
adoption or release acceptance is authorized by this source/model entry design.
