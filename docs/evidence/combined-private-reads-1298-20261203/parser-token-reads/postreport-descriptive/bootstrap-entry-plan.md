# My verified bootstrap and fatal-entry design

I continue #1298 from678dc8b5a81920e94bf4cb56275a89c7368d1878.
I implement the first standalone-main prerequisites here; I do not claim that a
bootstrap component is the completed main or release. The full observer still
needs preparation/tool/SDK/resource fixes, fixed ordered native-control and
product orchestration, independent artifact readback, final CLI/workflow and
whole-observer implementation review before any native/hosted attempt.

## My trust boundary

My future launcher must already trust its Python/stdlib and this bootstrap entry
file, and supply an independently reviewed external manifest SHA256. A manifest
cannot authenticate itself, prove review, or verify code already executed. I do
not install a CLI, dispatch native work, replace the source owner or widen limits.
I preserve original product9d7ce352, Puck module_builder, all55commitments and all
three#1322paths5.1. I perform only Python/source/data/pipe-model checks locally.

I add observer_bootstrap.py without changing existing runtime/source inverses.
Its VerifiedBundle preflights a canonical absolute source directory, an external
canonical regular one-link manifest and expected lowercase SHA256. All operations
require the main thread, one Python thread and real -I -S -B / optimize0 flags.
My tests launch Python with those flags. Optimized mode must refuse admission.
The bootstrap uses only stdlib before verifying local inputs. Its minimal bounded
reader cannot import the existing file reader before that reader is verified.

My strict manifest schema is exactly {schema:1,entry:'native_controller.py',files:{
  basename:{bytes:integer,sha256:lowercase64hex}}}. Duplicate keys, bool numbers,
unknown fields, noncanonical/local path names, unreviewed source locations,
symlinks, nonregular/multilink files, foreign owners or group/world-writable
inputs refuse. Each file is at most16MiB,512files/128MiBtotal; the manifest is at
most1MiB. These are bootstrap memory bounds, not adopted native resource budgets.
I require the entry plus death-sampler.before-forced.py.txt and the four existing
before-alarm/forced siblings found by my bounded audit. The reviewed inventory
must include all actual code/data dependencies; these five are a mandatory floor,
not discovery of a complete closure. Future main must bind new evidence/checks.

I open the directory and files with no-follow/nonblocking/CLOEXEC flags, check
regular file/type/one-link/owner/mode and stable fstat identity/size/timestamps
around bounded reads, and close every file on failure. I bind the source directory
and external manifest too. I retain verified raw bytes plus custody fingerprints.
verify_disk rereads all inputs and manifest against the initial bytes/identity.
This is same-uid single-controller custody, not isolation from an adversarial
concurrent writer. The final main must refresh resources before native phases.

## My verified imports

A non-reentrant active context owns a temporary importlib.util.spec_from_file_location
hook. It accepts only ordinary loader requests for declared local .py basenames;
external paths, custom loaders, package paths and __main__ names refuse. I create
an importlib ModuleSpec with a loader that compiles the retained verified bytes
with optimize0, never a disk loader/pyc. I preserve the real __file__ path for
existing code/data guards. No sys.path edits or sys.modules aliases are inserted.
Every request creates a fresh module, exactly as the existing private loaders do;
I do not coalesce exception classes or monkeypatch their definitions. I retain
all loaded module objects and source/alias identities, including partial imports.
I bound module instances and reject direct recursive loading cycles.

My public load/controller operation verifies disk again after the complete nested
import returns, before returning its module. controller additionally requires
all paths from the actual observer_paths inventory to be declared and verified.
This post-import check is not a substitute for the reviewed pre-import inventory.
The context keeps the hook active for later lazy imports and restores the exact
original function on exit. Hook replacement, cross-thread use and reentry refuse.
Context-exit errors must not replace an earlier exception; I retain a bounded
secondary and restore/close resources. No local helper/product runs at import.

## My fatal boundary

call_owned_stage(bundle,action) checks active custody before and after an action.
On an exception it discovers actual UnclosedOwnership class objects from each
loaded verified controller_owner.py instance, not class names or foreign copies.
Subclasses match normally. I keep the exact exception, owner and loaded modules
strongly referenced and call os._exit(70) immediately: no formatting, publication,
additional cleanup, context exit or next action. If classification itself fails,
I conservatively take the same hard exit. If the impossible real exit call is
mocked to return/raise, a dedicated BaseException retains the primary and exit
failure so the helper cannot return success. Ordinary errors re-raise unchanged.
The future fixed orchestration must abort on every error; this boundary grants
no caller permission to catch an ordinary refusal and continue native work.

## My checks and remaining gates

I test manifest duplicate/type/hash/size/path/inventory guards; symlink, FIFO,
directory, hardlink and changed/replaced files; complete preverification before
any sentinel import; retained-byte execution rather than changed disk/pyc; nested
undeclared/custom-loader/cycle refusal; hook restoration/reentry/thread/flags;
fresh duplicate private module identities; real current40-instance/25-file
controller imports with the complete known inventory and no native calls; exact
private Refusal propagation; actual owner exceptions/subclasses from distinct
verified instances, foreign same-name impostors, no second action and immediate
mocked hard exit with strong owner retention. All bodies use explicit checks.
I run normal3.15/3.12 tests with -I -S -B and an optimized admission-refusal check.
I obtain actual restricted design approval before runtime edits and corrected
implementation review after final tests/source/Git receipts. Native kernel,
CLOEXEC, race, cancellation, tools/SDK/resources and whole-main/reader/CLI/workflow
qualification remain mandatory and unperformed by this component.
