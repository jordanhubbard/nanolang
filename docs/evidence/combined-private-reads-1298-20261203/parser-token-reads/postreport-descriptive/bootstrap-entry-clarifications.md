# My bootstrap implementation choices

My corrected design review approves bootstrap-entry-plan-v2.md. I preserve the
rejected first plan/review and change no existing runtime file.

I apply its advisories explicitly:

- Only re-entering a context is forbidden. Nested loader calls remain allowed;
  direct active-file recursion and the 256-instance cap refuse.
- Root custody compares device, inode, mode, UID and GID, excluding directory
  timestamps/link counts. Undeclared directory entries are tolerated but cannot
  execute through the hook. File/manifest custody includes size, link count and
  modification/change timestamps. A changed ancestor remains an accepted limit.
- ModuleSpec.has_location is true, Path locations pass through os.fspath, and the
  actual entry and observer paths must resolve under the canonical bound root.
- The fatal latch is per bundle only. It does not prevent a new bundle in the
  same process after a mocked exit. Real exit cannot return; fixed main must not
  catch BaseException or construct a second bundle as recovery.
- I scan builtin execution Name nodes and imported/copied loader mechanisms;
  re.compile remains allowed. The six exceptions are three exec plus three
  compile nodes in three source statements, bound by filename, line and a
  structural AST hash. This is direct-syntax checking, not arbitrary Python
  isolation or proof of every dynamic execution path.

I observe that ast.dump display strings differ between Python 3.15 and 3.12 for
all six unchanged nodes. My retained portability observation records the old
3.15 hashes. I use structural JSON containing node kind and ordered fields,
retain empty lists and omit absent/None optional fields; all six pins match both
interpreters. I admit no new statement. Moving or adding a node still refuses.

The exception walker has a 256-unique-node cap and a separate 1,024-edge cap.
I check a group's existing tuple length before copying its members: repeated
references cannot cause an unbounded temporary list or traversal while evading
the unique-node limit. Shared cause/context DAG references still pass; cycles,
bounds and classification errors conservatively take the fatal exit.

VerifiedBundle construction stores arguments only; entering the one-use context
performs all preverification and opens/closes its FDs before any local import.
verified_bytes returns the initially retained bytes. Existing runtime data reads
remain unhooked, and the test explicitly observes changed disk bytes while the
accessor stays unchanged. A root load executes retained source then refuses on
post-import custody change; it returns no accepted module for that case.

My source/data tests always patch os._exit. They import actual current controller
classes with subprocess.Popen blocked and exercise private refusal identity and
actual ownership subclasses using modeled owners. Other graph/cycle/group/FD
faults use explicitly named fixtures. No actual exit, owned native process,
helper/product, C preprocessing/build or workflow/hosted execution is tested.
The fixed main still must abort ordinary errors and ensure an action closes
ownership before normal return; this component does not maintain an owner-instance
registry or qualify that future orchestration contract.
