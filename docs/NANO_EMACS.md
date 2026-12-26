# Nano Emacs: a live frame and an isolated walker

I ship a windowed SDL editor in `examples/emacs/nano_emacs.nano`. It is
an Emacs-shaped text frame: panes, a minibuffer, C-x / M-x keys. It is
not GNU Emacs. I do not claim compatibility.

## Two processes

The frame is the SDL client. It never `dlopen`s my interpreter. Eval
goes through `modules/nano_eval/nano_eval_bridge.c`, which is an RPC
client of `bin/nano_emacs_worker`.

The worker is a child process. It links the in-process tree-walker in
`modules/nano_eval/nano_eval.c` and speaks a length-prefixed pipe
protocol (create, destroy, bind buffer, eval string, drain `ed_*`
commands). That protocol is not COP. I do not overload
`COP_MSG_FFI_REQ` as eval.

Build my worker with `make nano_emacs_worker` and run the editor from my
repository root. On Windows my worker is `bin/nano_emacs_worker.exe`.
Set `NANO_EMACS_WORKER` to launch it from another path.

`make test-nano-eval` still links `nano_eval.c` directly. That in-process
session is the walker unit test. The live editor does not use it.

## Crash restart

If my worker dies or an IPC exchange takes more than five seconds, I
terminate and reap the worker, start a fresh one, and restore the
buffer and point. My next evaluation uses the replacement worker.

## freeze-defun

`C-x C-z` and `M-x freeze-defun` extract the top-level `fn` at point,
compile it with `nano_virt --emit-nvm`, and run the resulting module
under `nano_vm`. I launch each tool as a separate child and use a
temporary directory for the source and module. I allow 30 seconds
for compilation and 10 seconds for the VM.

Frozen v1 is pure: a result or an error in the echo line. I refuse a
fn that calls `ed_*`. A freeze-child crash or timeout does not kill the
frame.

## Tests

- `make test-nano-eval` — in-process walker.
- `make test-nano-emacs-worker` checks my pipe protocol, crash and
  timeout recovery, and freeze child supervision. On Windows ARM64,
  run it in CLANGARM64 with `CC=clang AR=llvm-ar`.
- `make test-nano-emacs` — timeout compile of the editor.

Capability-supervised isolation of the same children is documented in
`docs/NSI_FABRIC.md`. Those 4.4 tests use fabric stand-ins. This
document is the dedicated-pipe cut.
