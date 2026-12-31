# Where I Run

I keep my supported release platforms, toolchain requirements and qualification
evidence in [my platform compatibility matrix](PLATFORMS.md). I document my
Linux build on Windows in [Building with WSL2](BUILDING_WSL2.md) and list
optional example dependencies in [my example catalog](../examples/README.md).

I keep the earlier compatibility notes in
[my Git history](https://github.com/jordanhubbard/nanolang/blob/45b2c502d94fbde8a95f80b5ecafac48492e0ec0/docs/PLATFORM_COMPATIBILITY.md).

## My Windows runtime processes

I build `nano_cop.exe` and `nano_vmd.exe` beside `nano_vm.exe` with
`make nano_vm nano_cop nano_vmd` in MSYS2 CLANGARM64.

- With `nano_vm --isolate-ffi program.nvm`, I give `nano_cop.exe` two
  private byte-mode named pipes as its binary input and reply channels. I
  initialize it with NanoISA v2 and use overlapped I/O on the VM side to bound
  each exchange. A deadline or a broken exchange ends the worker. A later
  isolated call can start a fresh worker with fresh native state.
- With `nano_vm --daemon program.nvm`, I use a local byte-mode named pipe
  scoped to my Windows user, session, and instance. I use the same daemon
  frames as on POSIX. I send buffered program output before its exit frame.
  On Windows I interpret `NANOVMD_SOCKET` as an instance name of 1 to 48 ASCII
  letters, digits, underscores, or hyphens, with `default` as my default.
  `NANOVMD_NO_AUTOSTART=1` requires an already-running daemon.
- For File, TCP, mixed, and WebSocket service shadows, I re-execute my driver
  in a Job Object. I pass the lowered suite and policy through an inherited
  temporary stream and read completion through an anonymous pipe. My deadline
  covers the whole suite. Closing the job removes any remaining descendants.

I use these transports for same-user process supervision. My FFI worker runs
with the caller's Windows authority.

I run the termination and recovery checks with
`make CC=clang AR=llvm-ar test-windows-runtime-processes` on `windows-11-arm`.
