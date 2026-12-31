"""I exercise my Windows daemon with the NanoVM client and an owned endpoint."""
import csv
import ctypes
from ctypes import wintypes
import msvcrt
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import uuid

PING = 0x02
SHUTDOWN = 0x04


def run(*args, env=None, expected=0):
    result = subprocess.run(args, capture_output=True, text=True, env=env, timeout=20)
    if result.returncode != expected:
        raise AssertionError((args, result.returncode, result.stdout, result.stderr))
    return result.stdout


def endpoint(instance):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    current_session = wintypes.DWORD()
    if not kernel.ProcessIdToSessionId(os.getpid(), ctypes.byref(current_session)):
        raise ctypes.WinError(ctypes.get_last_error())
    user = subprocess.check_output(["whoami.exe", "/user", "/fo", "csv", "/nh"], text=True)
    sid = next(csv.reader(user.strip().splitlines()))[1]
    return rf"\\.\pipe\nanolang-vmd-{sid}-{current_session.value}-{instance}"


def control(pipe, opcode, timeout=5):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    server_pid = kernel.GetNamedPipeServerProcessId
    server_pid.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.ULONG)]
    stop = time.monotonic() + timeout
    while True:
        try:
            stream = open(pipe, "r+b", buffering=0)
            break
        except OSError:
            if time.monotonic() >= stop:
                raise
            time.sleep(0.05)
    with stream:
        pid = wintypes.ULONG()
        if not server_pid(msvcrt.get_osfhandle(stream.fileno()), ctypes.byref(pid)):
            raise ctypes.WinError(ctypes.get_last_error())
        request = struct.pack("<BBHI", 1, opcode, 0, 0)
        if stream.write(request) != len(request):
            raise AssertionError("I did not send the complete daemon control frame.")
        response = bytearray()
        while len(response) < 8:
            part = stream.read(8 - len(response))
            if not part:
                raise AssertionError("I lost my daemon control reply.")
            response.extend(part)
        if struct.unpack("<BBHI", response) != (1, 0x13, 0, 0):
            raise AssertionError(response)
        return pid.value


def main():
    binaries, fixture = (Path(value).resolve() for value in sys.argv[1:])
    vm = binaries / "nano_vm.exe"
    daemon = binaries / "nano_vmd.exe"
    instance = "ci-" + uuid.uuid4().hex
    env = {**os.environ, "NANOVMD_SOCKET": instance, "NANOVMD_NO_AUTOSTART": "1"}
    pipe = endpoint(instance)
    with tempfile.TemporaryDirectory(prefix="nano-1716-") as directory:
        module = Path(directory) / "hello.nvm"
        run(binaries / "nano_virt.exe", "examples/language/nl_hello.nano", "--emit-nvm", "-o", module)
        expected = run(vm, module)
        assert expected.strip() == "Hello from NanoLang!"
        ffi_module = Path(directory) / "ffi.nvm"
        print(run(binaries / "test_windows_cop.exe", fixture, ffi_module), end="")
        assert run(vm, "--isolate-ffi", ffi_module).strip() == "4"
        assert run(vm, "--isolate-ffi", "--repeat", "2", ffi_module).splitlines() == ["4", "4"]
        run(vm, "--daemon", module, env=env, expected=1)

        foreground = subprocess.Popen([daemon, "--foreground", "--no-timeout"], env=env)
        try:
            assert control(pipe, PING) == foreground.pid
            assert run(vm, "--daemon", module, env=env) == expected
            run(daemon, "--foreground", env=env, expected=1)
        finally:
            foreground.kill()
            foreground.wait(timeout=5)
        run(vm, "--daemon", module, env=env, expected=1)

        graceful = False
        try:
            # Reuse the same instance identity after a forced process termination.
            assert run(vm, "--daemon", ffi_module,
                       env={**env, "NANOVMD_NO_AUTOSTART": "0"}).strip() == "4"
            recovered = control(pipe, PING)
            assert recovered != foreground.pid
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            process = kernel.OpenProcess(0x00100000, False, recovered)
            if not process:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                assert control(pipe, SHUTDOWN) == recovered
                assert kernel.WaitForSingleObject(process, 5000) == 0
                graceful = True
            finally:
                kernel.CloseHandle(process)
        finally:
            if not graceful:
                try:
                    control(pipe, SHUTDOWN, timeout=0.3)
                except OSError:
                    pass

        idle = subprocess.Popen([daemon, "--foreground", "--idle-timeout", "2"], env=env)
        try:
            assert control(pipe, PING) == idle.pid
            assert idle.wait(timeout=8) == 0
        finally:
            if idle.poll() is None:
                idle.kill()
                idle.wait(timeout=5)
    print("I qualify my Windows daemon start, exclusion, forced termination, recovery and idle exit.")


if __name__ == "__main__":
    main()
