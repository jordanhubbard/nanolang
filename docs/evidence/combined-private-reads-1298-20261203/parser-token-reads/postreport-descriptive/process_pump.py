"""I capture owned children; even a clean capture grants no acceptance.

I retain a leader's PID until both pipes reach clean EOF or the owner explicitly
decides group cleanup. I never use Popen.poll in kill_owned: it could reap the
leader before descendant-held pipes are closed. SIGCHLD must remain default;
this standalone controller is the only reaper of its Popen objects.

Files use unbuffered contiguous-prefix writes. I promise no power-loss durability
inside a timing window. Final artifact custody is the controller's obligation.
In-memory prefixes are bounded; callback-owned memory is outside this class.
"""
import copy
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time

# I expose syscall seams for side-effect-free ownership/failure controls.
read_pipe, set_nonblocking = os.read, os.set_blocking
get_process_group, signal_group, signal_pid = os.getpgid, os.killpg, os.kill


def now_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class SpawnSetupError(RuntimeError):
    def __init__(self, label, row):
        super().__init__("I retain ownership after child setup failed: " + label)
        self.label, self.row = label, row


class CaptureIncompleteError(RuntimeError):
    def __init__(self, manifest):
        super().__init__("I refuse incomplete or erroneous capture as a clean result.")
        self.manifest = manifest


class Pump:
    def __init__(self, directory, memory_limit=4*1024*1024):
        if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
            raise RuntimeError("I require default SIGCHLD and exclusive child reaping.")
        # I clear any inherited SA_NOCLDWAIT flags, not just Python's cached
        # disposition. This controller owns the child-reaping policy.
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        if type(memory_limit) is not int or memory_limit <= 0:
            raise ValueError("I require a positive in-memory prefix limit.")
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=False)
        self.selector = selectors.DefaultSelector()
        self.children, self.ticks, self.memory_limit = {}, [], memory_limit

    @staticmethod
    def _error(row, channel, operation, error):
        row["io_errors"].append(dict(channel=channel, operation=operation,
                                      error=repr(error), monotonic_ns=now_ns()))

    def spawn(self, label, argv, *, cwd, env, stdin_pipe=False,
              callbacks=None, end_callbacks=None, start_new_session=True):
        if not (type(label) is str and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", label)
                and label not in self.children):
            raise ValueError("I refuse an unsafe or repeated child label.")
        if not (type(argv) in (list, tuple) and argv and
                all(type(arg) is str and arg and "\0" not in arg for arg in argv)):
            raise ValueError("I require an explicit nonempty argv without a shell.")
        if type(stdin_pipe) is not bool or type(start_new_session) is not bool:
            raise ValueError("I require explicit boolean ownership options.")
        if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
            raise RuntimeError("I refuse changed SIGCHLD ownership.")
        row = dict(label=label, process=None, pid=None, argv=list(argv), cwd=str(cwd),
            spawn_start_ns=now_ns(), spawn_returned_ns=None, owned_session=start_new_session,
            terminal_ns=None, returncode=None, setup_error=None, cleanup_decided=False,
            callbacks=dict(callbacks or {}), end_callbacks=dict(end_callbacks or {}),
            callback_errors=[], callback_brackets=[], io_errors=[], forced_actions=[],
            buffers={"stdout":bytearray(),"stderr":bytearray()}, outputs={}, channels={},
            stdout_eof_ns=None, stderr_eof_ns=None)
        # I reserve the label and row before files, launch or registration.
        self.children[label] = row
        try:
            for channel in ("stdout", "stderr"):
                row["channels"][channel] = dict(registered=False, nonblocking=False, end=None,
                    end_ns=None, retention_valid=True, retained_bytes=0, total_bytes=0, memory_truncated=False)
                row["outputs"][channel] = (self.directory/(label+"."+channel)).open("xb", buffering=0)
            row["process"] = subprocess.Popen(argv, cwd=cwd, env=env, close_fds=True,
                start_new_session=start_new_session, stdin=subprocess.PIPE if stdin_pipe else None,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            row["pid"] = row["process"].pid
            row["spawn_returned_ns"] = now_ns()
            for channel in ("stdout", "stderr"):
                stream = getattr(row["process"], channel)
                set_nonblocking(stream.fileno(), False)
                row["channels"][channel]["nonblocking"] = True
                self.selector.register(stream, selectors.EVENT_READ, (label, channel))
                row["channels"][channel]["registered"] = True
        except BaseException as error:
            row["setup_error"] = repr(error)
            if row["process"] is None:
                for output in row["outputs"].values():
                    try: output.close()
                    except OSError as close_error: self._error(row, None, "launch-output-close", close_error)
            # A successfully nonblocking but unregistered pipe is drained by
            # tick's fallback. A blocking pipe is never read speculatively.
            raise SpawnSetupError(label, row) from error
        return row

    def _callback(self, row, channel, chunk, eof=False):
        callbacks = row["end_callbacks"] if eof else row["callbacks"]
        callback = callbacks.get(channel)
        if callback is None:
            return
        before = now_ns()
        try:
            callback() if eof else callback(chunk)
        except Exception as error:
            row["callback_errors"].append(dict(channel=channel, eof=eof, error=repr(error)))
            row["callbacks"].pop(channel, None)
        finally:
            row["callback_brackets"].append(dict(channel=channel, eof=eof, before_ns=before, after_ns=now_ns()))
            if eof: row["end_callbacks"].pop(channel, None)

    def _close_channel(self, row, channel, end):
        state = row["channels"][channel]
        if state["end"] is not None:
            return
        stream = getattr(row["process"], channel)
        try: self.selector.unregister(stream)
        except KeyError: pass
        except (OSError, ValueError) as error: self._error(row, channel, "unregister", error)
        state["registered"] = False
        try: stream.close()
        except OSError as error: self._error(row, channel, "stream-close", error)
        try: row["outputs"][channel].close()
        except OSError as error:
            state["retention_valid"] = False
            self._error(row, channel, "output-close", error)
        state["end"], state["end_ns"] = end, now_ns()
        if end == "eof":
            row[channel+"_eof_ns"] = state["end_ns"]
            self._callback(row, channel, None, eof=True)

    def _drain(self, row, channel):
        state = row["channels"][channel]
        if state["end"] is not None or not state["nonblocking"]:
            return
        stream = getattr(row["process"], channel)
        try: chunk = read_pipe(stream.fileno(), 65536)
        except (BlockingIOError, InterruptedError): return
        except OSError as error:
            self._error(row, channel, "read", error)
            self._close_channel(row, channel, "read_failed")
            return
        if not chunk:
            self._close_channel(row, channel, "eof")
            return
        state["total_bytes"] += len(chunk)
        room = self.memory_limit-len(row["buffers"][channel])
        row["buffers"][channel].extend(chunk[:room])
        state["memory_truncated"] |= len(chunk)>room
        if state["retention_valid"]:
            try:
                wrote = row["outputs"][channel].write(chunk)
                if type(wrote) is not int or not 0 <= wrote <= len(chunk):
                    raise OSError("I received an invalid retention write count.")
                state["retained_bytes"] += wrote
                if wrote != len(chunk): raise OSError("I could not retain the full output chunk.")
            except OSError as error:
                state["retention_valid"] = False
                try: state["retained_bytes"] = os.fstat(row["outputs"][channel].fileno()).st_size
                except OSError: pass
                self._error(row, channel, "retain", error)
        # I never write later chunks after a retention failure: disk remains
        # a contiguous prefix. Drain/callback processing still continues.
        self._callback(row, channel, chunk)

    def _observe_exit(self, row):
        process = row["process"]
        if process is None or row["terminal_ns"] is not None:
            return
        states = row["channels"].values()
        closed = all(state["end"] is not None for state in states)
        clean_eof = all(state["end"] == "eof" for state in row["channels"].values())
        if closed and (clean_eof or row["cleanup_decided"]):
            code = process.poll()
            if code is not None:
                # This is an observation upper bound, never an exit instant.
                row["terminal_ns"], row["returncode"] = now_ns(), code

    def tick(self, timeout=0.002):
        if not (type(timeout) in (int,float) and 0 <= timeout <= 0.002):
            raise ValueError("I refuse a drain poll beyond two milliseconds.")
        self.ticks.append(now_ns())
        ready = {(key.data[0],key.data[1]) for key,_ in self.selector.select(timeout)}
        for label,row in self.children.items():
            if row["process"] is None: continue
            for channel,state in row["channels"].items():
                if (label,channel) in ready or (state["nonblocking"] and not state["registered"]):
                    self._drain(row,channel)
            self._observe_exit(row)
        self.ticks.append(now_ns())

    def done(self,label):
        row=self.children[label]
        if row["process"] is None: return row["setup_error"] is not None
        return row["terminal_ns"] is not None and all(s["end"] is not None for s in row["channels"].values())

    def capture_complete(self,label):
        row=self.children[label]
        return row["setup_error"] is None and not row["io_errors"] and all(
            s["end"]=="eof" and s["retention_valid"] and s["total_bytes"]==s["retained_bytes"]
            for s in row["channels"].values())

    def wait_until(self,label,deadline_ns):
        if type(deadline_ns) is not int: raise ValueError("I require a CLOCK_MONOTONIC deadline.")
        while not self.done(label):
            left=deadline_ns-now_ns()
            if left<=0: return False
            self.tick(min(.002,left/1_000_000_000))
        return True

    def kill_owned(self,label,reason,*,process_group=False):
        row=self.children[label];process=row["process"]
        if process is None or process.returncode is not None: return False
        if signal.getsignal(signal.SIGCHLD)!=signal.SIG_DFL:
            raise RuntimeError("I refuse changed child-reaping ownership.")
        action=dict(reason=str(reason),group=process_group,monotonic_ns=now_ns(),call_completed=False)
        row["forced_actions"].append(action)
        try:
            if process_group:
                if not row["owned_session"]: raise RuntimeError("I refuse an unowned process group.")
                try: group=get_process_group(process.pid)
                except ProcessLookupError as error:
                    if error.errno!=errno.ESRCH: raise
                    # An unreaped PID cannot be reused to create a new group.
                    # start_new_session made this reserved PID its original pgid.
                    group=process.pid
                    action["reserved_leader_lookup_absent"]=True
                if group!=process.pid: raise RuntimeError("I refuse a changed owned process group.")
                try: signal_group(process.pid,signal.SIGKILL)
                except ProcessLookupError as error:
                    if error.errno!=errno.ESRCH: raise
                    action["reserved_group_absent"]=True
                row["cleanup_decided"]=True
            else:
                signal_pid(process.pid,signal.SIGKILL)
            action["call_completed"]=True
        except BaseException as error:
            action["error"]=repr(error);raise
        return True

    def abandon_capture(self,label,reason):
        """I explicitly end failed capture after a group-cleanup decision."""
        row=self.children[label]
        if row["process"] is None: return
        if not row["cleanup_decided"]:
            raise RuntimeError("I require an explicit group-cleanup decision before abandoning capture.")
        self._error(row,None,"capture-abandoned",RuntimeError(str(reason)))
        for channel in row["channels"]: self._close_channel(row,channel,"capture_abandoned")
        self._observe_exit(row)

    def close(self,*,allow_incomplete=False,manifest_path=None):
        if not all(self.done(label) for label in self.children):
            raise RuntimeError("I refuse to abandon an owned process or undrained pipe.")
        for row in self.children.values():
            process=row["process"]
            if process is not None:
                for channel in ("stdout","stderr"):
                    stream=getattr(process,channel)
                    if not stream.closed:
                        try: stream.close()
                        except OSError as error: self._error(row,channel,"final-stream-close",error)
            for channel,output in row["outputs"].items():
                if not output.closed:
                    try: output.close()
                    except OSError as error: self._error(row,channel,"final-output-close",error)
            if process is not None and process.stdin is not None:
                try: process.stdin.close()
                except OSError as error: self._error(row,None,"stdin-close",error)
        self.selector.close()
        rows=[]
        for label,row in self.children.items():
            result={k:copy.deepcopy(row[k]) for k in ("label","pid","argv","cwd","spawn_start_ns",
                "spawn_returned_ns","terminal_ns","returncode","setup_error","channels","forced_actions",
                "callback_errors","callback_brackets","io_errors")}
            result["capture_complete"]=self.capture_complete(label)
            result["files"]={}
            for channel in row["outputs"]:
                path=self.directory/(label+"."+channel)
                with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
                result["files"][channel]=dict(path=str(path),bytes=path.stat().st_size,sha256=digest)
            rows.append(result)
        manifest=dict(kind="owned_process_capture_only",clock="CLOCK_MONOTONIC",processes=rows,
                      ticks=list(self.ticks),memory_prefix_limit=self.memory_limit,
                      callback_memory_bounded_by_pump=False,descriptive_only=True,acceptance=False)
        if manifest_path is not None:
            with Path(manifest_path).open('x') as output: output.write(json.dumps(manifest,indent=2)+'\n')
        if not allow_incomplete and any(not row["capture_complete"] or row["callback_errors"] for row in rows):
            raise CaptureIncompleteError(manifest)
        return manifest
