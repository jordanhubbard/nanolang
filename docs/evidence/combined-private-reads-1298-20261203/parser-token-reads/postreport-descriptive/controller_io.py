"""I integrate owned capture and fixture protocol; I grant no observation.

I contain no entry point, compiler invocation, workflow or product launch. My
whole observer must review and qualify these operations before native use.
"""
import copy
import importlib.util
import os
from pathlib import Path
import threading

BASE = Path(__file__).resolve().parent


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, BASE/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


protocol = _load("controller_fixture_protocol", "fixture_protocol.py")
capture = _load("controller_owned_pump", "process_pump.py")
identity = protocol.identity
require, integer = identity.require, identity.integer
write_pipe = os.write


def healthy(pump, label, *, empty_stderr=False):
    row = pump.children[label]
    require(row["setup_error"] is None and not row["io_errors"] and
            not row["callback_errors"] and not row["forced_actions"],
            "I refuse erroneous or forcibly cleaned owned capture")
    if empty_stderr:
        require(row["channels"]["stderr"]["total_bytes"] == 0,
                "I refuse unexpected owned fixture stderr")
    return row


def wait_for(pump, predicate, deadline_ns, *, watched):
    """I service all owned streams while waiting; timeout never kills/retries."""
    integer(deadline_ns, "owned operation deadline")
    while True:
        for label in watched: healthy(pump, label, empty_stderr=True)
        require(capture.now_ns() <= deadline_ns, "I refuse an expired owned operation")
        if predicate(): return
        left = deadline_ns-capture.now_ns()
        require(left > 0, "I refuse an expired owned operation")
        pump.tick(min(.002, left/1_000_000_000))


class OwnedFixture:
    """I own one session through an external Pump, never through a new reaper.

    Any exception invalidates this session; the top-level controller must retain
    Pump ownership, perform explicit cleanup and refuse the control. This class
    never signals a PID or group and never closes the shared Pump.
    """
    def __init__(self, pump, label, executable, *, kind, cwd, env):
        require(threading.current_thread() is threading.main_thread(),
                "I require main-thread owned fixture control")
        executable = Path(executable)
        require(executable.is_absolute() and executable.name == "owned_fixture" and
                executable == executable.resolve(strict=True),
                "I require the fixed realpath owned fixture")
        require(type(kind) is str and kind in ("live", "alarm", "nonfatal"),
                "I refuse an unknown owned fixture kind")
        self.pump, self.label, self.result = pump, label, None
        self.failed = self.closed = False
        # I create the stream after Popen gives the independent parent PID.
        # Pump does not drain during spawn, so callbacks cannot run early.
        self.row = pump.spawn(label, [str(executable), kind], cwd=cwd, env=env,
            stdin_pipe=True,
            callbacks={"stdout": lambda chunk: self.stream.feed(chunk, received_ns=capture.now_ns())},
            end_callbacks={"stdout": self._eof})
        self.stream = protocol.FixtureStream(parent_pid=self.row["pid"],controller_pid=os.getpid(),
            kind=kind,spawn_start_ns=self.row["spawn_start_ns"])
        # I write single bytes directly, without a buffered stdin writer.
        os.set_blocking(self.row["process"].stdin.fileno(), False)

    def _eof(self):
        self.result = self.stream.finish(received_ns=capture.now_ns())

    def _guard(self):
        require(not self.failed and not self.closed, "I refuse a failed or closed owned session")
        healthy(self.pump, self.label, empty_stderr=True)

    def ready(self, deadline_ns):
        self._guard()
        try:
            wait_for(self.pump,lambda: self.stream.ready is not None,deadline_ns,watched=[self.label])
            return copy.deepcopy(self.stream.ready)
        except BaseException:
            self.failed = True
            raise

    def command(self, command, deadline_ns):
        self._guard()
        integer(deadline_ns, "owned command deadline")
        try:
            # I service available bytes before choosing the next command.
            self.pump.tick(0)
            self._guard()
            start_row = len(self.stream.rows)
            while True:
                before = capture.now_ns()
                require(before < deadline_ns, "I refuse an expired owned command write")
                # I refuse invalid commands before sending them. A no-I/O copy
                # checks the same current state; no drain can run during write.
                preview = copy.deepcopy(self.stream)
                preview.command_written(command,before_ns=before,after_ns=before,
                                        write_result=1)
                before = capture.now_ns()
                require(before < deadline_ns, "I refuse an expired owned command write")
                try:
                    wrote = write_pipe(self.row["process"].stdin.fileno(),command.encode("ascii"))
                except (BlockingIOError, InterruptedError):
                    wait_left=deadline_ns-capture.now_ns()
                    require(wait_left > 0, "I refuse an expired owned command write")
                    self.pump.tick(min(.002,wait_left/1_000_000_000))
                    self._guard()
                    continue
                after = capture.now_ns()
                require(type(wrote) is int and wrote == 1,
                        "I refuse an incomplete owned command write")
                self.stream.command_written(command,before_ns=before,after_ns=after,
                                            write_result=wrote)
                break
            if command == "q":
                wait_for(self.pump,lambda:self.pump.done(self.label),deadline_ns,watched=[self.label])
                require(self.result is not None and self.pump.capture_complete(self.label),
                        "I refuse incomplete fixture capture")
                protocol.checks.clean_finish(self.stream.finished,self.row["returncode"],
                                            14 if self.stream.kind=="alarm" else 0)
                self.closed = True
                result = copy.deepcopy(self.result)
                result.update(fixture_returncode_checked=True, stderr_checked=True,
                              both_capture_EOF_and_termination_checked=True)
                return result
            wait_for(self.pump,lambda:self.stream.outstanding is None,deadline_ns,watched=[self.label])
            records = [row["row"] for row in self.stream.rows[start_row:] if
                       row["row"].get("event")=="owned-command" and row["row"].get("command")==command]
            require(len(records)==1, "I refuse an ambiguous command receipt")
            return copy.deepcopy(records[0])
        except BaseException:
            self.failed = True
            raise


def collect_query(pump, label, query_executable, *, parent_pid, child_pid, executable,
                  cwd, env, deadline_ns, watched=()):
    """I collect raw native-query bytes and independent context without judging state.

    Live and negative-state consumers must validate these bytes themselves.
    In particular, helper exit2 can describe an owned zombie or absent child.
    I never transfer successful helper execution into successful identity.
    """
    query_executable = Path(query_executable)
    require(query_executable.is_absolute() and query_executable == query_executable.resolve(strict=True),
            "I require a realpath native query helper")
    integer(parent_pid,"query target parent",1)
    integer(child_pid,"query target child",1)
    require(parent_pid != child_pid, "I refuse ambiguous query targets")
    integer(deadline_ns,"query collection deadline")
    require(capture.now_ns() < deadline_ns, "I refuse a late native query launch")
    outer_start = capture.now_ns()
    row = pump.spawn(label,[str(query_executable),str(parent_pid),str(child_pid)],cwd=cwd,env=env)
    wait_for(pump,lambda:pump.done(label),deadline_ns,watched=[*watched,label])
    require(pump.capture_complete(label) and row["returncode"] in (0,2),
            "I refuse incomplete or failed native query collection")
    path=pump.directory/(label+'.stdout')
    require(path.stat().st_size <= identity.MAX_QUERY_BYTES,
            "I refuse an oversized native identity packet")
    raw=path.read_bytes()
    outer_end = capture.now_ns()
    require(outer_end <= deadline_ns, "I refuse a late native query result")
    context=dict(controller_pid=os.getpid(),parent_pid=parent_pid,child_pid=child_pid,
                 helper_pid=row["pid"],executable=os.fsdecode(executable),
                 outer_start_ns=outer_start,outer_end_ns=outer_end,helper_returncode=row["returncode"])
    return raw,context
