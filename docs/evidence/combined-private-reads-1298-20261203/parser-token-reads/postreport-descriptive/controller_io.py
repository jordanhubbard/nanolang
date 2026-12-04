"""I integrate owned capture and fixture protocol; I grant no observation.

I contain no entry point, compiler invocation, workflow or product launch. My
whole observer must review and qualify these operations before native use.
"""
import copy
import hashlib
import importlib.util
import json
import os
import stat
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
_OWNER_TYPE=None  # I bind this to the actual class after its module finishes loading.


def check_owner_manifest(pump,manifest,*,require_published=False):
    """I share owner finalization checks; strict custody also reads published bytes."""
    require(type(require_published) is bool,'I require an explicit published-custody policy')
    require(type(manifest) is dict and manifest.get('kind')=='owned_process_capture_only' and
            manifest.get('acceptance') is False and type(manifest.get('processes')) is list,
            'I refuse a foreign capture manifest')
    advertised=hasattr(type(pump),'final_manifest')
    owner_checked=_OWNER_TYPE is not None and isinstance(pump,_OWNER_TYPE)
    require(not advertised or owner_checked,'I refuse a foreign standalone owner')
    require(owner_checked or not require_published,'I require actual standalone owner custody')
    if not owner_checked:return False
    require(manifest==pump.final_manifest,'I refuse a forged owner capture manifest')
    owner=manifest.get('controller_owner',{});storage=pump.final_manifest_storage
    require(owner.get('interrupted') is False and owner.get('signal_clock_failure') is False and
            owner.get('finalization_complete') is True and owner.get('handler_restoration_errors')==[] and
            (storage is None or (storage.get('error') is None and storage.get('temporary_cleanup_error') is None)),
            'I refuse interrupted or failed owner custody')
    if require_published:
        require(type(storage) is dict and storage.get('published') is True,
                'I refuse unpublished owner custody')
        payload=(json.dumps(manifest,indent=2)+'\n').encode()
        require(type(storage.get('bytes')) is int and storage['bytes']==len(payload) and
                storage.get('sha256')==hashlib.sha256(payload).hexdigest() and
                type(storage.get('path')) is str,'I refuse inconsistent published owner custody')
        try:
            descriptor=os.open(storage['path'],os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
        except OSError as error:
            raise identity.Refusal('I refuse nonregular or unavailable published owner custody') from error
        with os.fdopen(descriptor,'rb') as stream:
            status=os.fstat(stream.fileno())
            require(stat.S_ISREG(status.st_mode) and type(storage.get('device')) is int and
                    type(storage.get('inode')) is int and
                    (status.st_dev,status.st_ino)==(storage['device'],storage['inode']),
                    'I refuse a different published owner file identity')
            stored=stream.read(len(payload)+1)
        require(stored==payload,'I refuse changed published owner custody')
    return True


def healthy(pump, label, *, empty_stderr=False):
    row = pump.children[label]
    require(row["setup_error"] is None and not row["io_errors"] and
            not row["callback_errors"] and not row["forced_actions"],
            "I refuse erroneous or forcibly cleaned owned capture")
    if empty_stderr:
        require(row["channels"]["stderr"]["total_bytes"] == 0,
                "I refuse unexpected owned fixture stderr")
    return row


def wait_for(pump, predicate, deadline_ns, *, watched,allow_stderr=()):
    """I service all owned streams while waiting; timeout never kills/retries."""
    integer(deadline_ns, "owned operation deadline")
    require(type(allow_stderr) in (tuple,list) and all(type(label) is str and label in watched for label in allow_stderr),
            'I refuse an unknown stderr policy')
    while True:
        for label in watched: healthy(pump, label, empty_stderr=label not in allow_stderr)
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
    def __init__(self, pump, label, executable, *, kind, cwd, env, observe_exit=False):
        require(threading.current_thread() is threading.main_thread(),
                "I require main-thread owned fixture control")
        executable = Path(executable)
        require(executable.is_absolute() and executable.name == "owned_fixture" and
                executable == executable.resolve(strict=True),
                "I require the fixed realpath owned fixture")
        require(type(kind) is str and kind in ("live", "alarm", "nonfatal"),
                "I refuse an unknown owned fixture kind")
        self.pump, self.label, self.result = pump, label, None
        self.executable, self.cwd, self.env = executable, Path(cwd), dict(env)
        self.failed = self.closed = False
        # I install callbacks only after their state exists. An owner can raise
        # an interruption after storing Popen but before returning from spawn;
        # its cleanup must still drain raw pipes without uninitialized callbacks.
        self.row = pump.spawn(label,[str(executable),kind],cwd=cwd,env=env,stdin_pipe=True,observe_exit=observe_exit)
        try:
            self.stream = protocol.FixtureStream(parent_pid=self.row["pid"],controller_pid=os.getpid(),
                kind=kind,spawn_start_ns=self.row["spawn_start_ns"])
            os.set_blocking(self.row["process"].stdin.fileno(), False)
            self.row['callbacks']['stdout']=lambda chunk:self.stream.feed(chunk,received_ns=capture.now_ns())
            self.row['end_callbacks']['stdout']=self._eof
        except BaseException as error:
            self.row['setup_error']='I failed owned-fixture post-launch setup: '+repr(error)
            self.failed=True
            raise

    def _eof(self):
        self.result = self.stream.finish(received_ns=capture.now_ns())

    def _guard(self):
        try:
            require(not self.failed and not self.closed, "I refuse a failed or closed owned session")
            healthy(self.pump, self.label, empty_stderr=True)
        except BaseException:
            self.failed = True
            raise

    def query(self, label, query_executable, deadline_ns):
        """I derive ownership from this session; consumers still validate raw state."""
        self._guard()
        try:
            require(self.stream.ready is not None and self.row["argv"] ==
                    [str(self.executable), self.stream.kind],
                    "I refuse missing fixture readiness or changed launch context")
            return collect_query(self.pump,label,query_executable,
                parent_pid=self.row["pid"],child_pid=self.stream.ready["child"],
                executable=self.executable,cwd=self.cwd,env=self.env,
                deadline_ns=deadline_ns,watched=[self.label])
        except BaseException:
            self.failed = True
            raise

    def bind_capture(self, manifest):
        """I bind completed protocol bytes to Pump's final retained-file custody.

        The manifest must be the shared owner's actual Pump.close result, not
        a caller assertion. Full artifact readback must independently replay it.
        """
        require(self.closed and not self.failed and self.result is not None,
                "I refuse custody for an incomplete or failed fixture session")
        owner_checked=check_owner_manifest(self.pump,manifest)
        matches=[row for row in manifest["processes"] if type(row) is dict and row.get("label")==self.label]
        require(len(matches)==1, "I refuse an ambiguous fixture capture manifest")
        row=matches[0]
        require(row.get("pid")==self.row["pid"] and row.get("argv")==self.row["argv"] and
                type(row.get("returncode")) is int and row["returncode"]==0 and
                row.get("setup_error") is None and row.get("capture_complete") is True and
                row.get("io_errors")==[] and row.get("callback_errors")==[] and row.get("forced_actions")==[],
                "I refuse incomplete or foreign fixture capture custody")
        for channel in ("stdout","stderr"):
            state=row.get("channels",{}).get(channel,{})
            file=row.get("files",{}).get(channel,{})
            require(state.get("end")=="eof" and state.get("retention_valid") is True and
                    file.get('path')==str(self.pump.directory/(self.label+'.'+channel)) and
                    type(file.get("bytes")) is int and file["bytes"]==state.get("total_bytes")==state.get("retained_bytes"),
                    "I refuse inconsistent fixture stream custody")
        require(row["files"]["stderr"]["bytes"]==0 and
                row["files"]["stdout"]["bytes"]==self.result["stdout_bytes"] and
                row["files"]["stdout"].get("sha256")==self.result["stdout_sha256"],
                "I refuse protocol bytes differing from retained stdout custody")
        return dict(copy.deepcopy(self.result), stdout_custody_checked=True,
                    owner_manifest_checked=owner_checked,
                    full_artifact_readback_not_checked=True)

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
                self.result.update(fixture_returncode_checked=True, stderr_checked=True,
                              both_capture_EOF_and_termination_checked=True)
                return copy.deepcopy(self.result)
            wait_for(self.pump,lambda:self.stream.outstanding is None,deadline_ns,watched=[self.label])
            records = [row["row"] for row in self.stream.rows[start_row:] if
                       row["row"].get("event")=="owned-command" and row["row"].get("command")==command]
            require(len(records)==1, "I refuse an ambiguous command receipt")
            return copy.deepcopy(records[0])
        except BaseException:
            self.failed = True
            raise


def _collect_query(pump, label, query_executable, *, parent_pid, child_pid, executable,
                  cwd, env, deadline_ns, watched=(),allow_stderr=(),cleanup_drain=False):
    """I collect raw native-query bytes and independent context without judging state.

    Live and negative-state consumers must validate these bytes themselves.
    Any helper stderr refuses. Owner finalization binds the recorded raw packet digest
    to its file custody; a plain Pump collector alone supplies no such binding.
    In particular, helper exit2 can describe an owned zombie or absent child.
    I never transfer successful helper execution into successful identity.
    """
    query_executable = Path(query_executable)
    require(query_executable.is_absolute() and query_executable == query_executable.resolve(strict=True),
            "I require a realpath native query helper")
    integer(parent_pid,"query target parent",1)
    integer(child_pid,"query target child",1)
    require(parent_pid != child_pid, "I refuse ambiguous query targets")
    require(type(allow_stderr) in (tuple,list) and
            all(type(name) is str and name in watched and name!=label for name in allow_stderr),
            'I refuse a nonempty identity-helper or unknown stderr policy')
    integer(deadline_ns,"query collection deadline")
    require(capture.now_ns() < deadline_ns, "I refuse a late native query launch")
    outer_start = capture.now_ns()
    row = pump.spawn(label,[str(query_executable),str(parent_pid),str(child_pid)],cwd=cwd,env=env)
    if cleanup_drain:
        with pump.failure_drain():
            wait_for(pump,lambda:pump.done(label),deadline_ns,watched=[*watched,label],allow_stderr=allow_stderr)
    else:
        wait_for(pump,lambda:pump.done(label),deadline_ns,watched=[*watched,label],allow_stderr=allow_stderr)
    require(pump.capture_complete(label) and row["returncode"] in (0,2),
            "I refuse incomplete or failed native query collection")
    path=pump.directory/(label+'.stdout')
    with path.open('rb') as stream:
        raw=stream.read(identity.MAX_QUERY_BYTES+1)
    require(len(raw) <= identity.MAX_QUERY_BYTES, "I refuse an oversized native identity packet")
    require(len(raw)==row['channels']['stdout']['retained_bytes']==row['channels']['stdout']['total_bytes'],
            "I refuse truncated raw query retention")
    row['query_packet']=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    outer_end = capture.now_ns()
    require(outer_end <= deadline_ns, "I refuse a late native query result")
    context=dict(controller_pid=os.getpid(),parent_pid=parent_pid,child_pid=child_pid,
                 helper_pid=row["pid"],executable=os.fsdecode(executable),
                 outer_start_ns=outer_start,outer_end_ns=outer_end,helper_returncode=row["returncode"])
    return raw,context


def collect_query(pump,label,query_executable,*,parent_pid,child_pid,executable,cwd,env,deadline_ns,watched=(),allow_stderr=()):
    return _collect_query(pump,label,query_executable,parent_pid=parent_pid,child_pid=child_pid,executable=executable,
        cwd=cwd,env=env,deadline_ns=deadline_ns,watched=watched,allow_stderr=allow_stderr)


def collect_query_after_refusal(pump,label,query_executable,*,parent_pid,child_pid,executable,cwd,env,deadline_ns):
    """I launch outside failure drain, then drain only the new clean query there."""
    return _collect_query(pump,label,query_executable,parent_pid=parent_pid,child_pid=child_pid,executable=executable,
        cwd=cwd,env=env,deadline_ns=deadline_ns,watched=(),allow_stderr=(),cleanup_drain=True)
