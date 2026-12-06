"""I bind ordered fixture bytes to owner writes; I grant no native acceptance.

My caller supplies Popen ownership and write/receive CLOCK_MONOTONIC brackets.
I validate the fixture's entire stdout, including EOF. Stderr, terminal status,
identity-query packets and custody remain independent controller obligations.
Every caller stamp must use clock_gettime_ns(CLOCK_MONOTONIC), matching my C
fixture. Raw stdout custody is mandatory; per-line receive stamps are delivery
upper bounds and may be shared by rows drained in one chunk.
"""
import copy
import functools
import hashlib
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("protocol_fixture_checks", Path(__file__).with_name("fixture_checks.py"))
checks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checks)
identity = checks.identity
require, integer, Refusal = identity.require, identity.integer, identity.Refusal
MAX_LINE, MAX_BYTES, MAX_ROWS = 4096, 1024*1024, 1024


def sticky_refusal(method):
    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        require(not self.failed, "I refuse reuse of a failed fixture stream")
        try:
            return method(self, *args, **kwargs)
        except BaseException:
            self.failed = True
            raise
    return guarded


class FixtureStream:
    def __init__(self, *, parent_pid, controller_pid, kind, spawn_start_ns):
        self.parent = integer(parent_pid, "owned Popen parent", 1)
        self.controller = integer(controller_pid, "independent controller", 1)
        require(self.parent != self.controller, "I refuse ambiguous fixture ownership")
        require(type(kind) is str and kind in ("live", "alarm", "nonfatal"),
                "I refuse an unknown owned fixture kind")
        self.kind, self.spawn = kind, integer(spawn_start_ns, "fixture spawn start")
        self.raw, self.pending = bytearray(), bytearray()
        self.rows, self.writes = [], []
        self.ready = self.note = self.reap = self.finished = None
        self.outstanding = None
        self.started = self.armed = self.acked = self.quitting = self.eof = False
        self.failed = False
        self.last_delivery = self.last_native = self.spawn
        self.consumed_bytes = 0

    @sticky_refusal
    def command_written(self, command, *, before_ns, after_ns, write_result):
        """I record a completed single-byte owner write before the next drain.

        I do not require a native acknowledgment to start after write returns:
        the fixture can run while the controller finishes its write syscall.
        My caller must not drain/reenter this stream during the recorded write.
        Before each write it must feed available stdout; a partial line refuses
        a new command. write_result is the actual unbuffered os.write return.
        """
        require(not self.eof and self.finished is None and not self.quitting,
                "I refuse a fixture write after quit or finish")
        require(self.ready is not None and self.outstanding is None,
                "I refuse a fixture write before ready or an outstanding acknowledgment")
        require(not self.pending, "I refuse a fixture write with an incomplete stdout line")
        require(type(command) is str and command in tuple("gzhaxerq"),
                "I refuse an unknown fixture command")
        require(type(write_result) is int and write_result == 1,
                "I refuse a short or invalid unbuffered fixture write")
        before = integer(before_ns, "fixture write start")
        after = integer(after_ns, "fixture write end")
        require(self.last_delivery <= before <= after,
                "I refuse a stale or reversed fixture write")
        allowed = ((command == "g" and not self.started and self.note is None) or
                   (command == "z" and self.started and not self.armed and
                    self.kind != "live" and self.note is None) or
                   (command == "h" and self.started and self.note is None and self.reap is None) or
                   (command == "a" and self.started and self.armed and not self.acked and
                    self.kind == "nonfatal" and self.note is None) or
                   (command == "x" and self.started and self.note is None) or
                   (command == "e" and self.started and self.reap is None) or
                   (command == "r" and self.note is not None and self.reap is None) or
                   (command == "q" and self.reap is not None))
        require(allowed, "I refuse a command outside my owned fixture state")
        row = dict(command=command, before_ns=before, after_ns=after)
        self.writes.append(row)
        if command == "q":
            self.quitting = True
        else:
            self.outstanding = row

    def _native_bracket(self, row, received, *, contains_note=False):
        before, after = checks.fixture_bracket(row, "fixture event")
        if contains_note:
            # x/e can print an exit note from inside their command bracket.
            # I validate that nesting rather than invent a disjoint ordering.
            require(before <= self.note["before_ns"] < self.note["after_ns"] <= after,
                    "I refuse a command that does not contain its nested exit note")
        else:
            require(self.last_native <= before, "I refuse overlapping fixture event clocks")
        require(before < after <= received and self.last_native <= after,
                "I refuse reversed, future or overlapping fixture event clocks")
        self.last_native = after
        return before, after

    def _row(self, row, received):
        require(type(row) is dict and type(row.get("event")) is str,
                "I refuse a non-object fixture event")
        event = row["event"]
        require(self.finished is None, "I refuse a fixture event after finish")
        if event == "owned-ready":
            identity.object_keys(row, "event parent controller child kind nonfatal_fixture", "fixture ready")
            require(self.ready is None and not self.rows,
                    "I refuse duplicate or late fixture ready")
            for key in ("parent", "controller", "child"):
                integer(row[key], "fixture ready " + key, 1)
            require(row["parent"] == self.parent and row["controller"] == self.controller and
                    row["child"] not in (self.parent, self.controller),
                    "I refuse foreign fixture readiness ownership")
            require(type(row["kind"]) is str and row["kind"] == self.kind and
                    row["nonfatal_fixture"] is (self.kind == "nonfatal"),
                    "I refuse changed fixture signal disposition")
            self.ready = copy.deepcopy(row)
        elif event == "owned-command":
            identity.object_keys(row, "event command valid reaped wait_status clock before_ns after_ns", "fixture command")
            require(self.ready is not None and self.outstanding is not None,
                    "I refuse an unsolicited fixture acknowledgment")
            write = self.outstanding
            require(type(row["command"]) is str and row["command"] == write["command"] and
                    row["valid"] is True, "I refuse an invalid or foreign fixture acknowledgment")
            native_start = integer(row["before_ns"], "fixture command start")
            nested = (row["command"] in ("x", "e") and self.note is not None and
                      self.note["after_ns"] > native_start)
            if row["command"] == "x":
                require(nested, "I refuse an exit request without its nested native note")
            before, _ = self._native_bracket(row, received, contains_note=nested)
            require(write["before_ns"] <= before and write["after_ns"] <= received,
                    "I refuse an acknowledgment preceding its owner write")
            status = integer(row["wait_status"], "fixture command wait status")
            command = row["command"]
            if command == "r":
                require(self.note is not None and self.reap is None and row["reaped"] is True and
                        status == (14 if self.kind == "alarm" else 0),
                        "I refuse a foreign or unsuccessful fixture reap")
                self.reap = copy.deepcopy(row)
            else:
                require(row["reaped"] is False and status == 0,
                        "I refuse premature fixture reaping or wait status")
                if command in ("x", "e"):
                    require(self.note is not None,
                            "I refuse an exit acknowledgment without its native exit note")
                else:
                    require(self.note is None, "I refuse a live acknowledgment after child exit")
                if command == "g": self.started = True
                if command == "z": self.armed = True
                if command == "a": self.acked = True
            self.outstanding = None
        elif event == "owned-exit-note":
            identity.object_keys(row, "event clock before_ns after_ns last_no_event_ns event_pid event_filter child count flags fflags valid", "fixture exit note")
            require(self.ready is not None and self.started and self.note is None and not self.quitting,
                    "I refuse an early or duplicate fixture exit note")
            before, _ = self._native_bracket(row, received)
            for key in ("last_no_event_ns", "event_pid", "child", "count", "flags", "fflags"):
                integer(row[key], "fixture note " + key)
            integer(row["event_filter"], "fixture event filter", -5)
            require(row["valid"] is True and row["event_pid"] == row["child"] == self.ready["child"] and
                    row["count"] == 1 and row["event_filter"] == -5 and
                    row["fflags"] & 0x80000000 and not row["flags"] & 0x4000 and
                    self.spawn <= row["last_no_event_ns"] <= before,
                    "I refuse a foreign or invalid fixture exit note")
            command = None if self.outstanding is None else self.outstanding["command"]
            requested_exit = command == "x"
            timed_exit = self.kind == "alarm" and self.armed and command in (None, "e")
            require(requested_exit or timed_exit, "I refuse an unexplained fixture exit note")
            if timed_exit:
                arm_write = next(row for row in self.writes if row["command"] == "z")
                require(row["after_ns"] >= arm_write["before_ns"]+100_000_000,
                        "I refuse an impossibly early default alarm exit")
            if command == "x":
                require(self.outstanding["before_ns"] <= before,
                        "I refuse an exit note preceding its owner exit write")
            self.note = copy.deepcopy(row)
        elif event == "owned-finished":
            require(self.quitting and self.outstanding is None and self.reap is not None,
                    "I refuse finish before explicit reap and quit")
            # I check only payload here. The controller must supply real exit0
            # separately to clean_finish after both captured EOFs and termination.
            checks.clean_finish(row, 0, 14 if self.kind == "alarm" else 0)
            self.finished = copy.deepcopy(row)
        else:
            raise Refusal("I refuse an unknown fixture event")
        require(len(self.rows) < MAX_ROWS, "I refuse too many fixture events")
        self.rows.append(dict(row=copy.deepcopy(row), received_ns=received))

    @sticky_refusal
    def feed(self, chunk, *, received_ns):
        require(type(chunk) is bytes and not self.eof, "I refuse non-byte fixture input or data after EOF")
        require(not chunk or self.finished is None, "I refuse data after fixture finish")
        received = integer(received_ns, "fixture receive clock")
        require(received >= max(self.last_delivery, self.writes[-1]["after_ns"] if self.writes else self.spawn),
                "I refuse a reversed fixture receive clock")
        self.last_delivery = received
        require(len(self.raw)+len(chunk) <= MAX_BYTES, "I refuse oversized fixture stdout")
        self.raw.extend(chunk)
        self.pending.extend(chunk)
        while b"\n" in self.pending:
            end = self.pending.index(b"\n")
            require(0 < end <= MAX_LINE, "I refuse an empty or oversized fixture line")
            line = bytes(self.pending[:end])
            del self.pending[:end+1]
            require(all(value >= 32 and value != 127 for value in line),
                    "I refuse non-LF fixture control characters")
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=identity._phase.unique_object,
                                 parse_constant=lambda _: (_ for _ in ()).throw(Refusal("I refuse nonfinite fixture JSON")))
            except (ValueError, UnicodeError, RecursionError) as error:
                raise Refusal("I refuse malformed fixture JSON") from error
            # This protocol has scalar fields only. No nested input is useful.
            require(type(row) is dict and all(type(v) in (str, int, bool) for v in row.values()),
                    "I refuse nested or nonscalar fixture JSON")
            self._row(row, received)
            line_bytes = line+b"\n"
            self.rows[-1].update(stdout_offset=self.consumed_bytes, stdout_bytes=len(line_bytes),
                                 line_sha256=hashlib.sha256(line_bytes).hexdigest())
            self.consumed_bytes += len(line_bytes)
            require(self.finished is None or not self.pending, "I refuse data after fixture finish")
        require(len(self.pending) <= MAX_LINE, "I refuse an oversized fixture line")

    @sticky_refusal
    def finish(self, *, received_ns):
        received = integer(received_ns, "fixture EOF receive clock")
        require(not self.eof and received >= self.last_delivery,
                "I refuse duplicate EOF or reversed fixture EOF clock")
        self.eof = True
        require(not self.pending and self.finished is not None and self.outstanding is None,
                "I refuse incomplete fixture stdout at EOF")
        self.last_delivery = received
        return dict(kind="owned_fixture_protocol_data_only", stdout_eof_ns=received,
                    events=copy.deepcopy(self.rows), writes=copy.deepcopy(self.writes),
                    stdout_bytes=len(self.raw), stdout_sha256=hashlib.sha256(self.raw).hexdigest(),
                    fixture_returncode_checked=False, stderr_checked=False,
                    both_capture_EOF_and_termination_checked=False,
                    native_run_not_checked=True, descriptive_raw_report_valid=False)
