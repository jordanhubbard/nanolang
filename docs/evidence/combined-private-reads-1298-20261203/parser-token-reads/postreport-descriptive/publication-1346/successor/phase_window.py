"""I check phase/window data only; I grant no native stack acceptance."""
import json
import re

NS = 1_000_000_000
LIVE_CUTOFF_NS = 9_900_000_000
FINAL_PARENT_CUTOFF_NS = 9_900_000_000
ADMISSION_NS = 2_000_000_000
REACTION_NS = 100_000_000
SAMPLE_NS = 1_800_000_000
POST_NS = 100_000_000
DRAIN_GAP_NS = 10_000_000
FINAL_DRAIN_NS = 2_000_000_000
EVENT = "cseed-shadow-phase"
# I refuse phase-looking text anywhere on an unparseable/non-phase line,
# including text glued to preceding partial output. I never hide a late phase.
PREFIX = b'{"event":"cseed-shadow-phase"'
PHASE_TOKEN = re.compile(rb'"event"\s*:\s*"cseed-shadow-phase"')
MAX_LINE_BYTES = 1024 * 1024
CHAIN = ("dispatch-start", "report-start", "report-returned",
         "dispatch-returned", "completion-written", "flush-start", "flush-end")
FALSE_CLAIMS = ("accepted_interior_postreport", "accepted_cleanup_cost",
                "accepted_cpu_attribution", "accepted_speedup",
                "original_gate_passed", "adopted", "release_accepted")


class Refusal(ValueError):
    pass


class DuplicateKey(Refusal):
    pass


def require(condition, message):
    if not condition:
        raise Refusal(message)


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, "I refuse invalid " + name)
    return value


def stamp(row, prefix="monotonic_"):
    seconds = integer(row.get(prefix + "seconds"), prefix + "seconds")
    nanos = integer(row.get(prefix + "nanoseconds"), prefix + "nanoseconds")
    require(nanos < NS, "I refuse nanoseconds outside my clock range")
    return seconds * NS + nanos


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKey("I refuse duplicate JSON keys")
        result[key] = value
    return result


class PhaseStream:
    """I retain raw bytes and consume complete LF-terminated JSON lines."""

    def __init__(self, stream="stderr"):
        require(stream in ("stdout", "stderr"), "I refuse an unknown stream")
        self.stream = stream
        self.raw = bytearray()
        self.pending = bytearray()
        self.rows = []
        self.finished = False

    def feed(self, chunk):
        require(not self.finished and type(chunk) is bytes,
                "I refuse data after EOF or non-byte phase input")
        self.raw.extend(chunk)
        self.pending.extend(chunk)
        cursor = 0
        while True:
            end = self.pending.find(b"\n", cursor)
            if end < 0:
                break
            line = bytes(self.pending[cursor:end])
            cursor = end + 1
            require(len(line) <= MAX_LINE_BYTES, "I refuse an oversized stream line")
            candidate = PHASE_TOKEN.search(line) is not None
            try:
                row = json.loads(line.decode("utf-8"),
                                 object_pairs_hook=unique_object,
                                 parse_constant=lambda _: (_ for _ in ()).throw(
                                     Refusal("I refuse nonfinite JSON")))
            except RecursionError as error:
                raise Refusal("I refuse excessively nested JSON") from error
            except Refusal:
                if candidate:
                    raise
                continue
            except (ValueError, UnicodeError):
                require(not candidate, "I refuse malformed or glued phase text")
                continue
            containers = [(row, 0)]
            while containers:
                value, depth = containers.pop()
                require(depth <= 64, "I refuse excessively nested JSON")
                if isinstance(value, dict):
                    containers.extend((v, depth + 1) for v in value.values())
                elif isinstance(value, list):
                    containers.extend((v, depth + 1) for v in value)
            if isinstance(row, dict) and row.get("event") == EVENT:
                require(self.stream == "stderr", "I refuse a phase on stdout")
                row["_stream"] = self.stream
                self.rows.append(row)
            else:
                require(not candidate, "I refuse unrecognized phase text")
        del self.pending[:cursor]
        require(len(self.pending) <= MAX_LINE_BYTES, "I refuse an oversized stream line")

    def finish(self):
        require(not self.finished, "I refuse duplicate EOF")
        self.finished = True
        require(not self.pending, "I refuse an incomplete final stream line")
        return self.rows


def phase_chain(rows, parent_pid, child_pid):
    integer(parent_pid, "parent pid", 1)
    integer(child_pid, "child pid", 1)
    require(parent_pid != child_pid, "I refuse an ambiguous parent/child identity")
    require(type(rows) is list, "I refuse a non-list phase chain")
    phases = {}
    next_child = 0
    previous_child_ns = -1
    supervisor_seen = False
    for row in rows:
        require(type(row) is dict and row.get("event") == EVENT and row.get("_stream") == "stderr",
                "I refuse a non-phase record")
        name = row.get("phase")
        require(type(name) is str and name not in phases,
                "I refuse a missing or duplicate phase name")
        require(row.get("clock_ok") is True, "I refuse a failed phase clock")
        moment = stamp(row)
        pid = integer(row.get("pid"), "phase pid", 1)
        if name == "supervisor-status":
            require(not supervisor_seen and next_child >= 3 and pid == parent_pid,
                    "I refuse an early or foreign supervisor")
            require(moment >= previous_child_ns, "I refuse an early supervisor stamp")
            supervisor_seen = True
        else:
            require(not supervisor_seen and next_child < len(CHAIN) and
                    name == CHAIN[next_child] and pid == child_pid,
                    "I refuse a missing predecessor or foreign child phase")
            require(moment >= previous_child_ns, "I refuse reversed child clocks")
            value = integer(row.get("value"), "phase value")
            if name == "dispatch-start":
                require(value == 10, "I refuse a changed shadow deadline")
            if name == "report-returned":
                require(value == 1, "I refuse an unsuccessful report routine")
            if name in ("dispatch-returned", "completion-written"):
                require(value in (0, 1), "I refuse an invalid boolean phase value")
            if name in ("flush-start", "flush-end"):
                require(value == 0, "I refuse an invalid flush marker")
            previous_child_ns = moment
            next_child += 1
        phases[name] = row
    require(supervisor_seen, "I refuse a missing terminal supervisor")
    status = phases["supervisor-status"]
    for field in ("reaped", "parent_timeout", "clock_failure", "completed",
                  "parent_start_clock_ok"):
        require(type(status.get(field)) is bool, "I refuse untyped " + field)
    for field in ("child_pid", "wait_result", "deadline_seconds", "wait_status", "signal"):
        integer(status.get(field), field)
    integer(status.get("exit_code"), "exit_code", -1)
    require(status["child_pid"] == child_pid and status["wait_result"] == child_pid and
            status["reaped"] and not status["clock_failure"] and
            status["parent_start_clock_ok"] and status["deadline_seconds"] == 10,
            "I refuse invalid supervision or a changed deadline")
    parent_start = stamp(status, "parent_start_")
    require(parent_start <= stamp(status), "I refuse a parent start after supervision")
    decoded = decode_wait_status(status["wait_status"])
    signalled = decoded["kind"] == "signalled"
    low = decoded["signal"]
    if signalled:
        require(status["signal"] == low and status["exit_code"] == -1,
                "I refuse inconsistent signalled status")
        require((status["parent_timeout"] and low in (9, 14)) or
                (not status["parent_timeout"] and low == 14),
                "I refuse an unexplained child signal")
    else:
        require(status["signal"] == 0 and status["exit_code"] == decoded["exit_code"],
                "I refuse inconsistent exited status")
        require(next_child == len(CHAIN) and not status["parent_timeout"],
                "I refuse a normal child exit with an incomplete phase chain")
        require((status["exit_code"] == 0) == status["completed"] ==
                (phases["completion-written"]["value"] == 1),
                "I refuse inconsistent normal completion")
    if "completion-written" in phases:
        require(phases["completion-written"]["value"] <= phases["dispatch-returned"]["value"],
                "I refuse completion after a failed dispatch")
    if status["completed"]:
        require("completion-written" in phases and
                phases["completion-written"]["value"] == 1,
                "I refuse completion without a successful completion write")
    if "dispatch-returned" not in phases:
        require(not status["completed"] and signalled and
                ((status["parent_timeout"] and low in (9, 14)) or
                 (not status["parent_timeout"] and low == 14)),
                "I refuse an unexplained missing dispatch return")
    return phases


def decode_wait_status(raw):
    """I accept canonical Darwin exits/signals, never stop/continue encodings."""
    integer(raw, "wait status")
    require(raw <= 65535, "I refuse a wait status outside 16 bits")
    if raw & 255 == 0:
        return {"kind": "exited", "signal": 0, "exit_code": raw >> 8}
    signal = raw & 127
    require(raw <= 255 and 1 <= signal <= 31,
            "I refuse a noncanonical or stopped child status")
    return {"kind": "signalled", "signal": signal, "exit_code": -1}


def live_admission(dispatch_ns, report_ns, now_ns):
    for name, value in (("dispatch", dispatch_ns), ("report", report_ns), ("now", now_ns)):
        integer(value, name)
    require(dispatch_ns <= report_ns <= now_ns,
            "I refuse reversed live phase clocks")
    require(report_ns + ADMISSION_NS <= dispatch_ns + LIVE_CUTOFF_NS,
            "I refuse a late report marker")
    require(now_ns - report_ns <= REACTION_NS,
            "I refuse a late live reaction")
    return dispatch_ns + LIVE_CUTOFF_NS


def _observation_budgets(phases, values):
    pre_start, pre_end, sample_start, sample_end, post_start, post_end = values
    dispatch = stamp(phases["dispatch-start"])
    report = stamp(phases["report-returned"])
    require(pre_start < pre_end and sample_start < sample_end and post_start < post_end,
            "I refuse an empty observation bracket")
    live_cutoff = live_admission(dispatch, report, sample_start)
    require(report <= pre_start and sample_start - report <= REACTION_NS,
            "I refuse an identity query outside reaction")
    require(sample_end - sample_start <= SAMPLE_NS,
            "I refuse a sample over its fixed budget")
    require(post_end - sample_end <= POST_NS,
            "I refuse a post query over its fixed budget")
    require(post_end - report <= ADMISSION_NS,
            "I refuse an observation over its total budget")
    final_cutoff = stamp(phases["supervisor-status"], "parent_start_") + FINAL_PARENT_CUTOFF_NS
    require(post_end < live_cutoff, "I refuse a window crossing my live cutoff")
    require(post_end < final_cutoff, "I refuse a window crossing my parent cutoff")
    require(post_end < stamp(phases["supervisor-status"]),
            "I refuse a window crossing supervision or command terminal")


def _late_dispatch(phases, post_end):
    if "dispatch-returned" in phases:
        require(post_end < stamp(phases["dispatch-returned"]),
                "I refuse a window crossing a late-consumed dispatch return")


def validate_product_prefix(rows, window):
    """I share the unchanged product-phase/sample budgets across data schemas."""
    require(type(window) is dict and window.get("clock") == "CLOCK_MONOTONIC",
            "I refuse a foreign observation clock")
    phases = phase_chain(rows, window.get("parent_pid"), window.get("child_pid"))
    names = ("pre_start_ns", "pre_end_ns", "sample_start_ns", "sample_end_ns", "post_start_ns", "post_end_ns")
    values = [integer(window.get(name), name) for name in names]
    require(values == sorted(values), "I refuse reversed observation brackets")
    _observation_budgets(phases, values)
    _late_dispatch(phases, values[-1])
    return phases


def validate_window(rows, window):
    """I check scheduling only. Native identity, stacks and custody are separate."""
    require(type(window) is dict and window.get("clock") == "CLOCK_MONOTONIC",
            "I refuse a foreign observation clock")
    phases = phase_chain(rows, window.get("parent_pid"), window.get("child_pid"))
    dispatch = stamp(phases["dispatch-start"])
    report = stamp(phases["report-returned"])
    names = ("pre_start_ns", "pre_end_ns", "sample_start_ns", "sample_end_ns",
             "post_start_ns", "post_end_ns", "command_terminal_ns", "eof_ns")
    values = [integer(window.get(name), name) for name in names]
    require(values == sorted(values), "I refuse reversed observation brackets")
    pre_start, pre_end, sample_start, sample_end, post_start, post_end, terminal, eof = values
    _observation_budgets(phases, values[:6])
    require(stamp(phases["supervisor-status"]) <= terminal,
            "I refuse a window crossing supervision or command terminal")
    _late_dispatch(phases, post_end)
    require(eof - terminal <= FINAL_DRAIN_NS and
            window.get("stdout_eof") is True and window.get("stderr_eof") is True,
            "I refuse an incomplete or late final drain")
    drains = window.get("drain_ns")
    require(type(drains) is list and len(drains) >= 2,
            "I refuse missing drain iterations")
    for value in drains:
        integer(value, "drain iteration")
    require(drains == sorted(drains) and drains[0] <= dispatch and drains[-1] >= eof,
            "I refuse incomplete drain coverage")
    for left, right in zip(drains, drains[1:]):
        if right >= dispatch and left <= stamp(phases["supervisor-status"]):
            require(right - left <= DRAIN_GAP_NS,
                    "I refuse a shadow-window drain gap")
    # This result deliberately cannot be passed off as a native packet receipt.
    return {"kind": "phase_window_data_only", "phase_window_data_valid": True,
            "native_identity_checked": False, "raw_stack_checked": False,
            "descriptive_raw_report_valid": False,
            **{name: False for name in FALSE_CLAIMS}}


def receipt_claims(classification):
    require(classification in ("observation_refused", "descriptive_stack_valid"),
            "I refuse an unknown observation classification")
    return {"classification": classification,
            "descriptive_raw_report_valid": classification == "descriptive_stack_valid",
            "accepted_interior_postreport": False, "accepted_cleanup_cost": False,
            "accepted_cpu_attribution": False, "accepted_speedup": False,
            "original_gate_passed": False, "adopted": False, "release_accepted": False}


def validate_claims(claims):
    require(type(claims) is dict, "I refuse non-object claim flags")
    expected = receipt_claims(claims.get("classification"))
    require(claims.keys() == expected.keys() and
            all(type(claims[k]) is type(v) and claims[k] == v for k, v in expected.items()),
            "I refuse an extra or inconsistent claim flag")
