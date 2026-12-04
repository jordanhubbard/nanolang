"""I validate raw Darwin identity data; I grant no stack acceptance."""
import importlib.util
import json
import os
from pathlib import Path
import re

_spec = importlib.util.spec_from_file_location("identity_phase_boundary", Path(__file__).with_name("phase_window.py"))
_phase = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_phase)
Refusal, require, integer = _phase.Refusal, _phase.require, _phase.integer

# I qualify only the pinned Darwin ARM64 ABI. My native helper also requires
# these sizeof/constant values at compile time; coherent short reads cannot
# redefine the ABI in a packet. Mach absolute starts remain opaque tokens.
BSD_BYTES = 136
PATH_CAPACITY = 4096
MAX_QUERY_BYTES = 2 * PATH_CAPACITY * 2 + 8192
STATES = {"SRUN": 2, "SSLEEP": 3, "SZOMB": 5, "SSTOP": 4}


def object_keys(value, keys, label):
    require(type(value) is dict and set(value) == set(keys.split()),
            "I refuse an unexpected " + label + " schema")


def parse_query(raw):
    require(type(raw) is bytes and len(raw) <= MAX_QUERY_BYTES,
            "I refuse an oversized or non-byte identity document")
    require(len(raw) > 0 and raw.endswith(b"\n") and raw.count(b"\n") == 1,
            "I refuse an incomplete identity document")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_phase.unique_object,
                          parse_constant=lambda _: (_ for _ in ()).throw(Refusal("I refuse nonfinite identity JSON")))
    except Refusal:
        raise
    except (ValueError, UnicodeError, RecursionError) as error:
        raise Refusal("I refuse malformed identity JSON") from error


def clock_bracket(row, label):
    require(row.get("clock") == "CLOCK_MONOTONIC" and
            row.get("before_ok") is True and row.get("after_ok") is True,
            "I refuse a failed or foreign " + label + " clock")
    before = integer(row.get("before_ns"), label + " start")
    after = integer(row.get("after_ns"), label + " end")
    require(before < after, "I refuse a reversed or empty " + label + " bracket")
    return before, after


def bsd_read(row, pid, ppid, label):
    object_keys(row, "result errno expected_size pid ppid status start_seconds start_microseconds", label)
    for name in row:
        integer(row[name], label + " " + name)
    require(row["expected_size"] == BSD_BYTES and row["result"] == BSD_BYTES,
            "I refuse a short or incompatible " + label + " read")
    require(row["pid"] == pid and row["ppid"] == ppid,
            "I refuse a wrong " + label + " parent chain")
    require(row["status"] in (STATES["SRUN"], STATES["SSLEEP"]),
            "I refuse a zombie, stopped or non-live " + label)
    require(row["start_seconds"] > 0 and row["start_microseconds"] < 1_000_000,
            "I refuse an invalid " + label + " generation")
    return (pid, ppid, row["start_seconds"], row["start_microseconds"])


def process_read(row, pid, ppid, path_bytes, label):
    object_keys(row, "pid clock before_ok after_ok before_ns after_ns first_bsd usage path second_bsd", label)
    integer(row["pid"], label + " pid", 1)
    require(row["pid"] == pid, "I refuse a wrong " + label + " pid")
    bracket = clock_bracket(row, label)
    first = bsd_read(row["first_bsd"], pid, ppid, label + " first BSD")
    second = bsd_read(row["second_bsd"], pid, ppid, label + " second BSD")
    require(first == second, "I refuse a generation change between BSD reads")
    usage = row["usage"]
    object_keys(usage, "result errno start_absolute exit_absolute", label + " usage")
    integer(usage["result"], "usage result", -1)
    integer(usage["errno"], "usage errno")
    require(usage["result"] == 0, "I refuse a failed usage read")
    start = integer(usage["start_absolute"], "opaque start", 1)
    exit_token = integer(usage["exit_absolute"], "opaque exit")
    require(start < 2**64 and exit_token == 0, "I refuse an exited or invalid opaque generation")
    path = row["path"]
    object_keys(path, "result errno capacity nul_terminated bytes_hex", label + " path")
    integer(path["result"], "path result")
    integer(path["errno"], "path errno")
    integer(path["capacity"], "path capacity")
    encoded = path["bytes_hex"]
    require(type(encoded) is str and re.fullmatch(r"(?:[0-9a-f]{2})+", encoded) is not None,
            "I refuse a noncanonical path encoding")
    raw_path = bytes.fromhex(encoded)
    # proc_pidpath returns strlen(buffer), excluding its terminating NUL.
    require(path["nul_terminated"] is True and path["capacity"] == PATH_CAPACITY and
            path["result"] == len(raw_path) < PATH_CAPACITY and b"\0" not in raw_path,
            "I refuse a failed or truncated path read")
    require(raw_path == path_bytes, "I refuse a wrong retained executable path")
    return (pid, first[2], first[3], start), bracket


def query_header(packet, *, controller_pid, parent_pid, child_pid, helper_pid,
                  executable, outer_start_ns, outer_end_ns, helper_returncode,
                  allowed_returncodes=(0,)):
    for label, value in (("controller", controller_pid), ("parent", parent_pid),
                         ("child", child_pid), ("helper", helper_pid)):
        integer(value, label + " pid", 1)
    require(len({controller_pid, parent_pid, child_pid, helper_pid}) == 4,
            "I refuse ambiguous owned process identities")
    integer(helper_returncode, "helper returncode", -255)
    require(helper_returncode in allowed_returncodes, "I refuse a failed identity helper")
    before = integer(outer_start_ns, "outer identity start")
    after = integer(outer_end_ns, "outer identity end")
    require(before < after, "I refuse a reversed outer identity bracket")
    require(type(executable) in (str, bytes) and os.path.isabs(executable),
            "I refuse a non-absolute retained executable path")
    path_bytes = os.fsencode(executable)
    require(os.path.normpath(executable) == executable,
            "I refuse a non-normalized retained executable path")
    require(b"\0" not in path_bytes and len(path_bytes) < PATH_CAPACITY,
            "I refuse an invalid retained executable path")
    object_keys(packet, "kind clock helper_pid helper_ppid before_ok before_ns state_constants parent child after_ok after_ns", "query")
    require(packet["kind"] == "raw_darwin_parent_child_identity", "I refuse a foreign identity helper kind")
    integer(packet["helper_pid"], "reported helper pid", 1)
    integer(packet["helper_ppid"], "reported helper ppid", 1)
    require(packet["helper_pid"] == helper_pid and packet["helper_ppid"] == controller_pid,
            "I refuse a foreign identity helper owner")
    object_keys(packet["state_constants"], "SRUN SSLEEP SZOMB SSTOP", "state constants")
    require(all(type(packet["state_constants"][k]) is int and packet["state_constants"][k] == v
                for k, v in STATES.items()), "I refuse incompatible native state constants")
    whole_start, whole_end = clock_bracket(packet, "query")
    return before, after, whole_start, whole_end, path_bytes


def _query_parent(packet, *, controller_pid, parent_pid, child_pid, helper_pid,
                  executable, outer_start_ns, outer_end_ns, helper_returncode,
                  allowed_returncodes=(0,)):
    before, after, whole_start, whole_end, path_bytes = query_header(
        packet, controller_pid=controller_pid, parent_pid=parent_pid, child_pid=child_pid,
        helper_pid=helper_pid, executable=executable, outer_start_ns=outer_start_ns,
        outer_end_ns=outer_end_ns, helper_returncode=helper_returncode,
        allowed_returncodes=allowed_returncodes)
    parent, parent_bracket = process_read(packet["parent"], parent_pid, controller_pid, path_bytes, "parent")
    return before, after, whole_start, whole_end, path_bytes, parent, parent_bracket


def validate_query(packet, *, controller_pid, parent_pid, child_pid, helper_pid,
                   executable, outer_start_ns, outer_end_ns, helper_returncode,
                   expected_generations=None):
    """I require Popen-owned context supplied independently of helper output."""
    before, after, whole_start, whole_end, path_bytes, parent, parent_bracket = _query_parent(
        packet, controller_pid=controller_pid, parent_pid=parent_pid, child_pid=child_pid,
        helper_pid=helper_pid, executable=executable, outer_start_ns=outer_start_ns,
        outer_end_ns=outer_end_ns, helper_returncode=helper_returncode)
    child, child_bracket = process_read(packet["child"], child_pid, parent_pid, path_bytes, "child")
    require(before <= whole_start <= parent_bracket[0] < parent_bracket[1] <=
            child_bracket[0] < child_bracket[1] <= whole_end <= after,
            "I refuse identity reads outside their collection brackets")
    generations = {"parent": parent, "child": child}
    if expected_generations is not None:
        require(type(expected_generations) is dict and set(expected_generations) == {"parent", "child"},
                "I refuse an invalid expected-generation schema")
        for role, token in generations.items():
            expected = expected_generations[role]
            require(type(expected) in (list, tuple) and len(expected) == 4 and
                    all(type(x) is int and x > 0 for x in expected[:2]) and
                    type(expected[2]) is int and 0 <= expected[2] < 1_000_000 and
                    type(expected[3]) is int and 0 < expected[3] < 2**64,
                    "I refuse an invalid expected-generation token")
            require(tuple(expected) == token, "I refuse a changed " + role + " generation")
    return {"kind": "identity_data_only", "generations": generations,
            "outer_bracket_ns": [before, after], "descriptive_raw_report_valid": False}


def validate_pair(pre_packet, post_packet, *, pre_context, post_context,
                  sample_start_ns, sample_end_ns):
    """I require both snapshots, unchanged generations and a contained sample."""
    keys = {"controller_pid", "parent_pid", "child_pid", "helper_pid", "executable",
            "outer_start_ns", "outer_end_ns", "helper_returncode"}
    require(type(pre_context) is dict and type(post_context) is dict and
            set(pre_context) == set(post_context) == keys,
            "I refuse incomplete paired identity contexts")
    for name in ("controller_pid", "parent_pid", "child_pid", "executable"):
        require(type(pre_context[name]) is type(post_context[name]) and
                pre_context[name] == post_context[name],
                "I refuse changed paired identity context")
    pre = validate_query(pre_packet, **pre_context)
    post = validate_query(post_packet, **post_context,
                          expected_generations=pre["generations"])
    start = integer(sample_start_ns, "sample identity start")
    end = integer(sample_end_ns, "sample identity end")
    require(pre["outer_bracket_ns"][1] <= start < end <= post["outer_bracket_ns"][0],
            "I refuse a sample outside paired identity brackets")
    return {"kind": "paired_identity_data_only", "generations": post["generations"],
            "pre_outer_bracket_ns": pre["outer_bracket_ns"],
            "post_outer_bracket_ns": post["outer_bracket_ns"],
            "descriptive_raw_report_valid": False}


def decode_unlive(packet, *, state, expected_generations, **context):
    """I decode negative native facts, never a successful live observation.

    'absent' means two ESRCH BSD reads, not proof of an earlier reap. My
    controller must additionally bind the owning fixture's actual reap record.
    A zombie may still have successful usage/path APIs, and helper exit 0.
    """
    require(state in ("zombie", "absent"), "I refuse an unknown negative identity state")
    require(type(expected_generations) is dict and set(expected_generations) == {"parent", "child"},
            "I refuse a missing negative expected-generation pair")
    expected = {}
    for role, value in expected_generations.items():
        require(type(value) in (list, tuple) and len(value) == 4 and
                all(type(x) is int and x > 0 for x in value[:2]) and
                type(value[2]) is int and 0 <= value[2] < 1_000_000 and
                type(value[3]) is int and 0 < value[3] < 2**64,
                "I refuse an invalid negative expected-generation token")
        expected[role] = tuple(value)
    keys = {"controller_pid", "parent_pid", "child_pid", "helper_pid", "executable",
            "outer_start_ns", "outer_end_ns", "helper_returncode"}
    require(set(context) == keys, "I refuse an incomplete negative identity context")
    before, after, whole_start, whole_end, path_bytes, parent, parent_bracket = _query_parent(
        packet, **context, allowed_returncodes=(0, 2))
    require(parent == expected["parent"], "I refuse a changed negative-query parent generation")
    pid, ppid = context["child_pid"], context["parent_pid"]
    require(expected["child"][0] == pid, "I refuse a wrong negative expected child pid")
    child = packet["child"]
    object_keys(child, "pid clock before_ok after_ok before_ns after_ns first_bsd usage path second_bsd", "negative child")
    integer(child["pid"], "negative child pid", 1)
    require(child["pid"] == pid, "I refuse a foreign negative child pid")
    child_bracket = clock_bracket(child, "negative child")
    require(before <= whole_start <= parent_bracket[0] < parent_bracket[1] <=
            child_bracket[0] < child_bracket[1] <= whole_end <= after,
            "I refuse negative reads outside collection brackets")
    for name in ("first_bsd", "second_bsd"):
        row = child[name]
        object_keys(row, "result errno expected_size pid ppid status start_seconds start_microseconds", "negative BSD")
        for key, value in row.items():
            integer(value, "negative BSD " + key)
        require(row["expected_size"] == BSD_BYTES, "I refuse an incompatible negative BSD ABI")
        if state == "zombie":
            require(row["result"] == BSD_BYTES and row["status"] == STATES["SZOMB"],
                    "I refuse an unproved full-BSD zombie")
            require((row["pid"], row["start_seconds"], row["start_microseconds"]) == expected["child"][:3] and
                    row["ppid"] == ppid, "I refuse a changed or foreign zombie generation")
        else:
            require(row["result"] == 0 and row["errno"] == 3 and
                    all(row[k] == 0 for k in ("pid", "ppid", "status", "start_seconds", "start_microseconds")),
                    "I refuse unproved ESRCH absence")
    usage = child["usage"]
    object_keys(usage, "result errno start_absolute exit_absolute", "negative usage")
    integer(usage["result"], "negative usage result", -1)
    integer(usage["errno"], "negative usage errno")
    for key in ("start_absolute", "exit_absolute"):
        integer(usage[key], "negative " + key)
        require(usage[key] < 2**64, "I refuse an invalid negative opaque token")
    mach_start_verified = usage["result"] == 0
    if mach_start_verified:
        require(state == "zombie" and usage["start_absolute"] == expected["child"][3],
                "I refuse a changed zombie Mach generation or a present absent process")
    else:
        require(usage == {"result": -1, "errno": 3, "start_absolute": 0, "exit_absolute": 0},
                "I refuse an unexplained negative usage failure")
    path = child["path"]
    object_keys(path, "result errno capacity nul_terminated bytes_hex", "negative path")
    integer(path["result"], "negative path result")
    integer(path["errno"], "negative path errno")
    integer(path["capacity"], "negative path capacity")
    require(path["capacity"] == PATH_CAPACITY and path["nul_terminated"] is True,
            "I refuse a truncated negative path")
    if path["result"] == 0:
        require(path["errno"] == 3 and path["bytes_hex"] == "",
                "I refuse an unexplained negative path failure")
    else:
        encoded = path["bytes_hex"]
        require(state == "zombie" and type(encoded) is str and
                re.fullmatch(r"(?:[0-9a-f]{2})+", encoded) is not None,
                "I refuse a present absent path or invalid zombie path encoding")
        raw = bytes.fromhex(encoded)
        require(path["result"] == len(raw) < PATH_CAPACITY and raw == path_bytes,
                "I refuse a foreign or inconsistent zombie path")
    # Both BSD reads succeed for a zombie; the parent's APIs already passed.
    api_collection_ok = state == "zombie" and mach_start_verified and path["result"] > 0
    require(context["helper_returncode"] == (0 if api_collection_ok else 2),
            "I refuse an inconsistent negative helper exit")
    return {"kind": "negative_identity_data_only", "state": state,
            "bsd_generation_matched": state == "zombie", "mach_start_verified": mach_start_verified,
            "owner_reap_not_checked": True, "descriptive_raw_report_valid": False}
