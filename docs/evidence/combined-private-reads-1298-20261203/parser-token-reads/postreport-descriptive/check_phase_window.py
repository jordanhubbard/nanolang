"""I exercise my unexecuted observer's phase/window data boundary."""
import ast
import copy
import json
import importlib.util
import os
import re
from pathlib import Path
spec = importlib.util.spec_from_file_location("phase_window", Path(__file__).with_name("phase_window.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

results = []
EXPECTED_FALSE = ("accepted_interior_postreport", "accepted_cleanup_cost",
                  "accepted_cpu_attribution", "accepted_speedup", "original_gate_passed",
                  "adopted", "release_accepted")


def check(name, fn, refuse=False, message=None):
    try:
        fn()
    except p.Refusal as error:
        if not refuse or (message is not None and message not in str(error)):
            raise RuntimeError(name + ": unexpected refusal " + str(error)) from error
    else:
        if refuse:
            raise RuntimeError(name + ": missing refusal")
    results.append({"name": name, "passed": True})


def equal(left, right):
    if left != right:
        raise RuntimeError(repr(left) + " != " + repr(right))


def moment(row, nanos, prefix="monotonic_"):
    row[prefix + "seconds"], row[prefix + "nanoseconds"] = divmod(nanos, p.NS)


def phase(name, seconds, value=0, pid=200):
    row = {"event": p.EVENT, "phase": name, "pid": pid,
           "clock_ok": True, "value": value, "_stream": "stderr"}
    moment(row, int(seconds * p.NS))
    return row


def phase_ns(name, nanos, value=0, pid=200):
    row = phase(name, 0, value, pid)
    moment(row, nanos)
    equal(p.stamp(row), nanos)
    return row


def fixture():
    rows = [phase("dispatch-start", 100, 10), phase("report-start", 107.4, 1150),
            phase("report-returned", 107.5, 1)]
    status = phase("supervisor-status", 110, pid=100)
    status.pop("value")
    status.update(child_pid=200, wait_result=200, wait_status=9, reaped=True,
                  signal=9, exit_code=-1, parent_timeout=True, clock_failure=False,
                  completed=False, deadline_seconds=10, parent_start_clock_ok=True)
    moment(status, 100 * p.NS, "parent_start_")
    rows.append(status)
    window = dict(clock="CLOCK_MONOTONIC", parent_pid=100, child_pid=200,
                  pre_start_ns=107_510_000_000, pre_end_ns=107_530_000_000,
                  sample_start_ns=107_550_000_000, sample_end_ns=109_300_000_000,
                  post_start_ns=109_310_000_000, post_end_ns=109_350_000_000,
                  command_terminal_ns=110_010_000_000, eof_ns=110_020_000_000,
                  stdout_eof=True, stderr_eof=True,
                  drain_ns=list(range(99_990_000_000, 110_020_000_001, 5_000_000)))
    return rows, window


def changed(row_change=None, window_change=None):
    rows, window = fixture()
    if row_change:
        row_change(rows)
    if window_change:
        window_change(window)
    return p.validate_window(rows, window)


def parse(chunks, channel="stderr"):
    stream = p.PhaseStream(channel)
    for chunk in chunks:
        stream.feed(chunk)
    return stream.finish(), bytes(stream.raw)


def main():
    rows, window = fixture()
    wire = b"ordinary \xff output\n" + b"".join(
        json.dumps({k:v for k,v in row.items() if k != "_stream"}, separators=(",", ":")).encode() + b"\n" for row in rows)
    check("positive complete chain and schedule", lambda: p.validate_window(rows, window))
    check("every-byte split writes preserve raw bytes", lambda: equal(
        parse([bytes([byte]) for byte in wire]), (rows, wire)))
    reordered = json.dumps({"phase": "report-returned", "event": p.EVENT}).encode() + b"\n"
    check("valid reordered event key recognized", lambda: equal(len(parse([reordered])[0]), 1))
    check("valid leading whitespace recognized", lambda: equal(len(parse([b"  " + reordered])[0]), 1))
    check("different JSON event ignored", lambda: equal(parse([b'{"event":"other"}\n'])[0], []))
    check("embedded exact prefix refuses", lambda: parse([b'text ' + p.PREFIX + b'bad\n']), True, "glued phase")
    check("malformed column-zero exact prefix refuses", lambda: parse([p.PREFIX + b'bad\n']), True,
          "glued phase")
    check("malformed whitespace prefix refuses", lambda: parse([b' ' + p.PREFIX + b'bad\n']), True, "glued phase")
    check("malformed reordered event refuses", lambda: parse([b'{"phase":broken,"event":"cseed-shadow-phase"}\n']), True, "glued phase")
    check("incomplete phase EOF refuses", lambda: parse([wire[:-1]]), True, "incomplete final")
    check("incomplete ordinary EOF refuses conservatively", lambda: parse([b"text"]), True, "incomplete final")
    check("duplicate phase JSON keys refuse", lambda: parse([b' {"event":"cseed-shadow-phase","pid":1,"pid":2}\n']), True, "duplicate JSON")
    check("ordinary duplicate JSON keys ignored", lambda: equal(parse([b'{"other":1,"other":2}\n'])[0], []))
    for prefix in (b'', b'  '):
        for bad in (b'NaN', b'Infinity', b'-Infinity', b'"\xff"'):
            check("malformed numeric/UTF8 phase " + repr(prefix + bad), lambda prefix=prefix,bad=bad:
                  parse([prefix + b'{"value":' + bad + b',"event":"cseed-shadow-phase"}\n']), True,
                  "glued phase" if bad.startswith(b'"') else "nonfinite")
        check("deep JSON phase " + repr(prefix), lambda prefix=prefix: parse([
            prefix + b'{"event":"cseed-shadow-phase","value":' + b'[' * 2000 + b'0' + b']' * 2000 + b'}\n']), True, "nested JSON")
    check("phase on stdout refuses", lambda: parse([reordered], "stdout"), True, "phase on stdout")
    check("CRLF phase recognized", lambda: equal(len(parse([reordered[:-1] + b'\r\n'])[0]), 1))
    check("NUL-glued phase refuses", lambda: parse([b'\x00' + reordered]), True, "glued phase")
    check("oversized line refuses", lambda: parse([b'x' * (p.MAX_LINE_BYTES + 1)]), True, "oversized")
    for wrong in (bytearray(b'x'), memoryview(b'x')):
        check("nonbytes refuses " + type(wrong).__name__, lambda wrong=wrong: parse([wrong]), True, "non-byte")
    s = p.PhaseStream(); s.finish()
    check("feed after EOF refuses", lambda: s.feed(b'x'), True, "after EOF")
    check("double finish refuses", s.finish, True, "duplicate EOF")
    for name in ("dispatch-start", "report-start", "report-returned"):
        check("missing " + name, lambda name=name: changed(
            lambda rs: rs.__setitem__(slice(None), [r for r in rs if r["phase"] != name])), True,
              "early or foreign supervisor" if name == "report-returned" else "predecessor")
    check("duplicate phase refuses", lambda: changed(lambda rs: rs.insert(2, copy.deepcopy(rs[1]))), True, "duplicate phase")
    check("unknown phase refuses", lambda: changed(lambda rs: rs[1].update(phase="unknown")), True, "predecessor")
    check("foreign child pid refuses", lambda: changed(lambda rs: rs[1].update(pid=201)), True, "foreign child")
    check("foreign parent pid refuses", lambda: changed(lambda rs: rs[-1].update(pid=101)), True, "foreign supervisor")
    check("early supervisor refuses", lambda: changed(lambda rs: moment(rs[-1], 107_000_000_000)), True, "early supervisor stamp")
    check("failed product clock refuses", lambda: changed(lambda rs: rs[1].update(clock_ok=False)), True, "phase clock")
    check("reversed child clocks refuse", lambda: changed(lambda rs: moment(rs[1], 99 * p.NS)), True, "reversed child")
    check("nanosecond overflow refuses", lambda: changed(lambda rs: rs[1].update(monotonic_nanoseconds=p.NS)), True, "clock range")
    check("report routine failure refuses", lambda: changed(lambda rs: rs[2].update(value=0)), True, "report routine")
    check("changed shadow limit refuses", lambda: changed(lambda rs: rs[0].update(value=11)), True, "shadow deadline")
    for key in ("child_pid", "wait_result", "deadline_seconds", "wait_status", "signal", "exit_code",
                "parent_start_seconds", "parent_start_nanoseconds"):
        check("bool-as-int refuses " + key, lambda key=key: changed(lambda rs: rs[-1].__setitem__(key, True)), True, "invalid " + key)
    for key in ("reaped", "parent_timeout", "clock_failure", "completed", "parent_start_clock_ok"):
        check("int-as-bool refuses " + key, lambda key=key: changed(lambda rs: rs[-1].__setitem__(key, 1)), True, "untyped")
    for key, value in (("reaped", False), ("clock_failure", True), ("parent_start_clock_ok", False),
                       ("child_pid", 201), ("wait_result", 201), ("deadline_seconds", 11)):
        check("invalid supervision " + key, lambda key=key, value=value: changed(
            lambda rs: rs[-1].__setitem__(key, value)), True, "invalid supervision")
    for key, value in (("signal", 14), ("exit_code", 0)):
        check("inconsistent signal " + key + str(value), lambda key=key, value=value: changed(
            lambda rs: rs[-1].__setitem__(key, value)), True, "inconsistent signalled")
    for raw in (0x109, 32):
        check("noncanonical signal " + str(raw), lambda raw=raw: changed(lambda rs: rs[-1].update(wait_status=raw)), True, "noncanonical")
    check("stopped wait status refuses", lambda: changed(lambda rs: rs[-1].update(wait_status=0x137f)), True, "stopped")
    check("unexplained signal refuses", lambda: changed(lambda rs: rs[-1].update(wait_status=15, signal=15)), True, "unexplained")
    check("kill without parent timeout refuses", lambda: changed(lambda rs: rs[-1].update(parent_timeout=False)), True, "unexplained")
    check("SIGALRM without parent timeout allowed as data", lambda: changed(
        lambda rs: rs[-1].update(parent_timeout=False, wait_status=14, signal=14)))
    check("SIGALRM with parent timeout allowed as data", lambda: changed(
        lambda rs: rs[-1].update(wait_status=14, signal=14)))
    check("normal exit missing dispatch refuses", lambda: changed(
        lambda rs: rs[-1].update(wait_status=0, signal=0, exit_code=0)), True, "incomplete phase chain")
    check("completed missing dispatch refuses", lambda: changed(lambda rs: rs[-1].update(completed=True)), True, "completion without")
    def decoder_oracle():
        accepted = 0
        for raw in range(65536):
            # I admit only canonical shared terminal encodings with Darwin's
            # 1..31 signal domain; I reject all stop/continue and junk bits.
            expected = ((os.WIFEXITED(raw) and raw % 256 == 0) or
                        (os.WIFSIGNALED(raw) and raw < 256 and 1 <= os.WTERMSIG(raw) <= 31))
            try:
                got = p.decode_wait_status(raw)
            except p.Refusal:
                equal(expected, False)
                continue
            equal(expected, True)
            equal(os.WIFSTOPPED(raw), False)
            equal(got["kind"], "exited" if os.WIFEXITED(raw) else "signalled")
            equal(got["signal"], 0 if os.WIFEXITED(raw) else os.WTERMSIG(raw))
            equal(got["exit_code"], os.WEXITSTATUS(raw) if os.WIFEXITED(raw) else -1)
            accepted += 1
        equal(accepted, 318)
    check("all 65536 wait encodings checked against independent OS decoder", decoder_oracle)
    check("core-bit SIGKILL decoded", lambda: equal(p.decode_wait_status(0x89)["signal"], 9))
    check("Darwin signal 31 decoded", lambda: equal(p.decode_wait_status(31)["signal"], 31))
    check("signal 32 refused", lambda: p.decode_wait_status(32), True, "noncanonical")
    check("old 8.43-second report refuses before attach", lambda: p.live_admission(
        100 * p.NS, 108_430_000_000, 108_440_000_000), True, "late report marker")
    check("reaction over 100ms refuses before attach", lambda: p.live_admission(
        100 * p.NS, 107_500_000_000, 107_600_000_001), True, "late live reaction")
    check("live admission boundary allowed", lambda: equal(p.live_admission(
        100 * p.NS, 107_900_000_000, 108_000_000_000), 109_900_000_000))
    check("live report boundary plus 1ns refuses", lambda: p.live_admission(
        100*p.NS, 107_900_000_001, 107_900_000_002), True, "late report")
    def crosses_live_cutoff():
        rs, w = fixture()
        moment(rs[2], 107_900_000_000)
        moment(rs[-1], 100_100_000_000, "parent_start_")
        w.update(pre_start_ns=107_910_000_000, pre_end_ns=107_930_000_000,
                 sample_start_ns=108_000_000_000, sample_end_ns=109_800_000_000,
                 post_start_ns=109_810_000_000, post_end_ns=109_900_000_000)
        p.validate_window(rs, w)
    check("whole window at live cutoff refuses independently", crosses_live_cutoff,
          True, "live cutoff")
    check("foreign window clock refuses", lambda: changed(window_change=lambda w: w.update(clock="CLOCK_REALTIME")), True, "foreign observation clock")
    check("sample over 1800ms refuses", lambda: changed(window_change=lambda w: w.update(
        sample_end_ns=109_350_000_001, post_start_ns=109_350_000_002, post_end_ns=109_350_000_003)), True, "sample over")
    check("post query over 100ms refuses", lambda: changed(window_change=lambda w: w.update(post_end_ns=109_400_000_001)), True, "post query over")
    check("final parent cutoff independent of live cutoff", lambda: changed(
        lambda rs: moment(rs[-1], 99_400_000_000, "parent_start_")), True, "parent cutoff")
    check("parent start before child dispatch allowed", lambda: changed(
        lambda rs: moment(rs[-1], 99_900_000_000, "parent_start_")))
    check("parent start after child dispatch allowed", lambda: changed(
        lambda rs: moment(rs[-1], 100_100_000_000, "parent_start_")))
    check("window crosses late-consumed dispatch return", lambda: changed(
        lambda rs: rs.insert(-1, phase("dispatch-returned", 109.34, 1))), True, "late-consumed dispatch")
    check("window before later dispatch allowed as data", lambda: changed(
        lambda rs: rs.insert(-1, phase("dispatch-returned", 109.4, 1))))
    check("SIGSEGV after dispatch refuses", lambda: changed(
        lambda rs: (rs.insert(-1, phase("dispatch-returned", 109.4, 1)),
                    rs[-1].update(wait_status=11, signal=11, parent_timeout=False))), True, "unexplained")
    check("glued late dispatch with SIGALRM refuses at parser", lambda: parse([
        wire + b'partial-text' + json.dumps({k:v for k,v in phase("dispatch-returned",109.3,1).items() if k != "_stream"},
                                            separators=(",", ":")).encode() + b'\n']), True, "glued phase")
    def normal_complete():
        rs, w = fixture()
        rs[-1].update(wait_status=0, signal=0, exit_code=0, completed=True, parent_timeout=False)
        rs[-1:-1] = [phase("dispatch-returned", 109.4, 1), phase("completion-written", 109.5, 1),
                      phase("flush-start", 109.6), phase("flush-end", 109.7)]
        p.validate_window(rs, w)
    check("complete normal exit allowed as scheduling data only", normal_complete)
    def normal_mutation(exit_code=0, completed=True, dispatch_value=1, completion_value=1):
        rs, w = fixture()
        rs[-1].update(wait_status=exit_code << 8, signal=0, exit_code=exit_code,
                      completed=completed, parent_timeout=False)
        rs[-1:-1] = [phase("dispatch-returned", 109.4, dispatch_value),
                      phase("completion-written", 109.5, completion_value),
                      phase("flush-start", 109.6), phase("flush-end", 109.7)]
        p.validate_window(rs, w)
    check("normal success with completed false refuses", lambda: normal_mutation(completed=False), True, "normal completion")
    check("normal failure with success markers refuses", lambda: normal_mutation(exit_code=1), True, "normal completion")
    check("completion true after dispatch false refuses", lambda: normal_mutation(dispatch_value=0), True, "failed dispatch")
    check("consistent failed normal invocation remains descriptive data only", lambda: normal_mutation(
        exit_code=1, completed=False, dispatch_value=0, completion_value=0))
    check("late final drain refuses", lambda: changed(window_change=lambda w: w.update(eof_ns=112_010_000_001)), True, "final drain")
    for key in ("stdout_eof", "stderr_eof"):
        check("missing " + key, lambda key=key: changed(window_change=lambda w: w.__setitem__(key, False)), True, "final drain")
    check("missing drain coverage refuses", lambda: changed(window_change=lambda w: w.update(drain_ns=[108*p.NS, 110*p.NS])), True, "drain coverage")
    check("blocking drain gap refuses", lambda: changed(window_change=lambda w: w.__setitem__("drain_ns",
        [x for x in w["drain_ns"] if not 108_000_000_000 < x < 108_020_000_000])), True, "drain gap")
    check("sample exact budget allowed", lambda: changed(window_change=lambda w: w.update(
        sample_end_ns=109_350_000_000, post_start_ns=109_360_000_000, post_end_ns=109_400_000_000)))
    check("post exact budget allowed", lambda: changed(window_change=lambda w: w.update(post_end_ns=109_400_000_000)))
    check("parent cutoff minus 1ns allowed", lambda: changed(
        lambda rs: moment(rs[-1], 99_450_000_001, "parent_start_")))
    check("parent cutoff equality refuses", lambda: changed(
        lambda rs: moment(rs[-1], 99_450_000_000, "parent_start_")), True, "parent cutoff")
    check("dispatch equality refuses", lambda: changed(
        lambda rs: rs.insert(-1, phase_ns("dispatch-returned", 109_350_000_000, 1))), True, "late-consumed dispatch")
    check("dispatch 1ns later allowed", lambda: changed(
        lambda rs: rs.insert(-1, phase_ns("dispatch-returned", 109_350_000_001, 1))))
    for left, right in (("pre_start_ns", "pre_end_ns"), ("sample_start_ns", "sample_end_ns"),
                        ("post_start_ns", "post_end_ns")):
        check("empty bracket refuses " + left, lambda left=left,right=right: changed(
            window_change=lambda w: w.__setitem__(right, w[left])), True, "empty observation")
    check("drain gap exactly 10ms allowed", lambda: changed(window_change=lambda w: w.__setitem__("drain_ns",
        [x for x in w["drain_ns"] if x != 108_005_000_000])))
    def drain_plus_one(w):
        w["drain_ns"].remove(108_005_000_000)
        w["drain_ns"][w["drain_ns"].index(108_010_000_000)] += 1
    check("drain gap 10ms plus 1ns refuses", lambda: changed(window_change=drain_plus_one), True, "drain gap")
    check("coverage stops before EOF refuses", lambda: changed(window_change=lambda w: w.update(
        drain_ns=[x for x in w["drain_ns"] if x < w["eof_ns"]])), True, "drain coverage")
    check("partial component exact output cannot accept native report", lambda: equal(
        p.validate_window(rows, window), {
            "kind": "phase_window_data_only", "phase_window_data_valid": True,
            "native_identity_checked": False, "raw_stack_checked": False,
            "descriptive_raw_report_valid": False, "accepted_interior_postreport": False,
            "accepted_cleanup_cost": False, "accepted_cpu_attribution": False,
            "accepted_speedup": False, "original_gate_passed": False, "adopted": False,
            "release_accepted": False}))
    for classification in ("observation_refused", "descriptive_stack_valid"):
        check("valid claim schema " + classification, lambda classification=classification:
              p.validate_claims(p.receipt_claims(classification)))
        for name in EXPECTED_FALSE:
            claims = p.receipt_claims(classification)
            claims[name] = True
            check("false-only claim " + classification + name,
                  lambda claims=claims: p.validate_claims(claims), True, "claim flag")
    check("extra claim key refuses", lambda: p.validate_claims(
        dict(p.receipt_claims("observation_refused"), accepted_unknown=False)), True, "claim flag")
    claims = p.receipt_claims("observation_refused")
    claims["descriptive_raw_report_valid"] = True
    check("refusal never descriptive-valid", lambda: p.validate_claims(claims), True, "claim flag")
    def source_claim_guard():
        tree = ast.parse(Path(p.__file__).read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "receipt_claims")
        returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
        equal(len(returns), 1)
        returned = returns[0].value
        pairs = dict(zip((k.value for k in returned.keys), returned.values))
        equal(set(p.FALSE_CLAIMS), set(EXPECTED_FALSE))
        equal(set(pairs), {"classification", "descriptive_raw_report_valid", *EXPECTED_FALSE})
        for key in EXPECTED_FALSE:
            equal(ast.dump(pairs[key]), ast.dump(ast.Constant(False)))
        for n in ast.walk(tree):
            if isinstance(n, ast.Dict):
                for key, value in zip(n.keys, n.values):
                    if isinstance(key, ast.Constant) and key.value in EXPECTED_FALSE:
                        equal(ast.dump(value), ast.dump(ast.Constant(False)))
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id in EXPECTED_FALSE:
                        equal(ast.dump(n.value), ast.dump(ast.Constant(False)))
    check("writer source has exactly fixed false-only claim keys", source_claim_guard)
    def fields_pin():
        root = Path(__file__).resolve().parents[5]
        header = (root/'src/runtime/shadow_observation.h').read_text()
        before, after = header.split('static inline void nl_shadow_observe_status', 1)
        def keys(text):
            literals = re.findall(r'"(?:[^"\\]|\\.)*"', text)
            return set(re.findall(r'"([a-z_]+)":', ''.join(ast.literal_eval(x) for x in literals)))
        equal(keys(before), set(rows[0]) - {"_stream"})
        equal(keys(after), set(rows[-1]) - {"_stream"})
    check("fixture field names extracted from actual C format literals", fields_pin)
    print(json.dumps({"kind": "phase_window_source_data_controls", "passed": len(results),
                      "native_execution": False, "controls": results}, indent=2))


if __name__ == "__main__":
    main()
