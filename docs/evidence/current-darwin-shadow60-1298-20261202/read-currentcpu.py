"""I read saved evidence and pinned Git code; I execute no retained product."""
from pathlib import Path
import hashlib
import ast
import tempfile
import json
import os
import re
import subprocess
import sys
import yaml
import zipfile

PRODUCT = "7eb2fbafa4354ac5466ba01811ec0974f711bb55"
OBSERVER = "d39ab46b328b43cebc623badb9f88cda9f59ede8"
HELPER_REV = "19a37b34b84771cc4bdfd1ecd38c40f72b69b532"
HELPER_PATH = "docs/evidence/disabled-trace-metadata-1298-20261202/read-focused-7e.py"
API_PINS = {'currentcpu-run-api.json': '32653db46495e632b83228efc98978e49560af14ae53a619412d3221ba77b580', 'currentcpu-jobs-api.json': 'dcffe5add9a6e578e9229a4b2a9d87e64682f00de943d4e49751ad6235cb22d1', 'currentcpu-artifacts-api.json': 'a37921a19c303112f2d503fb6f0373e78f5cc1ae8ec6f01de8cd014d074c15cc'}
PREFIX = ".test_output/shadow-completion-diagnostic/"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def phases(events, result):
    labels = ["dispatch-start", "report-start", "report-returned", "dispatch-returned",
              "completion-written", "flush-start", "flush-end", "supervisor-status"]
    assert [r["phase"] for r in events] == labels
    supervisor = events[-1]
    assert supervisor["pid"] == result["parent_pid"]
    assert supervisor["child_pid"] > 1 and supervisor["child_pid"] != supervisor["pid"]
    assert all(r["pid"] == supervisor["child_pid"] for r in events[:-1])
    assert all(r["clock_ok"] for r in events) and supervisor["parent_start_clock_ok"]
    assert supervisor["completed"] and supervisor["reaped"]
    assert not supervisor["parent_timeout"] and not supervisor["clock_failure"]
    assert supervisor["deadline_seconds"] == 60 and supervisor["exit_code"] == supervisor["signal"] == 0
    assert events[0]["value"] == 60 and events[1]["value"] == 1139
    assert all(events[n]["value"] == 1 for n in [2, 3, 4])
    assert result["exit_code"] == 0 and result["command_timeout"] is False
    assert result["qualification"] is False and result["original_release_gate_passed"] is False
    ns = lambda r: r["monotonic_seconds"] * 10**9 + r["monotonic_nanoseconds"]
    start = supervisor["parent_start_seconds"] * 10**9 + supervisor["parent_start_nanoseconds"]
    times = [(ns(r) - start) / 1e9 for r in events]
    assert times == sorted(times)  # My child may dispatch before its parent timestamps the fork.
    return dict(times_from_parent_start_seconds=dict(zip(labels, times)),
                dispatch_to_report_seconds=(ns(events[1]) - ns(events[0])) / 1e9,
                post_report_to_dispatch_return_seconds=(ns(events[3]) - ns(events[2])) / 1e9,
                parent_pid=supervisor["pid"], child_pid=supervisor["child_pid"])


def decode_phases(text):
    result=[];offset=0;decoder=json.JSONDecoder()
    while True:
        offset=text.find('{"event":"cseed-shadow-phase"',offset)
        if offset<0:return result
        row,size=decoder.raw_decode(text[offset:]);result.append(row);offset+=size


def verify_exit_tail(rows, events, parent, child):
    ns=lambda row:row['monotonic_seconds']*10**9+row['monotonic_nanoseconds']
    flush=next(row for row in events if row['phase']=='flush-end')
    assert flush['clock_ok'] and flush['pid']==child
    samples=[r for r in rows if r['event']=='sample']
    bad=[r for r in samples if r['usage_result'] or r['bsd_result']<=0]
    assert bad
    good=[r for r in samples if r not in bad]
    assert good and all(r['parent']==parent and r['pid']==child and r['bsd_result']==136 and r['exit_absolute']==0 and r['zombie'] is False for r in good)
    assert max(r['after_ns'] for r in good)<min(r['before_ns'] for r in bad)
    start=good[0]['start_absolute']; assert start>0
    assert len({r['exit_absolute'] for r in bad})==1
    assert len({(r['user_time'],r['system_time']) for r in bad})==1
    assert samples[-len(bad):]==bad
    assert bad[0]['exit_absolute']>max(r['after_absolute'] for r in good)
    assert bad[0]['user_time']>=good[-1]['user_time'] and bad[0]['system_time']>=good[-1]['system_time']
    assert [r['before_ns'] for r in bad]==sorted(r['before_ns'] for r in bad)
    for r in bad:
        assert r['pid']==child and r['usage_result']==0 and r['usage_errno']==0
        assert r['bsd_result']==0 and r['bsd_errno']==3
        assert r['before_ns']>=ns(flush) and r['after_ns']>=r['before_ns']
        assert r['start_absolute']==start and start<r['exit_absolute']<=r['before_absolute']<=r['after_absolute']
    return bad


def read(repo, data):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args],
                                       env=dict(os.environ, GIT_NO_REPLACE_OBJECTS="1",
                                                GIT_NO_LAZY_FETCH="1"))

    def api(name):
        raw = (data / name).read_bytes()
        assert sha(raw) == API_PINS[name], ("I refuse changed API bytes.", name)
        return json.loads(raw)

    run, jobs, artifacts = [api("currentcpu-" + n + "-api.json")
                            for n in ["run", "jobs", "artifacts"]]
    assert run["id"] == 46844944025 and run["head_sha"] == OBSERVER
    assert run["repository"]["full_name"] == "jordanhubbard/nanolang"
    assert run["status"] == "completed" and run["conclusion"] == "failure"
    assert run["run_attempt"] == 1 and run["event"] == "workflow_dispatch"
    assert jobs["total_count"] == len(jobs["jobs"]) == 1
    assert jobs["jobs"][0]["id"] == 143334739784 and jobs["jobs"][0]["conclusion"] == "failure"
    assert jobs["jobs"][0]["head_sha"] == OBSERVER
    assert artifacts["total_count"] == len(artifacts["artifacts"]) == 1
    artifact = artifacts["artifacts"][0]
    assert artifact["name"] == "shadow60-current-Darwin-diagnostic-" + OBSERVER
    assert artifact["workflow_run"]["head_sha"] == OBSERVER
    assert artifact["workflow_run"]["id"] == run["id"]
    path = data / ("darwin-currentcpu-" + str(artifact["id"]) + ".zip")
    archive = path.read_bytes()
    assert len(archive) == artifact["size_in_bytes"]
    assert "sha256:" + sha(archive) == artifact["digest"]
    # I reuse the reviewed Git-blob reader from my immutable receipt ancestor.
    # This is trusted repository reader code, not code from the runtime artifact.
    namespace = {"__name__": "pinned_evidence_helper"}
    exec(compile(git("show", HELPER_REV + ":" + HELPER_PATH), HELPER_PATH, "exec"), namespace)
    git_hashes = namespace["git_hashes"]
    entries = {}
    for row in git("ls-tree", "-r", "-z", PRODUCT).split(b"\0"):
        if not row:
            continue
        metadata, name = row.split(b"\t", 1)
        name = name.decode()
        if name.startswith("docs/evidence/"):
            continue
        mode, kind, _ = metadata.split()
        assert kind == b"blob" and mode in [b"100644", b"100755"]
        entries[name] = mode
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist()) == len(set(z.namelist())) and z.testzip() is None
        load = lambda n: json.loads(z.read(PREFIX + n))
        invocation, result = load("invocation.json"), load("result.json")
        before = load("identities-before.json")
        assert before == load("identities-after.json")
        root = invocation["cwd"]
        assert invocation["product_revision"] == PRODUCT and invocation["observer_revision"] == OBSERVER
        inside = {n[len(root) + 1:]: value for n, value in before.items() if n.startswith(root + "/")}
        assert set(entries) <= inside.keys()
        actual = {name: inside[name] for name in entries}
        previous_lazy = os.environ.get("GIT_NO_LAZY_FETCH")
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
        try:
            assert actual == git_hashes(repo, PRODUCT, actual)
        finally:
            if previous_lazy is None:
                os.environ.pop("GIT_NO_LAZY_FETCH", None)
            else:
                os.environ["GIT_NO_LAZY_FETCH"] = previous_lazy
        tools = [n for n in before if not n.startswith(root + "/")
                 or "/.test_output/retirement/selected-tools/" in n]
        images = ["bin/" + n for n in ["nanoc_c", "nano_virt", "nano_vm", "nvm2c",
                                       "nanoisa", "nano_aot_runtime.o"]]
        assert set(inside) - set(entries) == set(images) | {
            PREFIX + "run.py", ".test_output/retirement/selected-tools/cc",
            PREFIX + "ci_darwin_emitter_cpu.py", PREFIX + "cpu-observer.c", PREFIX + "cpu-observer"}
        for name in images:
            assert sha(z.read(name)) == before[root + "/" + name]
        seed = sha(z.read("bin/nanoc_c"))
        assert seed == "e64cbf8fd0732a6cbc74d1bfc7cf23288ea45f8ff12ef15773038d56fde1705e"
        assert seed == z.read(PREFIX + "retained-seed.sha256").decode().strip()
        workflow = yaml.load(git("show", OBSERVER + ":.github/workflows/shadow-completion-diagnostic.yml"),
                             Loader=yaml.BaseLoader)
        step = next(s for s in workflow["jobs"]["diagnostic"]["steps"]
                    if s.get("name") == "Observe one original emitter setup at the approved diagnostic limit")
        generated = re.search(
            r"cat > \.test_output/shadow-completion-diagnostic/run\.py <<'PY'\n(.*?)^PY$",
            step["run"], re.M | re.S).group(1).encode()
        assert generated == z.read(PREFIX + "run.py")
        assert sha(generated) == inside[PREFIX + "run.py"]
        adapter = git("show", OBSERVER + ":scripts/ci_darwin_emitter_cpu.py")
        assert adapter == z.read(PREFIX + "ci_darwin_emitter_cpu.py")
        assert sha(adapter) == inside[PREFIX + "ci_darwin_emitter_cpu.py"]
        collector = git("show", PRODUCT + ":scripts/ci_darwin_shadow_lifecycle.c")
        expected_collector = collector.replace(b"limit > 30000", b"limit > 60000").replace(
            b"struct timespec timeout = {0, 1000000L};", b"struct timespec timeout = {0, 10000000L};")
        assert expected_collector == z.read(PREFIX + "cpu-observer.c")
        assert sha(expected_collector) == inside[PREFIX + "cpu-observer.c"]
        assert sha(z.read(PREFIX + "cpu-observer")) == inside[PREFIX + "cpu-observer"]
        assert load("cpu-build.json")["returncode"] == 0
        assert set(load("cpu-controls.json")) == {"success", "late", "blocked"}
        for kind, result_control in load("cpu-controls.json").items():
            assert result_control["returncode"] == 0
            control_rows = [json.loads(line) for line in z.read(PREFIX + "cpu-control-" + kind + ".jsonl").decode().splitlines()]
            assert control_rows[-1]["event"] == "control" and control_rows[-1]["passed"] is True
            assert control_rows[-1]["kind"] == kind
        assert z.read(PREFIX + "cpu-helper.stdout") == z.read(PREFIX + "cpu-helper.stderr") == b""
        assert load("cpu-observation-status.json")["error"] is None
        assert load("cpu-validation.json") == {"passed": False, "error": "RuntimeError('I refuse failed CPU identity reads before child exit.')"}
        assert z.read(PREFIX + "command.stdout") == z.read(PREFIX + "command.stdout.raw")
        assert z.read(PREFIX + "command.stderr") == z.read(PREFIX + "command.stderr.raw")
        for row in load("cpu-workers.json"):
            assert row["returncode"] == 0 and row["forced_stop"] is False
        # I execute only these two trusted pinned Git reader functions, never
        # the preparation, subprocess driver or any artifact code/binary.
        tree = ast.parse(adapter)
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ["save", "validate"]]
        assert len(functions) == 2
        namespace_cpu = dict(json=json, re=re)
        exec(compile(ast.Module(body=functions, type_ignores=[]), "pinned-cpu-reader", "exec"), namespace_cpu)
        with tempfile.TemporaryDirectory(prefix="nano-cpu-readback-", dir=data) as temporary:
            target = Path(temporary)
            for name in ["cpu.jsonl", "command.stderr", "cpu-sampling.json", "cpu-workers.json",
                         "dispatch-start.sample.txt", "report-returned.sample.txt"]:
                (target / name).write_bytes(z.read(PREFIX + name))
            full_cpu = [json.loads(line) for line in (target / "cpu.jsonl").read_text().splitlines()]
            raw_events = decode_phases((target / "command.stderr").read_text())
            strict_phases = phases(raw_events, result)
            exit_tail = verify_exit_tail(full_cpu, raw_events, result["parent_pid"], strict_phases["child_pid"])
            # My declared projection excludes only independently verified
            # post-exit failed BSD reads. Full raw rows remain in the ZIP and
            # exit_tail. I do not change the original runtime refusal.
            projected = [row for row in full_cpu if row not in exit_tail]
            (target / "cpu.jsonl").write_text("".join(json.dumps(row)+"\n" for row in projected))
            namespace_cpu["validate"](target, result["parent_pid"], strict_phases["child_pid"])
            recomputed_cpu = json.loads((target / "cpu-readback.json").read_text())
            recomputed_cpu["excluded_verified_exit_tail"] = exit_tail
            recomputed_cpu["original_validation_passed"] = False
            recomputed_cpu["diagnostic_job_passed"] = False
            recomputed_cpu["acceptance_rule"] = "Post-hoc scoped interpretation, defined after the original CPU validation failed. I retain the failed job and all excluded rows."
            raw_samples = [r for r in full_cpu if r['event']=='sample']
            recomputed_cpu['raw_samples'] = len(raw_samples)
            recomputed_cpu['excluded_samples'] = len(exit_tail)
            recomputed_cpu['projection_rule'] = "Only the verified post-exit BSD ESRCH tail is excluded from the declared projection. Neither measured CPU interval can contain these rows."
            recomputed_cpu['excluded_file_positions'] = [i for i,r in enumerate(full_cpu) if r in exit_tail]
            recomputed_cpu['process_event_file_position'] = next(i for i,r in enumerate(full_cpu) if r['event']=='process-event')
            recomputed_cpu['process_event'] = next(r for r in full_cpu if r['event']=='process-event')
            recomputed_cpu['end_file_position'] = len(full_cpu)-1
            ns=lambda r:r['monotonic_seconds']*10**9+r['monotonic_nanoseconds']
            for interval in recomputed_cpu['intervals']:
                first,last=interval['first'],interval['last']
                start=ns(next(r for r in raw_events if r['phase']==interval['start']))
                end=ns(next(r for r in raw_events if r['phase']==interval['end']))
                raw_inside=[r for r in raw_samples if r['before_ns']>=start and r['after_ns']<=end]
                assert all(r not in exit_tail and r['bsd_result']==136 and r['usage_result']==0 for r in raw_inside)
                assert raw_inside[0]==first and raw_inside[-1]==last
                interval['raw_interval_samples']=len(raw_inside)
                interval['wall_bracket_seconds']=[(last['before_ns']-first['after_ns'])/1e9,(last['after_ns']-first['before_ns'])/1e9]
                interval['maximum_gap_ns']=max(b['before_ns']-a['after_ns'] for a,b in zip(raw_inside,raw_inside[1:]))
            clock=next(r for r in full_cpu if r['event']=='clock')
            scale=lambda n:n*clock['numer']//clock['denom']
            # Corroboration only: a declared 1ms clock-conversion allowance,
            # not a measured clock-resolution bound or an acceptance premise.
            exit_ticks=exit_tail[0]['exit_absolute'];allowance=1000000
            exit_bounds=[clock['before_ns']+scale(exit_ticks)-scale(clock['absolute'])-allowance,
                         clock['after_ns']+scale(exit_ticks)-scale(clock['absolute'])+allowance]
            recomputed_cpu['cross_clock_corroboration']=dict(exit_monotonic_bounds_ns=exit_bounds,
                allowance_ns=allowance,allowance_measured=False,acceptance_depends_on_this=False,
                note_exit_delivery_brackets_ns=[recomputed_cpu['process_event']['before_ns'],recomputed_cpu['process_event']['after_ns']],
                unexplained_delivery_lag_bounds_ns=[recomputed_cpu['process_event']['before_ns']-exit_bounds[1],recomputed_cpu['process_event']['after_ns']-exit_bounds[0]])
            recomputed_cpu['stack_observations']=[]
            for phase in ['dispatch-start','report-returned']:
                report=z.read(PREFIX+phase+'.sample.txt').decode()
                sampler_stderr=z.read(PREFIX+phase+'.sample.stderr').decode()
                assert 'Sampling process '+str(strict_phases['child_pid'])+' for 8 seconds with 10 milliseconds' in sampler_stderr
                assert 'Sampling completed, processing symbols...' in sampler_stderr
                assert 'Sample analysis of process '+str(strict_phases['child_pid'])+' written to file ' in sampler_stderr
                assert re.search(r'(?m)^Parent Process:\s+nanoc_c \['+str(result['parent_pid'])+r'\]',report)
                recomputed_cpu['stack_observations'].append(dict(phase=phase,requested_seconds=8,interval_ms=10,
                    completed_message=True,whole_phase_coverage=False,actual_capture_timestamps_retained=False,
                    bound='I verify the entire sampler process lies inside its phase; symbolication is included in that conservative bound.'))
        assert recomputed_cpu["descendants_cpu_included"] is False
        for interval in recomputed_cpu["intervals"]:
            first, last = interval["first"], interval["last"]
            for field in ["user", "system"]:
                ticks = last[field + "_time"] - first[field + "_time"]
                assert interval["observed_" + field + "_ticks"] == ticks
                clock = recomputed_cpu["mach_timebase"]
                assert interval["observed_" + field + "_seconds"] == (ticks * clock["numer"] // clock["denom"]) / 1e9
        assert invocation["command"][:2] == [root + "/bin/nanoc_c",
                                              root + "/tests/selfhost_shadow_emitter.nano"]
        assert invocation["command"][2] == "-o" and invocation["command_seconds"] == 300
        assert invocation["shadow_seconds"] == 60 and invocation["original_release_shadow_seconds"] == 10
        assert invocation["qualification"] is False and invocation["run_count"] == 1
        environment = invocation["environment"]
        assert environment["NANO_SHADOW_TIMEOUT_SECONDS"] == "60"
        assert environment["NANO_SHADOW_PHASE_TRACE"] == "1" and environment["NANO_SHADOW_TRACE"] is None
        assert environment["NANO_BUILD_CACHE"] == root + "/obj/module_cache"
        stderr = z.read(PREFIX + "command.stderr").decode()
        assert '{"event":"shadow-start"' not in stderr
        events, offset, decoder = [], 0, json.JSONDecoder()
        while True:
            offset = stderr.find('{"event":"cseed-shadow-phase"', offset)
            if offset < 0:
                break
            row, size = decoder.raw_decode(stderr[offset:])
            events.append(row)
            offset += size
        observed = phases(events, result)
        output = z.read(PREFIX + "emitter")
        assert sha(output) == result["output_sha256"] and output[:4] == bytes.fromhex("cffaedfe")
        assert int.from_bytes(output[4:8], "little") == 0x0100000c
        hosts = []
        for name, digest in load("present-host-libraries.json").items():
            raw = z.read(PREFIX + "present-host-inputs/" + digest + "-" + Path(name).name)
            assert sha(raw) == digest and raw[:4] == bytes.fromhex("cffaedfe")
            hosts.append(dict(path=name, sha256=digest, bytes=len(raw)))
        for name in ["storage.json", "before-build-storage.json", "before-observation-storage.json"]:
            records = load(name)
            assert records and all(r["free"] >= 20 * 1024**3 and r["free"] / r["total"] >= .10
                                   for r in records)
        return dict(run=run["id"], artifact=artifact["id"], archive_bytes=len(archive),
                    archive_sha256=sha(archive), outer_members=len(z.namelist()), product_revision=PRODUCT,
                    observer_revision=OBSERVER, guard_records=len(before), git_inputs=len(entries),
                    image_inputs=len(images), tool_hash_declarations_without_retained_bytes=len(tools),
                    generated_observer_bound=True, selected_tests=1139, command_exit0_and_report_1139=(result["exit_code"]==0 and events[1]["value"]==1139),
                    cpu_readback=recomputed_cpu, diagnostic_job_passed=False,
                    accepted_scope=["two interior child-only CPU intervals", "two contained partial-phase Apple stack samples", "exact retained input and archive bindings"],
                    not_accepted=["whole diagnostic job", "original10", "native suite", "platform", "release", "descendant CPU", "whole-phase stack coverage"],
                    present_hosts=hosts, **observed, original_release_gate_passed=False,
                    qualification=False, limits="The original CPU validator/job fail and remain failed. My declared interior-window projection excludes only verified post-exit BSD-identity failures; I preserve every excluded raw row. I sample this exact seed with fresh host/support/cache/SDK. Sampling perturbs timing. "
                    "I infer no historical-cache reproduction, paired speedup or original10 acceptance. "
                    "Tool hashes are unchanged declarations without copied tool bytes. Present host copies "
                    "are verified; I claim no complete SDK or every actually loaded library path.")


if __name__ == "__main__":
    print(json.dumps(read(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()), indent=2))
