"""I read saved evidence and pinned Git code; I execute no retained product."""
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import yaml
import zipfile

PRODUCT = "7eb2fbafa4354ac5466ba01811ec0974f711bb55"
OBSERVER = "de85142562a208eda0065ed4c30b12ef04e92e4a"
HELPER_REV = "19a37b34b84771cc4bdfd1ecd38c40f72b69b532"
HELPER_PATH = "docs/evidence/disabled-trace-metadata-1298-20261202/read-focused-7e.py"
API_PINS = {'current60-run-api.json': 'b4d906f3b3ed3e7224d875605b0d4575c8493328bfd6ba5f5763fdc5eceba050', 'current60-jobs-api.json': 'e943fb4c67622a2ce5da3d0866f01651f4f9d89213e0ffafd27ebc99451e8fe6', 'current60-artifacts-api.json': '4db31f5a84b0dfefb1fca82e24c34b25e92ee5cad3913ab748dd6f4ec9977116'}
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


def read(repo, data):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args],
                                       env=dict(os.environ, GIT_NO_REPLACE_OBJECTS="1",
                                                GIT_NO_LAZY_FETCH="1"))

    def api(name):
        raw = (data / name).read_bytes()
        assert sha(raw) == API_PINS[name], ("I refuse changed API bytes.", name)
        return json.loads(raw)

    run, jobs, artifacts = [api("current60-" + n + "-api.json")
                            for n in ["run", "jobs", "artifacts"]]
    assert run["id"] == 46836755869 and run["head_sha"] == OBSERVER
    assert run["repository"]["full_name"] == "jordanhubbard/nanolang"
    assert run["status"] == "completed" and run["conclusion"] == "success"
    assert run["run_attempt"] == 1 and run["event"] == "workflow_dispatch"
    assert jobs["total_count"] == len(jobs["jobs"]) == 1
    assert jobs["jobs"][0]["id"] == 143306997804 and jobs["jobs"][0]["conclusion"] == "success"
    assert jobs["jobs"][0]["head_sha"] == OBSERVER
    assert artifacts["total_count"] == len(artifacts["artifacts"]) == 1
    artifact = artifacts["artifacts"][0]
    assert artifact["id"] == 15581923762 and artifact["workflow_run"]["head_sha"] == OBSERVER
    assert artifact["workflow_run"]["id"] == run["id"]
    path = data / "darwin-shadow60-15581923762.zip"
    archive = path.read_bytes()
    assert len(archive) == artifact["size_in_bytes"] == 9917240
    assert "sha256:" + sha(archive) == artifact["digest"] == (
        "sha256:5901e2dee56129ac203e097d31f2dbbbad9b3157f81aa98aa05edbc02cd06d66")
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
        assert len(z.namelist()) == len(set(z.namelist())) == 31 and z.testzip() is None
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
            PREFIX + "run.py", ".test_output/retirement/selected-tools/cc"}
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
        assert events == load("phase-events.json")
        observed = phases(events, result)
        assert observed["times_from_parent_start_seconds"] == load("phase-readback.json")[
            "times_from_parent_start_seconds"]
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
                    archive_sha256=sha(archive), outer_members=31, product_revision=PRODUCT,
                    observer_revision=OBSERVER, guard_records=len(before), git_inputs=len(entries),
                    image_inputs=len(images), tool_hash_declarations_without_retained_bytes=len(tools),
                    generated_observer_bound=True, selected_tests=1139, aggregate_success=True,
                    present_hosts=hosts, **observed, original_release_gate_passed=False,
                    qualification=False, limits="I measure this exact seed with fresh host/support/cache/SDK. "
                    "I infer no historical-cache reproduction, paired speedup or original10 acceptance. "
                    "Tool hashes are unchanged declarations without copied tool bytes. Present host copies "
                    "are verified; I claim no complete SDK or every actually loaded library path.")


if __name__ == "__main__":
    print(json.dumps(read(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()), indent=2))
