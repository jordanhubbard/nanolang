#!/usr/bin/env python3
"""Independent reader for my #1229 terminal-phase receipt. I re-check every
archived byte against SHA256SUMS and recompute the terminal timings from the
raw C-seed phase trace and the external /proc observer."""
import gzip, hashlib, json, pathlib, sys

here = pathlib.Path(__file__).resolve().parent
bad = 0
for line in (here / "SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    if hashlib.sha256((here / name).read_bytes()).hexdigest() != digest:
        print("MISMATCH", name); bad += 1

def phases(path):
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith('{"event":"cseed-shadow-phase"'):
            e = json.loads(line)
            out[e["phase"]] = e
    return out

def ns(e, s="monotonic_seconds", n="monotonic_nanoseconds"):
    return e[s] * 10**9 + e[n]

p1 = phases(here / "run1-missing-providers/stderr")
s1 = p1["supervisor-status"]
assert s1["exit_code"] == 1 and not s1["completed"] and not s1["parent_timeout"], s1
assert "Shadow test 'compiler_tool_root' FAILED" in (here / "run1-missing-providers/stderr").read_text()

p2 = phases(here / "run2-qualified/stderr")
s2 = p2["supervisor-status"]
assert s2["deadline_seconds"] == 10 and s2["reaped"] and s2["completed"], s2
assert s2["exit_code"] == 0 and s2["signal"] == 0 and not s2["parent_timeout"] and not s2["clock_failure"], s2
assert p2["report-start"]["value"] == 1348 and p2["dispatch-returned"]["value"] == 1
start = ns(s2, "parent_start_seconds", "parent_start_nanoseconds")
flush = ns(p2["flush-end"]); reap = ns(s2); child = s2["child_pid"]
ev = [json.loads(l) for l in gzip.open(here / "run2-qualified/observer.jsonl.gz", "rt")]
exit_ev = [e for e in ev if e["event"] == "parent-exit"][0]
assert exit_ev["returncode"] == 0 and not exit_ev["outer_timeout"] and exit_ev["elapsed_s"] < 600
mine = [e for e in ev if e.get("pid") == child]
zombie = [e for e in mine if e.get("state") == "Z"][0]["mono_ns"]
gone = [e for e in mine if e["event"] == "child-gone"][0]["mono_ns"]
before = [e for e in mine if e["mono_ns"] <= flush and e.get("rss")][-1]
peak = max(int(e["rss"].split("VmHWM=")[1].split("kB")[0]) for e in mine if e.get("rss"))
print(f"command exit 0 in {exit_ev['elapsed_s']:.3f}s (outer 600); 1348 shadows, deadline 10")
print(f"child {child}: dispatch->flush-end {(flush - ns(p2['dispatch-start']))/1e9:.4f}s; "
      f"parent start->reap observed {(reap - start)/1e9:.4f}s")
print(f"flush-end -> first observed Z {(zombie - flush)/1e6:.1f}ms (last pre-flush state {before['state']}); "
      f"Z -> parent reap observed {(reap - zombie)/1e6:.1f}ms; Z -> gone {(gone - zombie)/1e6:.1f}ms")
print(f"child peak VmHWM {peak} kB")
print("FAIL" if bad else "OK: all archived bytes match")
sys.exit(1 if bad else 0)
