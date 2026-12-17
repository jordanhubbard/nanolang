#!/usr/bin/env python3
"""External /proc observer for #1229: run the unchanged C seed on the original
source with the original 600 s outer limit and default 10 s shadow deadline,
and sample every child of the compiler (state, RSS) until it is reaped."""
import json, os, subprocess, sys, time

root, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
mono = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC)
env = dict(os.environ, NANO_SHADOW_PHASE_TRACE="1")
env.pop("NANO_SHADOW_TIMEOUT_SECONDS", None)
cmd = ["bin/nanoc_c", "src_nano/nanoc_v06.nano", "-o", os.path.join(out_dir, "nanoc_seed")]
so = open(os.path.join(out_dir, "stdout"), "wb"); se = open(os.path.join(out_dir, "stderr"), "wb")
t0 = mono()
p = subprocess.Popen(cmd, cwd=root, env=env, stdout=so, stderr=se)
events = [{"event": "parent-spawned", "pid": p.pid, "mono_ns": t0, "cmd": cmd}]
last = {}  # pid -> (state, last_rss_sample_ns)

def read_status(pid):
    try:
        with open(f"/proc/{pid}/stat") as f: st = f.read()
        state = st[st.rindex(")") + 2]
        fields = st[st.rindex(")") + 2:].split()
        ppid = int(fields[1])
        rss = None
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    rss = (rss or "") + line.split(":")[0] + "=" + line.split()[1] + "kB "
        return state, ppid, rss
    except (FileNotFoundError, ProcessLookupError, ValueError):
        return None

def children(pid):
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            return [int(x) for x in f.read().split()]
    except FileNotFoundError:
        return []

deadline = t0 + 600 * 10**9
timed_out = False
while True:
    now = mono()
    rc = p.poll()
    if rc is not None: break
    if now >= deadline:
        p.kill(); p.wait(); timed_out = True; rc = p.returncode; break
    seen = set(children(p.pid)) | {k for k in last if last[k][0] is not None}
    pst = read_status(p.pid)
    if pst and last.get(p.pid, (None,))[0] != pst[0]:
        events.append({"event": "parent-state", "pid": p.pid, "state": pst[0], "mono_ns": now})
        last[p.pid] = (pst[0], now)
    for c in seen:
        if c == p.pid: continue
        s = read_status(c)
        prev = last.get(c)
        if s is None:
            if prev and prev[0] is not None:
                events.append({"event": "child-gone", "pid": c, "mono_ns": now})
                last[c] = (None, now)
            continue
        if prev is None:
            events.append({"event": "child-seen", "pid": c, "ppid": s[1], "state": s[0], "rss": s[2], "mono_ns": now})
            last[c] = (s[0], now)
        elif s[0] != prev[0] or now - prev[1] > 250_000_000:
            events.append({"event": "child-state" if s[0] != prev[0] else "child-sample",
                           "pid": c, "state": s[0], "rss": s[2], "mono_ns": now})
            last[c] = (s[0], now)
    time.sleep(0.0005)
t1 = mono()
events.append({"event": "parent-exit", "pid": p.pid, "returncode": rc, "outer_timeout": timed_out,
               "mono_ns": t1, "elapsed_s": (t1 - t0) / 1e9})
with open(os.path.join(out_dir, "observer.jsonl"), "w") as f:
    for e in events: f.write(json.dumps(e, sort_keys=True) + "\n")
print(json.dumps(events[-1]))
