#!/usr/bin/env python3
"""I sample Linux memory, CPU, pressure, and OOM counters."""
import json
import os
from pathlib import Path
import signal
import sys
import time


def counters(path):
    return {key: int(value) for key, value in (
        line.split() for line in path.read_text().splitlines()
    )}


def cgroup_sample(group):
    return {
        "scope": "runner-cgroup",
        "memory_current_bytes": int((group / "memory.current").read_text()),
        "memory_peak_bytes": int((group / "memory.peak").read_text()),
        "memory_limit_bytes": (group / "memory.max").read_text().strip(),
        "memory_events": counters(group / "memory.events"),
        "cpu": counters(group / "cpu.stat"),
        "cpu_quota": (group / "cpu.max").read_text().strip(),
        "cpu_pressure": (group / "cpu.pressure").read_text().splitlines(),
        "memory_pressure": (group / "memory.pressure").read_text().splitlines(),
    }


def host_sample():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        if name in ("MemTotal", "MemAvailable"):
            memory[name] = int(value.split()[0]) * 1024
    cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:]))
    busy_ticks = sum(cpu[:3]) + sum(cpu[5:7])
    return {
        "scope": "runner-host",
        "memory_current_bytes": memory["MemTotal"] - memory["MemAvailable"],
        "memory_limit_bytes": memory["MemTotal"],
        "memory_events": {"oom_kill": counters(Path("/proc/vmstat"))["oom_kill"]},
        "cpu": {"usage_usec": busy_ticks * 1_000_000 // os.sysconf("SC_CLK_TCK")},
        "cpu_pressure": Path("/proc/pressure/cpu").read_text().splitlines(),
        "memory_pressure": Path("/proc/pressure/memory").read_text().splitlines(),
    }


def runner_group():
    mount = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            candidate = mount / line.removeprefix("0::").lstrip("/")
            # The mount root can be a private cgroup namespace, as in containers.
            for group in (candidate, mount):
                if all((group / name).is_file() for name in ("memory.peak", "memory.max", "cpu.max")):
                    return group
    return None


def main(parent, destination):
    stopped = False

    def stop(_signal, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    with destination.open("w", buffering=1) as out:
        try:
            group = runner_group()
            while True:
                record = cgroup_sample(group) if group else host_sample()
                record.update(unix_time=time.time(), monotonic_time=time.monotonic(),
                              logical_cpus=len(os.sched_getaffinity(0)))
                out.write(json.dumps(record) + "\n")
                if stopped or os.getppid() != parent:
                    return
                # Stop promptly at a step boundary and then capture final counters.
                for _ in range(50):
                    if stopped or os.getppid() != parent:
                        break
                    time.sleep(0.1)
        except (OSError, KeyError, ValueError) as error:
            out.write(json.dumps({"error": str(error)}) + "\n")
            print(f"I could not sample Linux runner resources: {error}", file=sys.stderr)


def summarize(directory):
    measurements = []
    intervals = []
    errors = []
    for log in sorted(directory.rglob("*.resources.jsonl")):
        samples = []
        for line in log.read_text().splitlines():
            row = json.loads(line)
            if "error" in row:
                errors.append({"file": log.name, "error": row["error"]})
            else:
                samples.append(row)
        measurements.extend(samples)
        for before, after in zip(samples, samples[1:]):
            elapsed_usec = (after["monotonic_time"] - before["monotonic_time"]) * 1_000_000
            cpu_usec = after["cpu"]["usage_usec"] - before["cpu"]["usage_usec"]
            if elapsed_usec > 0 and cpu_usec >= 0:
                intervals.append(cpu_usec / elapsed_usec)

    scopes = {row["scope"] for row in measurements}
    if len(scopes) != 1 or not intervals:
        raise ValueError("I require comparable resource samples from one runner job.")
    first, last = min(measurements, key=lambda row: row["monotonic_time"]), max(
        measurements, key=lambda row: row["monotonic_time"]
    )
    return {
        "scope": first["scope"],
        "samples": len(measurements),
        "peak_memory_bytes": max(row.get("memory_peak_bytes", row["memory_current_bytes"])
                                 for row in measurements),
        "memory_limit_bytes": last["memory_limit_bytes"],
        "peak_interval_cpu_cores": round(max(intervals), 3),
        "job_window_cpu_seconds": round((last["cpu"]["usage_usec"] - first["cpu"]["usage_usec"])
                                        / 1_000_000, 3),
        "cpu_quota": last.get("cpu_quota"),
        "oom_kills": last["memory_events"]["oom_kill"] - first["memory_events"]["oom_kill"],
        "errors": errors,
    }


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        try:
            print(json.dumps(summarize(Path(sys.argv[2])), indent=2))
        except (OSError, ValueError) as error:
            sys.exit(str(error))
    else:
        main(int(sys.argv[1]), Path(sys.argv[2]))
