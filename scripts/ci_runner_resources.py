#!/usr/bin/env python3
"""I sample the Linux runner's cgroup and retain its cumulative counters."""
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


def sample(group):
    return {
        "unix_time": time.time(),
        "monotonic_time": time.monotonic(),
        "memory_current_bytes": int((group / "memory.current").read_text()),
        "memory_peak_bytes": int((group / "memory.peak").read_text()),
        "memory_limit_bytes": (group / "memory.max").read_text().strip(),
        "memory_events": counters(group / "memory.events"),
        "cpu": counters(group / "cpu.stat"),
        "cpu_quota": (group / "cpu.max").read_text().strip(),
        "cpu_pressure": (group / "cpu.pressure").read_text().splitlines(),
        "memory_pressure": (group / "memory.pressure").read_text().splitlines(),
        "logical_cpus": len(os.sched_getaffinity(0)),
    }


def main(parent, destination):
    stopped = False

    def stop(_signal, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    group = Path("/sys/fs/cgroup")
    try:
        # A private cgroup namespace can expose the caller's group at mount root.
        relative = next(line.removeprefix("0::").lstrip("/") for line in
                        Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
        if (group / relative / "cpu.stat").is_file():
            group = group / relative
        with destination.open("w", buffering=1) as out:
            while True:
                json.dump(sample(group), out)
                out.write("\n")
                if stopped or os.getppid() != parent:
                    return
                # Stop promptly at a step boundary and then capture final counters.
                for _ in range(50):
                    if stopped or os.getppid() != parent:
                        break
                    time.sleep(0.1)
    except (OSError, StopIteration, ValueError) as error:
        destination.write_text(json.dumps({"error": str(error)}) + "\n")
        print(f"I could not sample Linux runner resources: {error}", file=sys.stderr)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
