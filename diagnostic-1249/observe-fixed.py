"""I replay the archived external-only shadow against a pinned C seed."""
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import time

repo, archive, work = (Path(arg).resolve() for arg in sys.argv[1:])
work.mkdir()
shutil.copytree(archive / "foreign", work / "foreign")
fixture = (archive / "input.nano").read_text().splitlines(keepends=True)
fixture[0] = f'module "{work / "foreign/delay.nano"}" as delay\n'
source = work / "input.nano"
source.write_text("".join(fixture))
product = work / "product"
prior = b"I retain the prior product after late completion.\n"
(work / "prior-product").write_bytes(prior)
product.write_bytes(prior)

seed = repo / "bin/nanoc_c"
inputs = [source, *(p for p in (work / "foreign").iterdir()), seed,
          repo / "bin/nano_as_capture.so"]
def hashes():
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}

record = {
    "deadline_seconds": 1,
    "argv": [str(seed), str(source), "-o", str(product)],
    "before": hashes(),
}
env = dict(os.environ, NANO_SHADOW_TIMEOUT_SECONDS="1", NANO_SHADOW_TRACE="1",
           NANO_SHADOW_PHASE_TRACE="1", TMPDIR=str(work))
stderr = b""
with (work / "stdout").open("wb") as stdout:
    process = subprocess.Popen(record["argv"], cwd=repo, env=env, stdout=stdout,
                               stderr=subprocess.PIPE, start_new_session=True)
    record["parent_pid"] = process.pid
    try:
        poller = select.poll()
        poller.register(process.stderr, select.POLLIN | select.POLLHUP)
        deadline = time.monotonic() + 30
        child = None
        while child is None and time.monotonic() < deadline:
            if not poller.poll(100):
                continue
            chunk = os.read(process.stderr.fileno(), 65536)
            if not chunk:
                break
            stderr += chunk
            record["ready_observed"] = time.monotonic()
            for line in stderr.splitlines():
                if line.startswith(b"REAP_CONTROL_READY "):
                    child = int(line.split()[1])
        assert child is not None, stderr.decode(errors="replace")
        record["child_pid"] = child
        deadline = time.monotonic() + .3
        while time.monotonic() < deadline:
            wchan = Path(f"/proc/{process.pid}/wchan").read_text()
            if wchan == "hrtimer_nanosleep":
                break
            os.sched_yield()
        assert wchan == "hrtimer_nanosleep", wchan
        record["parent_wchan_before_stop"] = wchan
        os.kill(process.pid, signal.SIGSTOP)
        record["stop_sent"] = time.monotonic()
        with_pidfd = os.pidfd_open(child)
        try:
            exited = select.poll()
            exited.register(with_pidfd, select.POLLIN)
            assert exited.poll(3000), "I did not observe the shadow child exit."
            record["child_exit_observed"] = time.monotonic()
        finally:
            os.close(with_pidfd)
        status = Path(f"/proc/{process.pid}/status").read_text()
        assert "\nState:\tT (stopped)\n" in status
        record["parent_status_before_resume"] = status
        child_stat = Path(f"/proc/{child}/stat").read_text()
        record["child_stat_before_resume"] = child_stat
        fields = child_stat.rsplit(")", 1)[1].split()
        assert fields[0] == "Z" and int(fields[1]) == process.pid
        assert len(fields) >= 50 and int(fields[49]) == 0, child_stat
        assert record["child_exit_observed"] - record["stop_sent"] > 1
        record["resume_sent"] = time.monotonic()
        os.kill(process.pid, signal.SIGCONT)
        stderr += process.communicate(timeout=20)[1]
        assert process.returncode == 1, stderr.decode(errors="replace")
        assert b"I stopped shadow execution after 1 seconds." in stderr
        assert b"AddressSanitizer" not in stderr and b"runtime error:" not in stderr
        assert product.read_bytes() == prior
        record["prior_product_preserved"] = True
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            stderr += process.communicate(timeout=5)[1]
        record["exit"] = process.returncode
        record["after"] = hashes()
        (work / "stderr").write_bytes(stderr)
        (work / "process.json").write_text(json.dumps(record, indent=2) + "\n")
assert record["before"] == record["after"]
print(f"I reject the clean child reaped after the deadline. Receipt: {work / 'process.json'}")
