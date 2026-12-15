"""Failure-path and environment controls for my debugger observer (#1293)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import debugger_observer as obs  # noqa: E402

SCRIPT = ROOT / "scripts" / "debugger_observer.py"

# A launcher that starts a separately grouped child, records it, then leaves a
# partial JSON line in the log before blocking.
GROUPED_LAUNCHER = textwrap.dedent("""
    import json, subprocess, sys, time
    child = subprocess.Popen(["sleep", "120"], start_new_session=True,
                             stdin=subprocess.DEVNULL)
    sys.stdout.write(json.dumps({"phase": "child", "pid": child.pid}) + "\\n")
    sys.stdout.write('{"phase": "parent", "pid":')
    sys.stdout.flush()
    time.sleep(120)
""")

# A launcher that leaves an unrecorded same-group orphan and exits at once.
ORPHAN_LAUNCHER = textwrap.dedent("""
    import subprocess, sys
    child = subprocess.Popen(["sleep", "120"], stdin=subprocess.DEVNULL)
    open(sys.argv[1], "w").write(str(child.pid))
""")


def clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in obs.REFUSED_NAMES and not k.startswith(obs.REFUSED_PREFIXES)}
    return env


def wait_for(predicate, seconds: float = 10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("condition not reached")


class ParseRecordsTest(unittest.TestCase):
    def test_partial_and_malformed_lines_are_counted_not_raised(self):
        data = b'{"pid": 41}\n[gdb] noise\n{"phase": [1, 2]}\n{]\n{"phase":'
        records, rejected = obs.parse_records(data)
        self.assertEqual(records, [{"pid": 41}, {"phase": [1, 2]}])
        self.assertEqual(rejected, 2)
        self.assertEqual(obs.record_pids(records), {41})

    def test_invalid_utf8_does_not_raise(self):
        records, rejected = obs.parse_records(b'{"pid": 7}\n{"x": \xff}\n')
        self.assertEqual(records, [{"pid": 7}])
        self.assertEqual(rejected, 1)


class CleanupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="nl-observer-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_timeout_with_partial_log_stops_separately_grouped_child(self):
        log = self.tmp / "observer.log"
        result = obs.supervise([sys.executable, "-c", GROUPED_LAUNCHER],
                               env=clean_env(), log_path=log, timeout=1.0)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["rejected_log_lines"], 1)
        child = result["records"][0]["pid"]
        known = {pid for pid, _ in result["cleanup"]["known_identities"]}
        self.assertIn(child, known)
        self.assertEqual(result["cleanup"]["live_after_cleanup"], [])
        ident = obs.identity(child)
        self.assertTrue(ident is None or obs.is_terminal(ident))

    def test_group_is_swept_after_launcher_already_exited(self):
        log = self.tmp / "observer.log"
        side = self.tmp / "orphan.pid"
        result = obs.supervise([sys.executable, "-c", ORPHAN_LAUNCHER, str(side)],
                               env=clean_env(), log_path=log, timeout=10.0)
        self.assertEqual(result["status"], "exited")
        self.assertEqual(result["returncode"], 0)
        orphan = int(side.read_text())
        ident = obs.identity(orphan)
        self.assertTrue(ident is None or obs.is_terminal(ident),
                        f"orphan {orphan} survived its launcher")

    def test_known_live_identity_fails_cleanup(self):
        # A known identity that survives every kill must fail verification
        # rather than be reported terminal.
        outsider = subprocess.Popen(["sleep", "120"], stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        self.addCleanup(outsider.wait)
        self.addCleanup(outsider.kill)
        original = obs._kill_identity
        obs._kill_identity = lambda ident: (None if ident[0] == outsider.pid
                                            else original(ident))
        self.addCleanup(setattr, obs, "_kill_identity", original)
        sup = obs.Supervisor([sys.executable, "-c", "pass"], env=clean_env(),
                             log_path=self.tmp / "observer.log", timeout=5.0,
                             cleanup_deadline=0.3)
        with self.assertRaises(obs.CleanupIncomplete):
            with sup:
                sup.wait()
                sup.known[outsider.pid] = obs.identity(outsider.pid)
        self.assertIsNone(outsider.poll())

    def test_my_own_process_tree_is_never_a_target(self):
        protected = obs.protected_pids()
        self.assertIn(os.getpid(), protected)
        self.assertIn(os.getppid(), protected)
        self.assertIn(1, protected)


class InterruptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="nl-observer-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _interrupt(self, signum: int) -> None:
        log = self.tmp / "observer.log"
        result_path = self.tmp / "result.json"
        cli = subprocess.Popen(
            [sys.executable, str(SCRIPT), "run", "--log", str(log),
             "--result", str(result_path), "--timeout", "60", "--",
             sys.executable, "-c", GROUPED_LAUNCHER],
            env=clean_env(), stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            def child_pid():
                records, rejected = obs.parse_records(
                    log.read_bytes() if log.exists() else b"")
                return records[0]["pid"] if records and rejected else None
            child = wait_for(child_pid)
            child_ident = obs.identity(child)
            self.assertIsNotNone(child_ident)
            time.sleep(0.2)  # let the supervisor record the identity
            cli.send_signal(signum)
            self.assertEqual(cli.wait(timeout=30), 128 + signum)
        finally:
            if cli.poll() is None:
                os.killpg(cli.pid, signal.SIGKILL)
                cli.wait()
        result = json.loads(result_path.read_text())
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["signal"], signum)
        self.assertEqual(result["rejected_log_lines"], 1)
        self.assertEqual(result["cleanup"]["live_after_cleanup"], [])
        self.assertIn(list(child_ident), result["cleanup"]["known_identities"])
        self.assertTrue(obs.is_terminal(child_ident))
        self.assertFalse(result["binding"]["claims"]["hermetic_host"])

    def test_sigterm(self):
        self._interrupt(signal.SIGTERM)

    def test_sighup(self):
        self._interrupt(signal.SIGHUP)


class EnvironmentTest(unittest.TestCase):
    def test_refuses_compiler_loader_make_inputs(self):
        for name in ("NANO_ROOT", "NANOLANG_ROOT", "NANO_BUILD_CACHE",
                     "NANO_MODULE_PATH", "NANO_AS_CAPTURE_HELPER", "NL_SH_TRACE",
                     "LD_AUDIT", "LD_PRELOAD", "MAKEFLAGS", "MAKEFILES",
                     "CC", "GCC_EXEC_PREFIX"):
            with self.subTest(name=name):
                with self.assertRaises(obs.EnvironmentRefused):
                    obs.admit_environment({"PATH": "/usr/bin", name: "x"})

    def test_explicit_allow_is_recorded(self):
        binding = obs.admit_environment({"PATH": "/usr/bin", "NANO_ROOT": "/r"},
                                        allow=("NANO_ROOT",))
        self.assertEqual(binding["recorded"]["NANO_ROOT"], {"value": "/r"})
        self.assertEqual(binding["allowed"], ["NANO_ROOT"])

    def test_records_tmpdir_and_operator_library_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PATH": "/usr/bin", "TMPDIR": tmp, "LD_LIBRARY_PATH": "/opt/lib"}
            binding = obs.admit_environment(env)
        self.assertEqual(binding["recorded"]["TMPDIR"]["realpath"],
                         os.path.realpath(tmp))
        self.assertEqual(binding["recorded"]["LD_LIBRARY_PATH"]["value"], "/opt/lib")
        other = obs.admit_environment(dict(env, TMPDIR="/elsewhere"))
        self.assertNotEqual(binding["sha256"], other["sha256"])

    def test_cli_refuses_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "ran"
            done = subprocess.run(
                [sys.executable, str(SCRIPT), "run", "--log", f"{tmp}/log",
                 "--result", f"{tmp}/r.json", "--", "touch", str(marker)],
                env=dict(clean_env(), NANO_BUILD_CACHE="/c"),
                stdin=subprocess.DEVNULL, capture_output=True, text=True)
            self.assertEqual(done.returncode, 2)
            self.assertIn("NANO_BUILD_CACHE", done.stderr)
            self.assertFalse(marker.exists())


@unittest.skipUnless(shutil.which("cc"), "needs a C driver")
class BindingTest(unittest.TestCase):
    def test_calibration_binding_includes_toolchain_providers(self):
        env = clean_env()
        binding = obs.bind_launch(env, ("cc",))
        names = {p["name"]: p for p in binding["providers"]}
        for name in ("cc", "cc:cc1", "cc:as", "cc:ld", "cc:libc"):
            self.assertIn(name, names)
        self.assertIsNotNone(names["cc"]["sha256"])
        self.assertIsNotNone(names["cc:cc1"]["sha256"])
        obs.require_same_binding(binding, obs.bind_launch(env, ("cc",)))

    def test_changed_environment_or_provider_is_refused(self):
        env = clean_env()
        calibration = obs.bind_launch(env, ("cc",))
        with self.assertRaises(obs.BindingMismatch):
            obs.require_same_binding(
                calibration, obs.bind_launch(dict(env, TMPDIR="/x"), ("cc",)))
        changed = json.loads(json.dumps(calibration))
        changed["providers"][0]["sha256"] = "0" * 64
        with self.assertRaises(obs.BindingMismatch):
            obs.require_same_binding(calibration, changed)
        missing = json.loads(json.dumps(calibration))
        missing["providers"].append({"name": "gdb", "path": None, "sha256": None})
        with self.assertRaises(obs.BindingMismatch):
            obs.require_same_binding(missing, missing)

    def test_cli_bind_to_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = Path(tmp) / "cal.json"
            env = clean_env()
            subprocess.run([sys.executable, str(SCRIPT), "bind", "--tool", "cc",
                            "--output", str(cal)], env=env, check=True,
                           stdin=subprocess.DEVNULL)
            ok = subprocess.run(
                [sys.executable, str(SCRIPT), "run", "--tool", "cc", "--bind-to",
                 str(cal), "--log", f"{tmp}/log", "--result", f"{tmp}/r.json",
                 "--", "true"], env=env, stdin=subprocess.DEVNULL)
            self.assertEqual(ok.returncode, 0)
            bad = subprocess.run(
                [sys.executable, str(SCRIPT), "run", "--tool", "cc", "--bind-to",
                 str(cal), "--log", f"{tmp}/log", "--result", f"{tmp}/r.json",
                 "--", "true"], env=dict(env, LANG="C.mismatch"),
                stdin=subprocess.DEVNULL, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("environment", bad.stderr)


@unittest.skipUnless(shutil.which("gdb") and shutil.which("sleep"), "needs gdb")
class GdbTest(unittest.TestCase):
    def test_timed_out_gdb_and_its_inferior_are_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "gdb.log"
            result = obs.supervise(
                ["gdb", "-nx", "-batch", "-ex", "run", "--args",
                 shutil.which("sleep"), "120"],
                env=clean_env(), log_path=log, timeout=3.0)
        self.assertEqual(result["status"], "timeout")
        known = result["cleanup"]["known_identities"]
        if len(known) < 2:
            self.skipTest("gdb could not start an inferior on this host")
        self.assertEqual(result["cleanup"]["live_after_cleanup"], [])
        for ident in known:
            self.assertTrue(obs.is_terminal(tuple(ident)))


if __name__ == "__main__":
    unittest.main()
