"""I require current Linux link results without inferring GNU input inventories."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests import test_module_cache_publication as cache_support
from tests.bootstrap_native_guard import retained_input_names
from tests.characterize_linker_inputs import measure

ROOT = cache_support.ROOT


@unittest.skipUnless(sys.platform == "linux", "I exercise the Linux warm-link path")
class LinuxLinkCache(unittest.TestCase):
    probe = ROOT / "obj/test_module_generation_probe"

    def setUp(self):
        self.cache = cache_support.ModuleCachePublication()
        self.cache.probe = self.probe
        self.cache.setUp()

    def run_command(self, argv, env=None):
        result = subprocess.run([str(value) for value in argv], cwd=ROOT, env=env,
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def answer(self, library):
        result = self.run_command([sys.executable, "-c",
            "import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); "
            "lib.nano_build_answer.restype=ctypes.c_int64; print(lib.nano_build_answer())", library])
        return int(result.stdout)

    def test_archive_and_search_results(self):
        report = measure(shutil.which("cc"), self.probe)
        self.assertTrue(report["unchanged_generation_reused"])
        self.assertTrue(report["archive_size_preserved"])
        self.assertTrue(report["archive_timestamp_preserved"])
        self.assertEqual(report["cache_answer_after_archive_edit"], 43)
        self.assertEqual(report["cache_answer_after_earlier_library"], 44)

    def test_thin_response_and_unusual_archive_inputs(self):
        for mode in ("thin", "response", "unusual"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(prefix="nano-linux-link-") as tmp:
                directory = Path(tmp)
                module, _, env = self.cache.support.foreign_build_fixture(directory)
                member, obj = directory / "member.c", directory / "member.o"
                archive = directory / ("space ' back\\slash\narchive.a" if mode == "unusual" else "selected.a")
                def compile_member(value):
                    member.write_text(f"long long selected(void) {{ return {value}; }}\n")
                    self.run_command(["cc", "-fPIC", "-c", member, "-o", obj])
                compile_member(42)
                self.run_command(["ar", "rcsT" if mode == "thin" else "rcs", archive, obj])
                original_archive = archive.read_bytes()
                if mode == "thin": self.assertTrue(original_archive.startswith(b"!<thin>\n"))
                response = directory / "input.rsp"
                response.write_text(str(archive) + "\n")
                flags = ["-Xlinker", "@" + str(response)] if mode == "response" else [str(archive)]
                (module / "answer.c").write_text("extern long long selected(void);\n"
                    "long long nano_build_answer(void) { return selected(); }\n")
                (module / "module.json").write_text(json.dumps({"name": "answer_native",
                    "c_sources": ["answer.c"], "ldflags": [shlex.quote(flag) for flag in flags]}))
                self.cache.probe_path("build", module, env)
                previous = self.cache.probe_path("directory", module, env)
                old_library = self.cache.probe_path("library", module, env)
                self.assertEqual(self.answer(old_library), 42)
                self.cache.probe_path("build", module, env)
                self.assertEqual(self.cache.probe_path("directory", module, env), previous)
                stamp = obj.stat()
                compile_member(43)
                os.utime(obj, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                if mode == "thin":
                    self.assertEqual(archive.read_bytes(), original_archive)
                elif mode == "response":
                    replacement = directory / "replacement.a"
                    self.run_command(["ar", "rcs", replacement, obj])
                    response.write_text(str(replacement) + "\n")
                else:
                    self.run_command(["ar", "rcs", archive, obj])
                self.cache.probe_path("build", module, env)
                current = self.cache.probe_path("directory", module, env)
                self.assertNotEqual(current, previous)
                self.assertEqual(self.answer(self.cache.probe_path("library", module, env)), 43)
                self.assertEqual(self.answer(old_library), 42)
                self.cache.probe_path("build", module, env)
                self.assertEqual(self.cache.probe_path("directory", module, env), current)

    def test_shared_objects_reuse_and_failed_link_recovery(self):
        version = subprocess.run([shutil.which("cc"), "--version"], capture_output=True, check=True, timeout=10)
        gcc_validation = b"Free Software Foundation" in version.stdout and b"clang version" not in version.stdout
        with tempfile.TemporaryDirectory(prefix="nano-linux-warm-") as tmp:
            directory = Path(tmp)
            module, _, env = self.cache.support.foreign_build_fixture(directory)
            (module / "answer.c").write_text("extern long long private_answer(void), extra(void);\n"
                "long long nano_build_answer(void) { return private_answer() + extra(); }\n")
            (module / "extra.c").write_text("long long extra(void) { return 2; }\n")
            (module / "private.c").write_text("long long private_answer(void) { return 40; }\n")
            (module / "module.json").write_text(json.dumps({"name": "answer_native",
                "c_sources": ["answer.c", "extra.c"], "shared_c_sources": ["private.c"]}))
            calls, fail = directory / "calls", directory / "fail"
            compiler = directory / "cc-controlled"
            compiler.write_text(f'''#!{sys.executable}
import os, pathlib, sys
if "-c" in sys.argv or "-shared" in sys.argv:
    with open({str(calls)!r}, "a") as log: log.write("C\\n" if "-c" in sys.argv else "L\\n")
if "-shared" in sys.argv and pathlib.Path({str(fail)!r}).exists():
    pathlib.Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(b"partial link")
    sys.exit(23)
os.execv({shutil.which('cc')!r}, [{shutil.which('cc')!r}] + sys.argv[1:])
''')
            compiler.chmod(0o700)
            env["NANO_CC"] = str(compiler)
            self.cache.probe_path("build", module, env)
            previous = self.cache.probe_path("directory", module, env)
            retained = self.cache.snapshot(previous)
            self.cache.probe_path("build", module, env)
            self.assertEqual(self.cache.probe_path("directory", module, env), previous)
            self.assertEqual(calls.read_text().splitlines().count("C"), 9 if gcc_validation else 3)
            self.assertEqual(calls.read_text().splitlines().count("L"), 2)
            fail.touch()
            result = subprocess.run([str(self.probe), "build", str(module)], cwd=ROOT,
                                    env=env, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(b"could not validate", result.stderr)
            self.assertEqual(calls.read_text().splitlines().count("L"), 3)
            self.assertEqual(self.cache.snapshot(previous), retained)
            self.assertEqual(self.cache.probe_path("directory", module, env), previous)
            fail.unlink()
            self.cache.probe_path("build", module, env)
            self.assertEqual(self.cache.probe_path("directory", module, env), previous)
            self.assertEqual(calls.read_text().splitlines().count("C"), 15 if gcc_validation else 3)
            self.assertEqual(self.answer(self.cache.probe_path("library", module, env)), 42)

    def test_library_comparison_boundaries(self):
        for kind in ("equal", "different", "short", "empty", "missing", "symlink", "fifo"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(prefix="nano-link-compare-") as tmp:
                directory = Path(tmp)
                left, right = directory / "left", directory / "right"
                left.write_bytes(b"a" * 9000)
                if kind == "equal": right.write_bytes(left.read_bytes())
                elif kind == "different": right.write_bytes(b"a" * 8999 + b"b")
                elif kind == "short": right.write_bytes(b"a")
                elif kind == "empty": right.touch()
                elif kind == "symlink": right.symlink_to(left)
                elif kind == "fifo": os.mkfifo(right)
                result = subprocess.run([str(self.probe), "equal-libraries", str(left), str(right)],
                                        capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 0 if kind == "equal" else 1, result.stderr)

    def test_bootstrap_file_source_inputs_rejects_republished_warm_link(self):
        compiler = shutil.which("clang-18")
        if not compiler:
            self.skipTest("I reproduce the hosted Clang 18 cache path")
        assembler = self.run_command(["as", "--version"]).stdout.splitlines()[0]
        if not assembler.endswith(b" 2.42"):
            self.skipTest("I reproduce with the qualified GNU assembler 2.42")
        module = ROOT / "modules/file_source_inputs"
        metadata = json.loads((module / "module.json").read_text())
        name = metadata["name"]
        native_sources = [str((module / source).resolve())
                          for key in ("c_sources", "shared_c_sources") for source in metadata[key]]
        with tempfile.TemporaryDirectory(prefix="nano-bootstrap-warm-link-") as temporary:
            work = Path(temporary).resolve()
            marker = work / "unexpected-native-compiler"
            retained = work / "retained-host-inputs.json"
            guard = work / "guard-native-compiler"
            config = {"compiler": [compiler], "native_sources": native_sources,
                      "module_build_roots": [], "retained_host_inputs": str(retained),
                      "native_marker": str(marker), "probe_log": str(work / "calls.log")}
            guard.write_text("#!" + sys.executable + "\nconfig = " + repr(config) + "\n" +
                             (ROOT / "tests/bootstrap_native_guard.py").read_text() + "\nmain(config)\n")
            guard.chmod(0o700)
            env = {**os.environ, "NANOLANG_ROOT": str(ROOT), "NANO_BUILD_CACHE": str(work / "cache"),
                   "NANO_CC": str(guard), "NANO_VERBOSE_BUILD": "1",
                   "NANO_AS_CAPTURE_HELPER": str(ROOT / "bin/nano_as_capture.so")}
            env.pop("NANOLANG_BOOTSTRAP_NO_CC", None)
            env.pop("NANO_TOOLCHAIN_ID", None)
            self.cache.probe_path("build", module, env, timeout=90)
            pinned = self.cache.probe_path("directory", module, env)
            names = retained_input_names(name, metadata)
            retained.write_text(json.dumps({str(pinned.parent): names,
                                            str(pinned): [item for item in names if item.endswith(".o")]}))
            env["NANOLANG_BOOTSTRAP_NO_CC"] = "1"
            self.cache.probe_path("build", module, env, timeout=90)
            self.assertIn(b"I validate the cached shared link for file_source_inputs",
                          self.cache.last_build_diagnostics)
            self.assertEqual(self.cache.probe_path("directory", module, env), pinned)
            self.assertFalse(marker.exists())
            pinned_files = self.cache.snapshot(pinned)

            # I force a context miss with the same sources and compiler.
            env["NANO_TOOLCHAIN_ID"] = "issue-1749-republished-host"
            self.cache.probe_path("build", module, env, timeout=90)
            republished = self.cache.probe_path("directory", module, env)
            self.assertNotEqual(republished, pinned)
            self.assertFalse(marker.exists())
            result = subprocess.run([self.probe, "build", module], cwd=ROOT, env=env,
                                    capture_output=True, timeout=90)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(b"I could not validate the cached shared link for file_source_inputs",
                          result.stderr)
            record = json.loads(marker.read_text())
            objects = [republished / f"{name}.o"]
            objects.extend(republished / f"__shared_{index}.o"
                           for index in range(len(metadata["shared_c_sources"])))
            argv = record["argv"]
            self.assertEqual(argv[0], str(guard))
            self.assertEqual(argv[1:4], ["-shared", "-fPIC", "-Wl,--allow-shlib-undefined"])
            self.assertEqual(record["inputs"], [str(path) for path in objects])
            self.assertEqual(record["input_identities"], [
                {"argument": str(path), "resolved": str(path), "admitted": False,
                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in objects])
            self.assertEqual(self.cache.probe_path("directory", module, env), republished)
            self.assertEqual(self.cache.snapshot(pinned), pinned_files)


if __name__ == "__main__":
    unittest.main()
