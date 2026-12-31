"""I compile my snapshot scanner without mistaking its literals for a PCH."""
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "obj/test_module_generation_probe"


class ModuleBuilderSelfCapture(unittest.TestCase):
    def build(self, module):
        env = os.environ.copy()
        env.pop("NANO_BUILD_CACHE", None)
        if sys.platform == "linux":
            env["NANO_AS_CAPTURE_HELPER"] = str(ROOT / "bin/nano_as_capture.so")
        return subprocess.run([PROBE, "build", module], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=120)

    def test_large_quoted_object_closure(self):
        import ctypes
        with tempfile.TemporaryDirectory(prefix="nano-large-closure-") as tmp:
            module=Path(tmp)/("quoted ' dollar$ path "+"x"*180);module.mkdir()
            count=36;names=[]
            for i in range(count):
                name=f"part{i}.c";names.append(name)
                (module/name).write_text(f"long long part{i}(void) {{ return {i}; }}\n")
            names.append("sum.c")
            (module/"sum.c").write_text("".join(f"extern long long part{i}(void);\n" for i in range(count))+
                "long long total(void) { return "+"+".join(f"part{i}()" for i in range(count))+"; }\n")
            (module/"module.json").write_text(json.dumps({"name":"many","c_sources":names}))
            result=self.build(module)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            artifact=Path(result.stdout.strip())
            self.assertGreater(sum(len(str(artifact.parent/f"many_{i}.o"))+3 for i in range(len(names))),8192)
            library=artifact.parent/("libmany.dylib" if sys.platform=="darwin" else "libmany.so")
            native=ctypes.CDLL(str(library));native.total.restype=ctypes.c_longlong
            self.assertEqual(native.total(),sum(range(count)))

    def test_large_shared_closure_records_dependencies_and_reuses_generation(self):
        import ctypes
        with tempfile.TemporaryDirectory(prefix="nano-large-shared-") as tmp:
            module = Path(tmp)/("quoted ' dollar$ path " + "x"*180)
            module.mkdir()
            count = 40
            names = [f"part{i}.c" for i in range(count)]
            for i, name in enumerate(names):
                (module/name).write_text(f"long long part{i}(void) {{ return {i}; }}\n")
            (module/"sum.c").write_text("".join(f"extern long long part{i}(void);\n" for i in range(count)) +
                "long long total(void) { return " + "+".join(f"part{i}()" for i in range(count)) + "; }\n")
            (module/"module.json").write_text(json.dumps({"name": "many_shared", "c_sources": ["sum.c"],
                                                         "shared_c_sources": names}))
            cold = self.build(module)
            self.assertEqual(cold.returncode, 0, cold.stdout + cold.stderr)
            first = Path(cold.stdout.strip()).parent
            self.assertGreater(sum(len(str(first/f"__shared_{i}.o"))+3 for i in range(count)), 8192)
            self.assertTrue((first/"source_hashes.json").is_file(), cold.stdout + cold.stderr)
            suffix = ".dylib" if sys.platform == "darwin" else ".so"
            library = first/("libmany_shared" + suffix)
            original_bytes = library.read_bytes()
            native = ctypes.CDLL(str(library))
            native.total.restype = ctypes.c_longlong
            self.assertEqual(native.total(), sum(range(count)))
            warm = self.build(module)
            self.assertEqual(warm.returncode, 0, warm.stdout + warm.stderr)
            self.assertEqual(Path(warm.stdout.strip()).parent, first)
            self.assertEqual(library.read_bytes(), original_bytes)
            (module/names[0]).write_text("long long part0(void) { return 99; }\n")
            changed = self.build(module)
            self.assertEqual(changed.returncode, 0, changed.stdout + changed.stderr)
            replacement = Path(changed.stdout.strip()).parent
            self.assertNotEqual(replacement, first)
            self.assertTrue((replacement/"source_hashes.json").is_file())
            updated = ctypes.CDLL(str(replacement/("libmany_shared" + suffix)))
            updated.total.restype = ctypes.c_longlong
            self.assertEqual(updated.total(), sum(range(count)) + 99)
            self.assertEqual(native.total(), sum(range(count)))
            self.assertEqual(library.read_bytes(), original_bytes)

    def test_builder_source_retains_and_builds_its_own_marker(self):
        with tempfile.TemporaryDirectory(prefix="nano-self-capture-") as tmp:
            module = Path(tmp)
            (module / "module.json").write_text(json.dumps({
                "name": "self_capture",
                "c_sources": [str(ROOT / "src" / name) for name in
                              ("module_builder.c", "cJSON.c", "utf8.c", "runtime/module_build_dir.c")],
                "include_dirs": [str(ROOT / "src")],
                "cflags": ["-D_GNU_SOURCE"], "pkg_config": ["openssl"],
            }))
            result = self.build(module)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            artifact = Path(result.stdout.strip())
            self.assertTrue(artifact.is_file())
            # Adjacent C literals retain exactly the scanner's original runtime bytes.
            self.assertIn(b"#pragma GCC pch_preprocess", artifact.read_bytes())
            self.assertTrue(list(artifact.parent.glob("__snapshot_*.i")) or
                            list(artifact.parent.glob("__snapshot_*.s")))

    def test_gcc_still_refuses_a_literal_pch_marker(self):
        version = subprocess.run([shutil.which("cc"), "--version"], capture_output=True, check=True)
        if b"clang" in version.stdout.lower():
            self.skipTest("I exercise the GCC retained-preprocessor scanner")
        with tempfile.TemporaryDirectory(prefix="nano-literal-pch-") as tmp:
            module = Path(tmp)
            (module / "input.c").write_text('const char *marker = "#pragma GCC pch_preprocess";\n')
            (module / "module.json").write_text(json.dumps({"name": "literal", "c_sources": ["input.c"]}))
            result = self.build(module)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("I could not retain compiler and assembler inputs", result.stderr)
            self.assertFalse((module / ".build/current").exists())

    def test_gcc_short_escape_falls_back_and_names_refused_assembler(self):
        # #1171: GCC emits `.string "...\n"`, which the literal copier declines,
        # so capture falls back to retained-read replay and its assembler gate.
        compiler = shutil.which("cc")
        version = subprocess.run([compiler, "--version"], capture_output=True, check=True)
        if b"clang" in version.stdout.lower() or sys.platform != "linux":
            self.skipTest("I exercise GCC retained-read fallback on Linux")
        tool = subprocess.run([compiler, "-print-prog-name=as"], capture_output=True,
                              text=True, check=True).stdout.strip()
        assembler = shutil.which(tool) or tool
        banner = subprocess.run([assembler, "--version"], capture_output=True,
                                text=True, check=True).stdout.splitlines()[0]
        fixed = "GNU assembler (GNU Binutils for NanoLang retained capture r1) 2.46.0.20260210"
        supported = banner == fixed or (banner.startswith("GNU assembler (") and
                                        banner.endswith((") 2.40", ") 2.42")))
        with tempfile.TemporaryDirectory(prefix="nano-short-escape-") as tmp:
            module = Path(tmp)
            (module / "input.c").write_text(
                'const char *greeting(void) { return "line\\n"; }\n')
            (module / "module.json").write_text(json.dumps({"name": "escape", "c_sources": ["input.c"]}))
            result = self.build(module)
            if supported:
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("unqualified assembler", result.stderr)
                return
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("I refuse retained-read capture with unqualified assembler", result.stderr)
            self.assertIn(banner, result.stderr)
            self.assertIn("I accept GNU assembler 2.40, 2.42, or my exact 2.46-r1 build here", result.stderr)
            self.assertIn("I could not retain compiler and assembler inputs for escape", result.stderr)
            self.assertFalse((module / ".build/current").exists())

    def test_gcc_still_captures_a_canonical_external_pch(self):
        compiler = shutil.which("cc")
        version = subprocess.run([compiler, "--version"], capture_output=True, check=True)
        if b"clang" in version.stdout.lower():
            self.skipTest("I exercise GCC's external PCH directive")
        with tempfile.TemporaryDirectory(prefix="nano-canonical-pch-") as tmp:
            module = Path(tmp)
            header, source = module / "external.h", module / "input.c"
            header.write_text("typedef char measured_type[42];\n")
            pch = Path(str(header) + ".gch")
            flags = ["-fPIC", "-D_POSIX_C_SOURCE=200809L"]
            built = subprocess.run([compiler, *flags, "-x", "c-header", header, "-o", pch],
                                   capture_output=True, text=True, timeout=30)
            self.assertEqual(built.returncode, 0, built.stderr)
            source.write_text("long long answer(void) { return sizeof(measured_type); }\n")
            captured = subprocess.run([compiler, *flags, "-E", "-fpch-preprocess", "-include", header, source],
                                      capture_output=True, text=True, timeout=30)
            self.assertEqual(captured.returncode, 0, captured.stderr)
            self.assertIn("#pragma GCC pch_preprocess", captured.stdout)
            snapshot = module / "captured.i"
            snapshot.write_text(captured.stdout)
            result = subprocess.run([PROBE, "capture-pch", snapshot, module], cwd=ROOT,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("__pch_0_0_0.gch", snapshot.read_text())
            self.assertEqual((module / "__pch_0_0_0.gch").read_bytes(), pch.read_bytes())

    def test_gcc_still_refuses_an_unrepresentable_external_pch_path(self):
        compiler = shutil.which("cc")
        version = subprocess.run([compiler, "--version"], capture_output=True, check=True)
        if b"clang" in version.stdout.lower():
            self.skipTest("I exercise GCC's external PCH directive")
        with tempfile.TemporaryDirectory(prefix="nano-external-pch-") as tmp:
            module = Path(tmp)
            header = module / 'external"header.h'
            header.write_text("typedef char measured_type[42];\n")
            pch = Path(str(header) + ".gch")
            flags = ["-fPIC", "-D_POSIX_C_SOURCE=200809L"]
            built = subprocess.run([compiler, *flags, "-x", "c-header", header, "-o", pch],
                                   capture_output=True, text=True, timeout=30)
            self.assertEqual(built.returncode, 0, built.stderr)
            source = module / "input.c"
            source.write_text("long long answer(void) { return sizeof(measured_type); }\n")
            captured = subprocess.run([compiler, *flags, "-E", "-fpch-preprocess", "-include", header, source],
                                      capture_output=True, text=True, timeout=30)
            self.assertEqual(captured.returncode, 0, captured.stderr)
            self.assertIn("#pragma GCC pch_preprocess", captured.stdout)
            snapshot = module / "captured.i"
            snapshot.write_text(captured.stdout)
            result = subprocess.run([PROBE, "capture-pch", snapshot, module], cwd=ROOT,
                                    capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(snapshot.read_text(), captured.stdout)
            self.assertFalse(Path(str(snapshot) + ".pch").exists())


if __name__ == "__main__":
    unittest.main()
