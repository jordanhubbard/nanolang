"""I check generated native foreign references before execution or capture."""
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NativeArrayAbi(unittest.TestCase):
    def run_ok(self, command, env=None):
        result = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True, timeout=60)
        if result.returncode and "--keep-c" in command:
            result.stderr += result.stdout
            output = Path(command[-1]).with_suffix(".c")
            if output.exists():
                result.stderr += "\nABI declarations: " + "\n".join(
                    line for line in output.read_text().splitlines() if "nano_array_abi" in line)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return result

    def run_refused(self, command, diagnostic, output, env=None):
        result = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True, timeout=60)
        details = result.stderr + result.stdout
        self.assertNotEqual(result.returncode, 0, details)
        self.assertIn(diagnostic, details)
        self.assertFalse(output.exists())

    def check_array_artifact(self, compiler, directory):
        provider = directory / "walk"
        provider.mkdir()
        (provider / "module.json").write_text(json.dumps({"name": "abi_fixture", "c_sources": ["walk.c"]}))
        (provider / "walk.nano").write_text("pub extern fn fs_walkdir(root: string) -> array<string>\n")
        source = directory / "artifact.nano"
        source.write_text('''
            module "walk/walk.nano" as walk
            fn main() -> int {
                unsafe {
                    let entries: array<string> = (walk.fs_walkdir "unused")
                    assert (== (array_length entries) 1)
                    assert (== (at entries 0) "retained")
                    return 0
                }
            }
        ''')
        header = json.dumps(str(ROOT / "src/runtime/dyn_array.h"))
        foreign = f"#include {header}\n" + '''
            #include <stdio.h>
            static const char *entries[] = {"retained"};
            static DynArray fixture = {.length=1, .capacity=1, .elem_type=ELEM_STRING,
                                       .elem_size=sizeof(char *), .data=entries};
            DynArray *fs_walkdir(const char *path) {
                (void)path;
                fputs("foreign entered\\n", stderr);
                return &fixture;
            }
            bool fs_walkdir_release(DynArray *array) { return array == &fixture; }
        '''
        build_env = dict(os.environ)
        if sys.platform == "linux":
            build_env.setdefault("NANO_AS_CAPTURE_HELPER", str(ROOT / "bin/nano_as_capture.so"))
        for version in (None, 1, 2, 99):
            with self.subTest(route="artifact", version=version):
                marker = "" if version is None else f"\nconst uint32_t fs_walkdir__nano_array_abi = {version};\n"
                (provider / "walk.c").write_text(foreign + marker)
                executable = directory / f"artifact-{version}"
                self.run_ok([compiler, str(source), "-o", str(executable)], env=build_env)
                result = subprocess.run([str(executable)], cwd=directory, capture_output=True, text=True, timeout=15)
                if version == 2:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("foreign entered", result.stderr)
                else:
                    self.assertEqual(result.returncode, -signal.SIGABRT, result.stderr)
                    self.assertNotIn("foreign entered", result.stderr)

    @unittest.skipIf(os.environ.get("NANO_TEST_SELFHOST") == "1", "I emit these static shims in my C seed")
    def test_generated_os_array_helpers(self):
        compiler = os.environ.get("NANO_TEST_NATIVE_COMPILER", str(ROOT / "bin/nanoc_c"))
        with tempfile.TemporaryDirectory(prefix="nano-native-array-helpers-") as tmp:
            for fixture in ("test_fs_walkdir", "test_process"):
                with self.subTest(fixture=fixture):
                    source = ROOT / "tests" / (fixture + ".nano")
                    executable = Path(tmp) / fixture
                    self.run_ok([compiler, str(source), "--keep-c", "-o", str(executable)])
                    self.run_ok([str(executable)])

    def test_generated_references(self):
        compiler = os.environ.get("NANO_TEST_NATIVE_COMPILER", str(ROOT / "bin/nanoc_c"))
        selfhost = os.environ.get("NANO_TEST_SELFHOST") == "1"
        cc = shlex.split(os.environ.get("CC", "cc"))
        with tempfile.TemporaryDirectory(prefix="nano-native-array-abi-") as tmp:
            directory = Path(tmp)
            self.check_array_artifact(compiler, directory)
            foreign = directory / "foreign.c"
            foreign.write_text('''
                #include "runtime/dyn_array.h"
                #include <stdio.h>
                static DynArray empty = {.elem_type=ELEM_INT, .elem_size=8};
                #ifdef ARRAY_PARAMETER
                int64_t probe(DynArray *a) { puts("foreign entered"); return a->length == 1 ? 0 : 1; }
                #else
                DynArray *probe(void) { puts("foreign entered"); return &empty; }
                #endif
                #ifdef ABI_VERSION
                const uint32_t probe__nano_array_abi = ABI_VERSION;
                #endif
                ''')
            module = directory / "foreign.nano"
            module.write_text("pub extern fn probe() -> array<int>\n")
            routes = ["direct", "qualified", "value", "qualified_value", "parameter"]
            if selfhost:
                routes.append("shadow")
            for route in routes:
                source = directory / (route + ".nano")
                declaration = (f'module "{module}" as foreign\n' if route.startswith("qualified")
                               else "extern fn probe() -> array<int>\n")
                if route == "parameter":
                    declaration = "extern fn probe(a: array<int>) -> int\n"
                body = ("let f: fn() -> array<int> = probe\nlet a: array<int> = (f)"
                        if route == "value" else
                        "let a: array<int> = (" + ("foreign." if route == "qualified" else "") + "probe)")
                if route == "qualified_value":
                    body = "let f: fn() -> array<int> = foreign.probe\nlet a: array<int> = (f)"
                result_body = body + "\nreturn (array_length a)"
                if route == "parameter":
                    result_body = "let a: array<int> = [7]\nreturn (probe a)"
                if route == "shadow":
                    declaration += "fn local() -> int { return 0 }\nshadow local { assert (== (local) 0) }\n"
                    result_body = "let probe: fn() -> int = local\nreturn (probe)"
                source.write_text(declaration + "\nfn main() -> int { unsafe {\n" + result_body + "\n} }\n")
                if route == "qualified_value":
                    rejected = directory / "qualified_value"
                    command = [compiler, str(source), "-o", str(rejected)]
                    if selfhost:
                        self.run_refused(command, "I require a NanoISA body for a function value", rejected)
                    else:
                        command.append("--keep-c")
                        self.run_refused(command, "Field access requires a struct value", rejected)
                        self.assertFalse(rejected.with_suffix(".c").exists())
                    continue
                # I exercise deliberately incompatible FFI in subprocesses;
                # these are native boundary fixtures, not interpreter shadows.
                variants = [(version, False) for version in (None, 1, 2, 99)]
                if route == "shadow":
                    variants = [(99, False)]
                if route == "direct":
                    variants += [(version, True) for version in (None, 1, 2, 99)]
                for version, static in variants:
                    with self.subTest(route=route, version=version, static=static):
                        library = directory / ("libfixture.dylib" if sys.platform == "darwin" else "libfixture.so")
                        library.unlink(missing_ok=True)
                        archive = directory / "libfixture.a"
                        archive.unlink(missing_ok=True)
                        shared = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
                        if static:
                            shared = ["-c"]
                            library = directory / "foreign.o"
                        self.run_ok([*cc, "-Isrc", *shared, str(foreign),
                                     *(["-DARRAY_PARAMETER"] if route == "parameter" else []),
                                     *([] if version is None else [f"-DABI_VERSION={version}"]),
                                     "-o", str(library)])
                        if static:
                            self.run_ok(["ar", "rcs", str(archive), str(library)])
                        executable = directory / "program"
                        if selfhost:
                            build_env = dict(os.environ, NANO_LDFLAGS=f"-L{shlex.quote(tmp)} -lfixture")
                            command = [compiler, str(source), "-o", str(executable)]
                            # I require a NanoISA ABI catalog entry even with linker flags.
                            if route != "shadow":
                                diagnostic = ("I require a NanoISA body for a function value" if route == "value"
                                              else "unsupported extern result or symbol probe")
                                self.run_refused(command, diagnostic, executable, env=build_env)
                                continue
                            self.run_ok(command, env=build_env)
                        else:
                            self.run_ok([compiler, str(source), "--verbose", "--keep-c", "-L", tmp,
                                         "-lfixture", "-o", str(executable)])
                        run_env = dict(os.environ)
                        run_env["LD_LIBRARY_PATH"] = tmp + ":" + run_env.get("LD_LIBRARY_PATH", "")
                        result = subprocess.run([str(executable)], env=run_env, capture_output=True, text=True, timeout=15)
                        if route == "shadow":
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertNotIn("foreign entered", result.stdout)
                        elif version != 2:
                            self.assertNotEqual(result.returncode, 0)
                            self.assertNotIn("foreign entered", result.stdout)
                            self.assertIn("native array ABI", result.stderr)
                        else:
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertIn("foreign entered", result.stdout)


if __name__ == "__main__":
    unittest.main()
