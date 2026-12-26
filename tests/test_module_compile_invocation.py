"""I check one compiler invocation supplies diagnostics and exit status."""
import os
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = r'''import os, pathlib, sys, json, time
args = sys.argv[1:]
mode = os.environ["PROBE_MODE"]
if "-c" not in args and mode == "link_overlap":
    pathlib.Path("link.ready.tmp").write_text(json.dumps(args))
    pathlib.Path("link.ready.tmp").rename("link.ready")
    deadline = time.monotonic() + 120
    while not pathlib.Path("link.release").exists():
        if time.monotonic() > deadline:
            sys.exit(8)
        time.sleep(0.01)
if "-c" not in args and mode == "link_partial":
    pathlib.Path(args[args.index("-o") + 1]).write_bytes(b"partial executable")
    sys.exit(7)
if "-c" in args and pathlib.Path(args[-1]).name == "source.c":
    log = pathlib.Path(os.environ["PROBE_LOG"])
    first = not log.exists()
    with log.open("a") as stream:
        stream.write("compile\n")
    if mode == "escaped_filename":
        source = pathlib.Path(args[-1])
        assert source.parent.name.startswith(".nano-module-")
        assert all(32 <= ord(character) < 127 and character not in '\\"' for character in str(source))
    if mode == "missing":
        sys.exit(0)
    if mode == "partial":
        pathlib.Path(args[args.index("-o") + 1]).write_bytes(b"partial object")
        sys.stderr.write("I failed this compiler invocation.\n")
        sys.exit(7)
    if mode == "overlap":
        identity = os.environ["PROBE_ID"]
        pathlib.Path(identity + ".ready").write_text(json.dumps(args))
        deadline = time.monotonic() + 45
        while not pathlib.Path(identity + ".release").exists():
            if time.monotonic() > deadline:
                sys.exit(8)
            time.sleep(0.01)
    if mode == "flood" or (mode == "fail_first" and first):
        sys.stderr.write("I failed this compiler invocation.\n")
        if mode == "flood":
            sys.stderr.write("diagnostic\n" * 32768)
        sys.exit(7)
os.execv(os.environ["PROBE_REAL_CC"], [os.environ["PROBE_REAL_CC"]] + args)
'''


class ModuleCompileInvocation(unittest.TestCase):
    def check_compile(self, mode):
        with tempfile.TemporaryDirectory(prefix="nanolang-module-invocation-") as directory:
            path = Path(directory)
            link_arguments = []
            if mode in ("quoted_library", "shell_library"):
                library_name = "probe space's" if mode == "quoted_library" else "probe$(touch injected)"
                library_dir = path / ("library space's" if mode == "quoted_library" else "library$(touch injected)")
                library_dir.mkdir()
                (path / "library.c").write_text("#include <stdint.h>\nint64_t probe_value(void) { return 42; }\n")
                subprocess.run(["cc", "-c", str(path / "library.c"), "-o", str(path / "library.o")],
                               check=True, capture_output=True, timeout=20)
                subprocess.run(["ar", "rcs", str(library_dir / ("lib" + library_name + ".a")), str(path / "library.o")],
                               check=True, capture_output=True, timeout=20)
                link_arguments = ["-L", str(library_dir), "-l", library_name]
            output_name = "program"
            if mode == "quoted_output":
                output_name = "program space's"
            elif mode == "shell_output":
                output_name = "program$(touch injected)"
            module_relative = "single_invocation_probe.nano"
            if mode == "escaped_filename":
                module_relative = 'single_invocation_probe"back\\slash\nline\ttab\rreturn.nano'
            if mode == "comment_path":
                (path / "comment*").mkdir()
                module_relative = "comment*/single_invocation_probe.nano"
            if mode == "encoded_metadata_call":
                module_relative = "__nano_hex_single_invocation_probe.nano"
            if mode in ("quoted_filename", "shell_filename"):
                module_relative = ("single_invocation_probe space's.nano" if mode == "quoted_filename" else
                                   "single_invocation_probe$(touch injected).nano")
            if mode in ("quoted_path", "shell_path"):
                parent = "odd space's" if mode == "quoted_path" else "odd$(touch injected)"
                (path / parent).mkdir()
                module_relative = parent + "/single_invocation_probe.nano"
            (path / module_relative).write_text(
                "module single_invocation_probe\n"
                + ("pub fn answer() -> int { let value: int = 42 assert (== value 42) return value }\n"
                   if mode == "escaped_filename" else "pub fn answer() -> int { return 42 }\n")
                + "shadow answer { assert (== (answer) 42) }\n")
            import_path = json.dumps(module_relative, ensure_ascii=False)
            if mode == "nul_path":
                import_path = '"single_invocation_probe.nano\\0ignored"'
            (path / "main.nano").write_text(
                f'module {import_path} as probe\n' +
                ("extern fn probe_value() -> int\n" if link_arguments else "") +
                ("extern fn ___module_name___nano_hex_single_invocation_probe() -> string\n" if mode == "encoded_metadata_call" else "") +
                "fn main() -> int { assert (== (probe.answer) 42) " +
                ("unsafe { assert (== (probe_value) 42) } " if link_arguments else "") +
                ('unsafe { assert (== (___module_name___nano_hex_single_invocation_probe) "__nano_hex_single_invocation_probe") } ' if mode == "encoded_metadata_call" else "") +
                "return 0 }\n" +
                ("shadow main { assert (== (probe.answer) 42) }\n" if link_arguments else
                 "shadow main { assert (== (main) 0) }\n"))
            wrapper = path / "compiler.py"
            wrapper.write_text(WRAPPER)
            env = os.environ.copy()
            env.update(NANO_CC=f"{sys.executable} {wrapper}", PROBE_LOG=str(path / "calls"),
                       PROBE_MODE=mode, PROBE_REAL_CC=shutil.which("cc"), TMPDIR=directory)
            if mode == "long_command":
                env["NANO_CC"] = " " * 5000 + env["NANO_CC"]
            if mode == "quoted_tmp":
                temporary = path / "temporary space's$(touch injected)"
                temporary.mkdir()
                env["TMPDIR"] = str(temporary)
            compiler = self.compiler()
            if mode in ("quoted_root", "shell_root"):
                root = path / ("checkout space's" if mode == "quoted_root" else "checkout$(touch injected)")
                (root / "bin").mkdir(parents=True)
                shutil.copy2(compiler, root / "bin/nanoc_c")
                for child in ("src", "modules", "scripts"):
                    (root / child).symlink_to(ROOT / child, target_is_directory=True)
                compiler = str(root / "bin/nanoc_c")
            if mode == "overlap":
                processes = []
                try:
                    for identity in ("one", "two"):
                        processes.append(subprocess.Popen(
                            [compiler, "main.nano", "-o", "program-" + identity], cwd=path,
                            env=dict(env, PROBE_ID=identity), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True))
                    deadline = time.monotonic() + 40
                    while not all((path / (name + ".ready")).exists() for name in ("one", "two")):
                        self.assertTrue(all(p.poll() is None for p in processes), "compiler exited before barrier")
                        self.assertLess(time.monotonic(), deadline, "compiler barrier timed out")
                        time.sleep(0.01)
                    commands = [json.loads((path / (name + ".ready")).read_text()) for name in ("one", "two")]
                    sources = [path / args[-1] for args in commands]
                    objects = [path / args[args.index("-o") + 1] for args in commands]
                    self.assertNotEqual(sources[0], sources[1], "shared generated source")
                    self.assertNotEqual(objects[0], objects[1], "shared output during compilation")
                    for source in sources:
                        self.assertEqual(source.parent.stat().st_mode & 0o777, 0o700)
                    (path / "one.release").touch()
                    output, _ = processes[0].communicate(timeout=45)
                    self.assertEqual(processes[0].returncode, 0, output[-4000:])
                    self.assertFalse(sources[0].exists())
                    self.assertTrue(sources[1].exists(), "first build removed the second build's source")
                    (path / "two.release").touch()
                    output, _ = processes[1].communicate(timeout=45)
                    self.assertEqual(processes[1].returncode, 0, output[-4000:])
                    self.assertFalse(sources[1].parent.exists())
                    for identity in ("one", "two"):
                        subprocess.run([str(path / ("program-" + identity))], check=True, timeout=10)
                    self.assertEqual((path / "calls").read_text().splitlines(), ["compile", "compile"])
                finally:
                    for process in processes:
                        if process.poll() is None:
                            os.killpg(process.pid, signal.SIGKILL)
                        process.communicate()
                return
            cached = path / "obj/nano_modules/single_invocation_probe.o"
            if mode in ("partial", "missing"):
                cached.parent.mkdir(parents=True)
                cached.write_bytes(b"previous object")
                os.utime(cached, (1, 1))
            if mode in ("partial", "missing", "link_partial"):
                (path / output_name).write_bytes(b"previous executable")
            process = subprocess.Popen([compiler, "main.nano", "-o", output_name] + link_arguments, cwd=path,
                                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, start_new_session=True)
            try:
                output, _ = process.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                output, _ = process.communicate()
                self.fail("I did not drain compiler diagnostics before waiting: " + output[-2000:])
            calls = (path / "calls").read_text().splitlines() if (path / "calls").exists() else []
            if mode == "nul_path":
                self.assertNotEqual(process.returncode, 0)
                self.assertEqual(calls, [])
                self.assertIn("I cannot use a NUL byte in a module path.", output)
                self.assertFalse((path / output_name).exists())
                return
            self.assertFalse((path / "injected").exists(), "module path executed a shell substitution")
            if mode == "long_command":
                self.assertEqual(calls, [], output[-4000:])
                self.assertNotEqual(process.returncode, 0)
                self.assertIn("I could not represent all module compiler arguments.", output)
                return
            self.assertEqual(calls, ["compile"], output[-4000:])
            if mode in ("success", "quoted_path", "shell_path", "quoted_output", "shell_output", "quoted_tmp", "quoted_library", "shell_library", "quoted_root", "shell_root", "quoted_filename", "shell_filename", "encoded_metadata_call", "comment_path", "escaped_filename"):
                self.assertEqual(process.returncode, 0, output[-4000:])
                subprocess.run([str(path / output_name)], check=True, timeout=10)
            else:
                self.assertNotEqual(process.returncode, 0, output[-4000:])
                expected = {
                    "missing": "I could not publish the module object",
                    "link_partial": "C compilation failed",
                }.get(mode, "I failed this compiler invocation.")
                self.assertIn(expected, output)
                if mode in ("partial", "missing", "link_partial"):
                    self.assertEqual((path / output_name).read_bytes(), b"previous executable")
                else:
                    self.assertFalse((path / output_name).exists())
                if mode in ("partial", "missing"):
                    self.assertEqual(cached.read_bytes(), b"previous object")
                if mode == "link_partial":
                    self.assertFalse(list(path.glob(".nano-output-*")))
                    self.assertFalse(list((path / "obj/nano_modules").rglob("*.o")))

    def test_link_failure_preserves_previous_executable(self):
        self.check_compile("link_partial")

    def test_gcc_profile_reuse_through_staged_native_links(self):
        gcc = shutil.which("gcc")
        if not gcc or "__clang__" in subprocess.check_output(
            [gcc, "-dM", "-E", "-x", "c", "-"], input="", text=True, timeout=10
        ):
            self.skipTest("I require GCC for feedback profile generation and reuse.")

        for keep_c, profile_dir, save_temps in (
            (False, "", ""), (True, "=profile", ""),
            (False, "", "-save-temps=obj"), (True, "=profile", "-save-temps=obj"),
        ):
            with self.subTest(keep_c=keep_c, save_temps=save_temps), tempfile.TemporaryDirectory(
                prefix="nanolang-gcc-profile-"
            ) as directory:
                path = Path(directory)
                (path / "main.nano").write_text(
                    'fn main() -> int { (println 42) return 0 }\n')
                (path / "output dir").mkdir()
                output = Path("output dir/program")
                args = [self.compiler(), "main.nano", "-o", str(output)]
                if keep_c:
                    args.append("--keep-c")
                env = dict(os.environ, NANO_CC=gcc, TMPDIR=str(path))
                for mode in ("generate", "use"):
                    env["NANO_CFLAGS"] = (
                        f"-O2 -fprofile-{mode}{profile_dir} "
                        f"-Werror=missing-profile -Werror=coverage-mismatch {save_temps}")
                    result = subprocess.run(args, cwd=path, env=env, capture_output=True,
                                            text=True, timeout=90)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(subprocess.check_output([path / output], cwd=path,
                                                             text=True, timeout=10), "42\n")
                    self.assertFalse(list((path / output.parent).glob(".nano-output-*")))
                    self.assertFalse(list(path.glob(".nano-profile-*")))
                    if save_temps:
                        for suffix in (".i", ".s", ".o"):
                            self.assertTrue((path / output.parent / f"program-program{suffix}").is_file())
                    if mode == "generate":
                        profile_path = path / ("profile" if profile_dir else output.parent)
                        profiles = list(profile_path.glob("*.gcda"))
                        self.assertTrue(any(p.name.endswith("program-program.gcda") for p in profiles),
                                        profiles)
                        self.assertTrue(any(p.name.endswith("program-gc.gcda") for p in profiles),
                                        profiles)
                        self.assertFalse(any(".nano-output-" in p.name for p in profiles), profiles)

    def test_same_basename_in_transitive_imports(self):
        with tempfile.TemporaryDirectory(prefix="nanolang-module-closure-") as directory:
            path = Path(directory)
            for owner, value in (("left", 17), ("right", 25)):
                (path / owner).mkdir()
                (path / owner / "module.nano").write_text(
                    f"module {owner}\npub fn number() -> int {{ return {value} }}\n"
                    f"shadow number {{ assert (== (number) {value}) }}\n")
            (path / "bridge.nano").write_text(
                'module "right/module.nano" as right\n'
                'pub fn number() -> int { return (right.number) }\n'
                'shadow number { assert (== (number) 25) }\n')
            (path / "main.nano").write_text(
                'module "left/module.nano" as left\nmodule "bridge.nano" as bridge\n'
                'fn main() -> int { (println (+ (left.number) (bridge.number))) return 0 }\n'
                'shadow main { assert (== (+ (left.number) (bridge.number)) 42) }\n')
            result = subprocess.run(
                [self.compiler(), "main.nano", "-o", "program"], cwd=path,
                capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(subprocess.check_output([path / "program"], text=True, timeout=10), "42\n")
            self.assertFalse(list((path / "obj/nano_modules").rglob("*.o")))

    def test_overlapping_final_links_use_private_objects(self):
        for second_source in ("second/main.nano", "first/main.nano"):
            with self.subTest(second_source=second_source), tempfile.TemporaryDirectory(
                prefix="nanolang-module-link-overlap-"
            ) as directory:
                path = Path(directory)
                for owner, value in (("first", 17), ("second", 25)):
                    tree = path / owner
                    tree.mkdir()
                    (tree / "module.nano").write_text(
                        f"module {owner}\n"
                        f"pub fn number() -> int {{ return {value} }}\n"
                        f"shadow number {{ assert (== (number) {value}) }}\n")
                    (tree / "main.nano").write_text(
                        'module "module.nano" as dep\n'
                        'fn main() -> int { (println (dep.number)) return 0 }\n'
                        f'shadow main {{ assert (== (dep.number) {value}) }}\n')
                wrapper = path / "compiler.py"
                wrapper.write_text(WRAPPER)
                env = dict(os.environ, NANO_CC=f"{sys.executable} {wrapper}", TMPDIR=directory,
                           PROBE_REAL_CC=shutil.which("cc"), PROBE_LOG=str(path / "calls"),
                           PROBE_MODE="link_overlap")
                first = subprocess.Popen(
                    [self.compiler(), "first/main.nano", "-o", "program-first"], cwd=path,
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    start_new_session=True)
                try:
                    deadline = time.monotonic() + 60
                    ready = path / "link.ready"
                    while not ready.exists() and first.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.01)
                    if not ready.exists():
                        output = first.communicate(timeout=10)[0] if first.poll() is not None else ""
                        self.fail("I did not reach the first final link. " + output)
                    objects = [path / arg for arg in json.loads(ready.read_text())
                               if arg.startswith("obj/nano_modules/") and arg.endswith(".o")]
                    self.assertEqual(len(objects), 1)
                    self.assertTrue(objects[0].is_file())
                    second = subprocess.run(
                        [self.compiler(), second_source, "-o", "program-second"], cwd=path,
                        env=dict(env, PROBE_MODE="success"), capture_output=True, text=True, timeout=90)
                    self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
                    self.assertTrue(objects[0].is_file(), "The second invocation removed the first object.")
                    (path / "link.release").touch()
                    output, _ = first.communicate(timeout=90)
                    self.assertEqual(first.returncode, 0, output)
                    self.assertFalse(objects[0].exists())
                    self.assertEqual(subprocess.check_output([path / "program-first"], text=True, timeout=10), "17\n")
                    expected = "25\n" if second_source.startswith("second/") else "17\n"
                    self.assertEqual(subprocess.check_output([path / "program-second"], text=True, timeout=10), expected)
                finally:
                    if first.poll() is None:
                        os.killpg(first.pid, signal.SIGKILL)
                    first.communicate()

    @staticmethod
    def compiler():
        return str(Path(os.environ.get("NANOLANG_COMPILER", ROOT / "bin/nanoc_c")).resolve())

    def test_success_runs_compiler_once(self):
        self.check_compile("success")

    def test_first_failure_is_not_hidden_by_retry(self):
        self.check_compile("fail_first")

    def test_large_diagnostics_are_drained(self):
        self.check_compile("flood")

    def test_overlapping_builds_have_private_intermediates(self):
        self.check_compile("overlap")

    def test_failed_partial_object_does_not_replace_cache(self):
        self.check_compile("partial")

    def test_success_without_an_object_cannot_publish(self):
        self.check_compile("missing")

    def test_module_directory_with_spaces_and_quote(self):
        self.check_compile("quoted_path")

    def test_module_directory_cannot_execute_shell_substitution(self):
        self.check_compile("shell_path")

    def test_truncated_command_is_not_executed(self):
        self.check_compile("long_command")

    def test_output_path_with_spaces_and_quote(self):
        self.check_compile("quoted_output")

    def test_output_path_cannot_execute_shell_substitution(self):
        self.check_compile("shell_output")

    def test_temporary_directory_remains_literal(self):
        self.check_compile("quoted_tmp")

    def test_library_names_and_directories_with_spaces_and_quotes(self):
        self.check_compile("quoted_library")

    def test_library_arguments_cannot_execute_shell_substitution(self):
        self.check_compile("shell_library")

    def test_checkout_directory_with_spaces_and_quote(self):
        self.check_compile("quoted_root")

    def test_checkout_directory_cannot_execute_shell_substitution(self):
        self.check_compile("shell_root")

    def test_module_filename_with_spaces_and_quote(self):
        self.check_compile("quoted_filename")

    def test_module_filename_cannot_execute_shell_substitution(self):
        self.check_compile("shell_filename")

    def test_encoded_metadata_call_preserves_reported_name(self):
        self.check_compile("encoded_metadata_call")

    def test_metadata_c_literal_byte_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            emitter = path / "emit.c"
            emitter.write_text(r'''
#include "module_symbol.h"
int main(void) {
    char bytes[256];
    for (unsigned i = 1; i < 256; i++) bytes[i - 1] = (char)i;
    bytes[255] = 0;
    puts(module_c_literal(bytes));
    return 0;
}
''')
            flags = ["cc", "-std=c99", "-Wall", "-Wextra", "-Werror",
                     "-fsanitize=undefined", "-fno-sanitize-recover=undefined"]
            subprocess.run(flags + ["-I", str(ROOT / "src"), str(emitter),
                                    "-o", str(path / "emit")], check=True, capture_output=True)
            literal = subprocess.check_output([str(path / "emit")], text=True).strip()
            consumer = path / "consume.c"
            consumer.write_text("#include <assert.h>\nint main(void) {\n"
                                "const unsigned char bytes[] = " + literal + ";\n"
                                "assert(sizeof(bytes) == 256);\n"
                                "for (unsigned i = 1; i < 256; i++) assert(bytes[i-1] == i);\n"
                                "assert(bytes[255] == 0); return 0; }\n")
            subprocess.run(flags + ["-trigraphs", str(consumer), "-o", str(path / "consume")],
                           check=True, capture_output=True)
            subprocess.run([str(path / "consume")], check=True, timeout=10)

    def test_metadata_path_cannot_close_generated_comment(self):
        self.check_compile("comment_path")

    def test_import_path_escapes_resolve_actual_filename(self):
        self.check_compile("escaped_filename")

    def test_import_path_nul_cannot_select_truncated_filename(self):
        self.check_compile("nul_path")

    def test_symbol_suffix_collisions_and_call_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            driver = path / "symbols.c"
            driver.write_text(r'''
#include "module_symbol.h"
#include <assert.h>
int main(void) {
    const char *names[] = {"plain", "a-b", "a_b", "a b", "a'b", "",
        "__nano_hex_612d62", "__nano_hex_", "a$(touch marker)", "\xc3\xa9",
        "9probe", "__nano_hex_3970726f6265"};
    char symbols[12][4096];
    for (unsigned i = 0; i < sizeof(names)/sizeof(names[0]); i++) {
        strcpy(symbols[i], module_symbol_suffix(names[i]));
        assert(!(symbols[i][0] >= '0' && symbols[i][0] <= '9'));
        for (const char *p = symbols[i]; *p; p++)
            assert((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
                   (*p >= '0' && *p <= '9') || *p == '_');
        for (unsigned j = 0; j < i; j++) assert(strcmp(symbols[i], symbols[j]) != 0);
        char logical[8192], expected[8192];
        snprintf(logical, sizeof(logical), "___module_name_%s", names[i]);
        snprintf(expected, sizeof(expected), "___module_name_%s", symbols[i]);
        assert(strcmp(module_helper_c_name(logical), expected) == 0);
    }
    assert(strcmp(symbols[0], "plain") == 0);
    assert(strcmp(symbols[2], "a_b") == 0);
    return 0;
}
''')
            subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror",
                            "-fsanitize=undefined", "-fno-sanitize-recover=undefined",
                            "-I", str(ROOT / "src"), str(driver), "-o", str(path / "test")],
                           check=True, capture_output=True, timeout=20)
            subprocess.run([str(path / "test")], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
