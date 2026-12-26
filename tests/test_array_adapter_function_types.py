"""I call real array artifacts through their actual C function types (#1133).

My generated JSON/filesystem array adapters cast dlsym() results to producer
and cleanup function pointers. Equal object layout does not make a look-alike
struct the same C type, so a Clang function-type sanitizer rejects such calls.
I build the actual providers and the generated caller with Clang
UBSan/ASan at -O0 and -O2, execute them, and prove the check is live by
reintroducing the former look-alike declarations as a refused mutation.
"""
import json
import os
import re
import shlex
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .native_test_tools import BIN
else:
    from native_test_tools import BIN

ROOT = Path(__file__).resolve().parents[1]


def resolve_function_type_clang(env=None):
    environ = os.environ if env is None else env
    override = environ.get("NANO_FUNCTION_TYPE_CC")
    if override:
        return shlex.split(override)
    cc = environ.get("CC")
    if cc:
        candidate = shlex.split(cc)
        if candidate:
            try:
                version = subprocess.run([candidate[0], "--version"], capture_output=True,
                                         text=True, timeout=15, env=environ)
            except OSError:
                version = None
            if version and version.returncode == 0 and "clang" in (version.stdout + version.stderr).lower():
                return candidate
    return shlex.split(shutil.which("clang", path=environ.get("PATH")) or "")


CLANG = resolve_function_type_clang()
SANITIZE = ["-fsanitize=address,undefined,function", "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer", "-g"]
LINK = ["-lm", *(["-ldl"] if sys.platform.startswith("linux") else [])]
RUNTIME = ["src/runtime/dyn_array.c", "src/runtime/gc.c", "src/runtime/gc_struct.c"]
LOOK_ALIKE = ("typedef enum { nh_int=1, nh_float=2, nh_string=3, nh_bool=4,\n"
              "    nh_array=5, nh_struct=6, nh_pointer=7, nh_u8=8 } nh_element;\n"
              "typedef struct { int64_t length, capacity; nh_element elem_type;\n"
              "    size_t elem_size; void *data; } nh_array_value;\n"
              "#define ELEM_STRING nh_string\n")


@unittest.skipUnless(CLANG, "I require Clang (or NANO_FUNCTION_TYPE_CC) for function-type checks")
class ArrayAdapterFunctionTypes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="nano-array-adapter-types-")
        cls.work = Path(cls.tmp.name)
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        cls.libraries = {
            "fs": cls.library("fs", ["modules/std/fs.c", *RUNTIME], suffix),
            "filesystem": cls.library("filesystem", ["modules/filesystem/filesystem.c", *RUNTIME], suffix),
            "json": cls.library("json", ["modules/std/json/json.c", "src/cJSON.c", *RUNTIME], suffix,
                                ["-Imodules/std/json"]),
        }
        cls.data = cls.work / "data"
        (cls.data / "child").mkdir(parents=True)
        (cls.data / "only.txt").write_text("retained")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_checked(cls, args, **kwargs):
        result = subprocess.run([str(x) for x in args], cwd=ROOT, capture_output=True,
                                text=True, timeout=180, **kwargs)
        if result.returncode:
            raise AssertionError(f"{args}\n{result.stdout}{result.stderr}")
        return result

    @classmethod
    def library(cls, name, sources, suffix, extra=()):
        output = cls.work / f"lib{name}{suffix}"
        cls.run_checked([*CLANG, "-std=c11", "-D_GNU_SOURCE", "-O1", "-shared", "-fPIC", "-Isrc",
                         *extra, *SANITIZE, *sources, "-o", output])
        return output

    def module(self, name, text):
        source, module = self.work / f"{name}.nasm", self.work / f"{name}.nvm"
        source.write_text(text)
        self.run_checked([BIN / "nanoisa", "asm", source, "-o", module])
        generated = self.work / f"{name}.c"
        self.run_checked([BIN / "nvm2c", module, "-o", generated])
        return generated.read_text()

    def execute(self, name, source, optimization):
        c, binary = self.work / f"{name}{optimization}.c", self.work / f"{name}{optimization}"
        c.write_text(source)
        compiled = subprocess.run([*CLANG, "-std=c11", optimization, "-Wall", "-Wextra", "-Werror",
                                   *SANITIZE, str(c), "-o", str(binary), *LINK],
                                  capture_output=True, text=True, timeout=180)
        self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
        # I keep local symbolization without waiting on a debuginfod server.
        environment = {**os.environ, "DEBUGINFOD_URLS": "", "ASAN_OPTIONS": "detect_leaks=0",
                       "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}
        return subprocess.run([str(binary)], capture_output=True, text=True, timeout=60, env=environment)

    @staticmethod
    def imports(entries):
        return "".join(f".import {json.dumps(str(library))} {json.dumps(symbol)} {signature}\n"
                       f".import_kind {index} artifact\n"
                       for index, (library, symbol, signature) in enumerate(entries))

    def programs(self):
        fs, filesystem, json_lib = (self.libraries[k] for k in ("fs", "filesystem", "json"))
        only = str(self.data / "only.txt")
        first = "PUSH_I64 0\nARR_GET\nPUSH_STR expected\nEQ\nASSERT\n"
        yield "fs_walkdir", self.imports([(fs, "fs_walkdir", "array string")]) + (
            f".string root {json.dumps(str(self.data))}\n.string expected {json.dumps(only)}\n"
            ".entry main\n.function main 0 0 0 int 1\nPUSH_STR root\nCALL_EXTERN 0\n"
            + first + "PUSH_I64 0\nRET\n.end\n")
        yield "nl_fs_list", self.imports([(filesystem, "nl_fs_list_files", "array string string"),
                                          (filesystem, "nl_fs_list_dirs", "array string")]) + (
            f".string root {json.dumps(str(self.data))}\n.string extension \".txt\"\n"
            ".string expected \"only.txt\"\n.string child \"child\"\n"
            ".entry main\n.function main 0 0 0 int 1\nPUSH_STR root\nPUSH_STR extension\nCALL_EXTERN 0\n"
            + first + "PUSH_STR root\nCALL_EXTERN 1\nPUSH_I64 0\nARR_GET\nPUSH_STR child\nEQ\nASSERT\n"
            "PUSH_I64 0\nRET\n.end\n")
        yield "nl_json_object_keys", self.imports([(json_lib, "nl_json_parse", "opaque string"),
                                                   (json_lib, "nl_json_object_keys", "array opaque"),
                                                   (json_lib, "nl_json_free", "void opaque")]) + (
            ".string text \"{\\\"alpha\\\":1}\"\n.string expected \"alpha\"\n"
            ".entry main\n.function main 0 1 0 int 1\nPUSH_STR text\nCALL_EXTERN 0\nSTORE_LOCAL 0\n"
            "LOAD_LOCAL 0\nCALL_EXTERN 1\n" + first + "LOAD_LOCAL 0\nCALL_EXTERN 2\n"
            "PUSH_I64 0\nRET\n.end\n")

    def test_actual_types_execute_and_look_alike_types_are_refused(self):
        for name, text in self.programs():
            source = self.module(name, text)
            # I emit the runtime's own declaration, never a renamed look-alike.
            self.assertIn("} DynArray;", source)
            self.assertIn("static DynArray *(*walk)(", source)
            self.assertIn("static bool (*release)(DynArray *);", source)
            self.assertNotIn("nh_array_value", source)
            self.assertNotIn("nvalue_require_byte_integer", source)
            declaration = re.search(r"#ifndef NANO_DYN_ARRAY_ABI_TYPES_DEFINED\n.*?\n#endif\n",
                                    source, re.S)
            self.assertIsNotNone(declaration)
            mutated = (source.replace(declaration.group(0), LOOK_ALIKE)
                       .replace("DynArray", "nh_array_value"))
            for optimization in ("-O0", "-O2"):
                with self.subTest(provider=name, optimization=optimization):
                    actual = self.execute(name, source, optimization)
                    self.assertEqual(actual.returncode, 0, actual.stdout + actual.stderr)
                    refused = self.execute(name + "_look_alike", mutated, optimization)
                    self.assertNotEqual(refused.returncode, 0, refused.stdout + refused.stderr)
                    self.assertIn("through pointer to incorrect function type", refused.stderr)

    def test_shared_declaration_preserves_runtime_abi(self):
        probe = self.work / "abi.c"
        probe.write_text(
            '#include "runtime/dyn_array.h"\n#include <stddef.h>\n'
            '_Static_assert(NANO_DYN_ARRAY_ABI_VERSION == 2u, "version");\n'
            '_Static_assert(ELEM_INT == 1 && ELEM_FLOAT == 2 && ELEM_STRING == 3 && ELEM_BOOL == 4 &&\n'
            '  ELEM_ARRAY == 5 && ELEM_STRUCT == 6 && ELEM_POINTER == 7 && ELEM_U8 == 8, "values");\n'
            '_Static_assert(offsetof(DynArray, length) == 0 && offsetof(DynArray, capacity) == 8 &&\n'
            '  offsetof(DynArray, elem_type) == 16 && offsetof(DynArray, elem_size) == 24 &&\n'
            '  offsetof(DynArray, data) == 32 && sizeof(DynArray) == 40, "layout");\n'
            '_Static_assert(sizeof(((DynArray *)0)->elem_size) == sizeof(size_t), "width");\n'
            'int main(void) { return 0; }\n')
        self.run_checked([*CLANG, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Isrc", "-fsyntax-only", probe])

    def test_compiler_selection_prefers_explicit_and_clang_cc(self):
        with tempfile.TemporaryDirectory(prefix="nano-ft-cc-") as tmp:
            root = Path(tmp)
            path_dir = root / "path"
            path_dir.mkdir()
            path_clang = path_dir / "clang"
            path_clang.write_text("#!/bin/sh\necho 'Apple clang version 21.0.0'\n")
            path_clang.chmod(0o700)
            brew_clang = root / "homebrew-clang"
            brew_clang.write_text("#!/bin/sh\necho 'Homebrew clang version 21.1.0'\n")
            brew_clang.chmod(0o700)
            gcc = root / "gcc"
            gcc.write_text("#!/bin/sh\necho 'gcc (Ubuntu) 13.3.0'\n")
            gcc.chmod(0o700)

            base = {"PATH": str(path_dir)}
            # Explicit NANO_FUNCTION_TYPE_CC always wins.
            self.assertEqual(
                resolve_function_type_clang({**base, "CC": str(gcc), "NANO_FUNCTION_TYPE_CC": str(brew_clang)}),
                [str(brew_clang)],
            )
            # Clang CC beats a different clang wrapper earlier on PATH (Darwin capture wrapper gap).
            self.assertEqual(
                resolve_function_type_clang({**base, "CC": str(brew_clang)}),
                [str(brew_clang)],
            )
            # Non-Clang CC (e.g., Linux cc/gcc) falls through to clang on PATH.
            self.assertEqual(
                resolve_function_type_clang({**base, "CC": str(gcc)}),
                [str(path_clang)],
            )


if __name__ == "__main__":
    unittest.main()
