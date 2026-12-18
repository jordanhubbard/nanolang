"""I check that native StringBuilder handles are kind-checked, live, non-recycled identities (#1192)."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    "tests/test_builder_handles.c",
    "modules/std/collections/collections.c",
    "src/runtime/dyn_array.c", "src/runtime/gc.c", "src/runtime/gc_struct.c",
]
BASE = ["-std=c99", "-D_POSIX_C_SOURCE=200809L", "-g", "-Wall", "-Wextra",
        "-Werror", "-Isrc"]
SAN = ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
       "-fno-omit-frame-pointer"]
# I request an impossible capacity on purpose; the provider must see NULL.
SAN_ENV = {"ASAN_OPTIONS": "allocator_may_return_null=1",
           "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}


def compiler():
    return shlex.split(os.environ.get("CC", "cc"))


class BuilderHandles(unittest.TestCase):
    def build_and_run(self, flags, env=None, sources=None):
        with tempfile.TemporaryDirectory(prefix="nano-builder-handles-") as tmp:
            exe = Path(tmp) / "builder_handles"
            built = subprocess.run(
                [*compiler(), *BASE, *flags, *(sources or SOURCES), "-lm",
                 "-lpthread", "-o", str(exe)],
                cwd=ROOT, capture_output=True, text=True, timeout=120)
            if built.returncode != 0:
                return built
            return subprocess.run([str(exe)], cwd=ROOT, capture_output=True,
                                  text=True, timeout=300,
                                  env={**os.environ, **(env or {})})

    def assert_ok(self, ran):
        self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
        self.assertIn("OK (0 failures)", ran.stdout)
        self.assertNotIn("FAIL ", ran.stdout)

    def test_plain(self):
        self.assert_ok(self.build_and_run(["-O2"]))

    def test_asan_ubsan(self):
        self.assert_ok(self.build_and_run(SAN, SAN_ENV))

    def test_identity_exhaustion(self):
        ran = self.build_and_run([*SAN, "-DNL_SB_TEST_ID_LIMIT=8"], SAN_ENV)
        self.assert_ok(ran)
        self.assertIn("PASS identity_exhaustion", ran.stdout)

    def test_tsan(self):
        probe = self.build_and_run(
            ["-O1", "-fsanitize=thread"], {"TSAN_OPTIONS": "allocator_may_return_null=1"})
        if probe.returncode != 0 and "unexpected memory mapping" in probe.stderr:
            # GCC TSan startup refusal tracked separately under #1198.
            self.skipTest("TSan runtime refuses this host's memory mapping (#1198)")
        self.assert_ok(probe)

    def test_unchecked_provider_is_refused(self):
        """Mutation: the pre-#1192 raw-pointer builder must fail this suite."""
        source = (ROOT / "modules/std/collections/collections.c").read_text()
        start = source.index("/* Builder handles are checked identities")
        end = source.index("static void sb_ensure(")
        raw = (
            "typedef struct { char *buf; int64_t len; int64_t cap; } NLStringBuilder;\n"
            "static NLStringBuilder *sb_resolve(const void *h) { return (NLStringBuilder*)h; }\n"
            "static void *sb_alloc(int64_t cap) {\n"
            "    if (cap < 16) cap = 16;\n"
            "    NLStringBuilder *sb = calloc(1, sizeof *sb); if (!sb) return NULL;\n"
            "    sb->buf = malloc((size_t)cap); if (!sb->buf) { free(sb); return NULL; }\n"
            "    sb->buf[0] = 0; sb->cap = cap; return sb; }\n"
            "static NLStringBuilder *sb_retire(const void *h) { return (NLStringBuilder*)h; }\n"
            "static void sb_destroy(NLStringBuilder *sb) { if (sb) { free(sb->buf); free(sb); } }\n"
        )
        with tempfile.TemporaryDirectory(prefix="nano-builder-mutant-") as tmp:
            mutant = Path(tmp) / "collections.c"
            mutant.write_text(source[:start] + raw + source[end:])
            sources = [str(mutant) if s.endswith("collections.c") else s for s in SOURCES]
            ran = self.build_and_run(
                [*SAN, "-Imodules/std/collections"], SAN_ENV, sources)
        self.assertNotEqual(ran.returncode, 0, ran.stdout)
        for case in ("stale", "repeated_free", "wrong_kind_map", "unknown"):
            self.assertIn(f"FAIL {case}", ran.stdout)
        self.assertIn("PASS valid_control", ran.stdout)


if __name__ == "__main__":
    unittest.main()
