"""I exercise my checked Builder provider through NanoLang's source routes."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/fixtures/builder_source"
BUILDER = ROOT / "modules/std/collections"
BUILDER_SIGNATURES = {
    "nl_sb_new": ["opaque"],
    "nl_sb_with_capacity": ["opaque", "int"],
    "nl_sb_append": ["void", "opaque", "string"],
    "nl_sb_append_char": ["void", "opaque", "int"],
    "nl_sb_clear": ["void", "opaque"],
    "nl_sb_length": ["int", "opaque"],
    "nl_sb_capacity": ["int", "opaque"],
    "nl_sb_to_string": ["string", "opaque"],
    "nl_sb_free": ["void", "opaque"],
}


class BuilderRouteCase(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nano-builder-routes-")))

    def run_command(self, *argv, check=True):
        result = subprocess.run(
            argv, cwd=ROOT, capture_output=True, text=True, timeout=90
        )
        if check:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def exercise_bytecode(self, producer):
        module = self.work / "builder.nvm"
        self.run_command(*producer, SOURCE / "checked_builder.nano", "--emit-nvm", "-o", module)
        dump = self.run_command(ROOT / "bin/nanoisa", "dump", module).stdout.splitlines()
        imports = [shlex.split(line) for line in dump if line.startswith(".import ")]
        builder_imports = [entry for entry in imports if entry[2].startswith("nl_sb_")]
        self.assertEqual(len(builder_imports), len(BUILDER_SIGNATURES))
        self.assertEqual({entry[2]: entry[3:] for entry in builder_imports}, BUILDER_SIGNATURES)
        providers = {Path(entry[1]) for entry in builder_imports}
        self.assertEqual(len(providers), 1)
        provider = providers.pop()
        self.assertTrue(provider.is_absolute() and provider.is_file(), provider)
        self.assertRegex(provider.name, r"^libstd_collections\.(so|dylib)$")
        for index, entry in enumerate(imports):
            if entry in builder_imports:
                self.assertIn(f".import_kind {index} artifact", dump)
        self.run_command(ROOT / "bin/nano_vm", module)


class BuilderSourceRoutes(BuilderRouteCase):
    def test_seed_shadows_and_native_execution(self):
        for name in ("checked_builder", "builder_spelling"):
            with self.subTest(source=name):
                executable = self.work / name
                self.run_command(ROOT / "bin/nanoc_c", SOURCE / f"{name}.nano", "-o", executable)
                self.run_command(executable)

    def test_c_produced_bytecode(self):
        self.exercise_bytecode([ROOT / "bin/nano_virt"])


class PureBuilderSourceRoutes(BuilderRouteCase):
    def setUp(self):
        seed = os.environ.get("NANO_BUILDER_TEST_SEED")
        if not seed:
            self.skipTest("I require NANO_BUILDER_TEST_SEED for the pure source route")
        super().setUp()
        self.producer = [ROOT / "bin/nano_vm", Path(seed).resolve(), "--"]

    def test_pure_produced_bytecode(self):
        self.exercise_bytecode(self.producer)

    def test_noncanonical_provider_preserves_output(self):
        copy = self.work / "copy"
        copy.mkdir()
        for name in ("stringbuilder.nano", "collections.c", "collections.h", "module.json"):
            shutil.copyfile(BUILDER / name, copy / name)
        source = self.work / "main.nano"
        source.write_text(
            (SOURCE / "checked_builder.nano").read_text().replace(
                "std/collections/stringbuilder.nano", str(copy / "stringbuilder.nano")
            )
        )
        output = self.work / "prior.nvm"
        prior = b"I retain my prior Builder module.\n"
        output.write_bytes(prior)
        result = self.run_command(*self.producer, source, "--emit-nvm", "-o", output, check=False)
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout + result.stderr, r"canonical collection|unsupported local type StringBuilder")
        self.assertEqual(output.read_bytes(), prior)

    def test_map_identity_cannot_fill_a_builder_field(self):
        source = self.work / "main.nano"
        source.write_text(
            'from "std/collections/stringbuilder.nano" import StringBuilder, sb_new, sb_free\n'
            'from "std/collections/hashmap.nano" import HashMap, map_new, map_free\n'
            'fn main() -> int {\n'
            '    let builder: StringBuilder = (sb_new)\n'
            '    let map: HashMap = (map_new)\n'
            '    let wrapper: StringBuilder = StringBuilder { raw: builder.raw }\n'
            '    (sb_free wrapper)\n'
            '    (map_free map)\n'
            '    return 0\n'
            '}\n'
        )
        output = self.work / "prior.nvm"
        self.run_command(*self.producer, source, "--emit-nvm", "-o", output)
        self.run_command(ROOT / "bin/nano_vm", output)
        prior = output.read_bytes()
        source.write_text(source.read_text().replace("raw: builder.raw", "raw: map.raw"))
        result = self.run_command(*self.producer, source, "--emit-nvm", "-o", output, check=False)
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(output.read_bytes(), prior)
