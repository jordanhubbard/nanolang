"""I check the inputs and publication owners in my native planning inventory."""

from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from scripts import litai_native_inventory as inventory


class NativeInventoryTests(unittest.TestCase):
    def test_trace_groups_keep_shell_recipes_and_conditional_link_variants(self):
        units = inventory.parse_trace(
            "Makefile.gnu:10: target 'bin' does not exist\n"
            "mkdir -p bin\n"
            "Makefile.gnu:11: update target 'bin/nanoc_c' due to: obj/main.o\n"
            "if test -f obj/main.gcno; then \\\n"
            "  cc --coverage -o bin/nanoc_c obj/main.o; \\\n"
            "else \\\n"
            "  cc -o bin/nanoc_c obj/main.o; \\\n"
            "fi\n"
            "Makefile.gnu:19: update target '.bootstrap1.built' due to: bin/nanoc_c\n"
            "python3 scripts/bootstrap_nanoisa.py stage1 --timeout 1800\n"
        )
        self.assertEqual(units["bin"]["make_prerequisites"], [])
        self.assertEqual(units["bin/nanoc_c"]["make_prerequisites"], ["obj/main.o"])
        actions = inventory.recipe_actions("bin/nanoc_c", units["bin/nanoc_c"]["recipe"])
        self.assertEqual([a["output"] for a in actions], ["bin/nanoc_c", "bin/nanoc_c"])
        self.assertEqual([a["kind"] for a in actions], ["link", "link"])
        self.assertEqual(
            units[".bootstrap1.built"]["recipe"],
            ["python3 scripts/bootstrap_nanoisa.py stage1 --timeout 1800"],
        )

    def test_archive_members_belong_to_the_public_archive(self):
        target = "lib/libnano_file_runtime.a"
        recipe = [
            'ar rcs "$file_archive_dir/runtime.a" obj/file.o obj/host.o; \\',
            'mv "$file_archive_dir/runtime.a" "lib/libnano_file_runtime.a"',
        ]
        (action,) = inventory.recipe_actions(target, recipe)
        self.assertEqual(action["kind"], "archive")
        self.assertEqual(action["output"], target)
        self.assertEqual(action["members"], ["obj/file.o", "obj/host.o"])
        with self.assertRaisesRegex(ValueError, "staged archive"):
            inventory.recipe_actions(target, recipe[:1])
        with self.assertRaisesRegex(ValueError, "staged archive"):
            inventory.recipe_actions(target, [recipe[0], 'mv "$other_archive/runtime.a" ' + target])

    def test_multiline_compiler_arguments_keep_quoted_paths(self):
        (action,) = inventory.recipe_actions(
            "bin/tool", ["clang -Isrc \\", '"tools/my tool.c" \\', "-o bin/tool"]
        )
        self.assertEqual(action["argv"], ["clang", "-Isrc", "tools/my tool.c", "-o", "bin/tool"])

    def test_unowned_archive_member_refuses_inventory(self):
        trace = [f"Makefile.gnu:1: target '{target}' does not exist"
                 for target in sorted(inventory.STAGES | {"build", "bootstrap"})]
        trace.extend(["Makefile.gnu:2: target 'obj/main.o' does not exist",
                      "cc -c src/main.c -o obj/main.o"])
        for target in sorted(inventory.RUNTIMES):
            trace.extend([f"Makefile.gnu:3: target '{target}' does not exist",
                          'ar rcs "$tmp/runtime.a" obj/main.o obj/missing.o; \\',
                          f'mv "$tmp/runtime.a" {target}'])
        with (patch.object(inventory, "run", return_value="\n".join(trace)),
              patch.object(inventory, "header_inputs", return_value={}),
              self.assertRaisesRegex(ValueError, r"missing\.o")):
            inventory.inventory(Path.cwd(), "make")

    @unittest.skipUnless(shutil.which("cc"), "I require a host C compiler for the header scan.")
    def test_header_scan_uses_include_flags_and_keeps_prior_depfile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "include dir").mkdir()
            (root / "include dir" / "local header.h").touch()
            (root / "unit.c").write_text(
                '#include <stddef.h>\n#include "local header.h"\n#include "generated.h"\n'
            )
            (root / "unit.d").write_text("prior dependency output")
            result = inventory.header_inputs(
                root, ["cc", "-I", "include dir", "-MMD", "-MF", "unit.d", "-c", "unit.c",
                       "-o", "unit.o"]
            )
            self.assertIn("include dir/local header.h", result["observed"])
            self.assertTrue(any(Path(path).name == "stddef.h" for path in result["observed"]))
            self.assertEqual(result["unresolved"], ["generated.h"])
            self.assertEqual((root / "unit.d").read_text(), "prior dependency output")
            self.assertFalse((root / "unit.o").exists())


if __name__ == "__main__":
    unittest.main()
