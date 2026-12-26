"""I check the inputs and publication owners in my native planning inventory."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import litai_native_inventory as inventory


class NativeInventoryTests(unittest.TestCase):
    def test_trace_explanations_are_not_prerequisites(self):
        units = inventory.parse_trace(
            "Makefile.gnu:1: update target 'obj' due to: target does not exist\n"
            "mkdir -p obj\n"
            "Makefile.gnu:2: update target 'prepare' due to: target is .PHONY\n"
            "echo prepare\n"
            "Makefile.gnu:3: update target 'build' due to: prepare target\n"
            "echo build\n"
        )
        self.assertEqual(units["obj"], {"make_prerequisites": [], "recipe": ["mkdir -p obj"]})
        self.assertEqual(units["prepare"], {"make_prerequisites": [], "recipe": ["echo prepare"]})
        self.assertEqual(units["build"]["make_prerequisites"], ["prepare", "target"])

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

    def test_parent_database_recovers_prerequisites_hidden_by_make_44_trace(self):
        report = (
            "Makefile.gnu:1: update target 'build' due to: target is .PHONY\n"
            "  make child\n"
            "# Make data base, printed on today\n"
            "# Files\n"
            "build: wrong\n"
            "# files hash-table stats:\n"
            "# Finished Make data base on today\n"
            "echo done\n"
            "# Make data base, printed on today\n"
            "# Files\n"
            "build: .SHELLSTATUS := 0\n"
            "build: compiler lib | obj bin\n"
            "# files hash-table stats:\n"
            "# Finished Make data base on today\n"
        )
        self.assertEqual(inventory.parse_make_plan(report)["build"], {
            "recipe": ["make child", "echo done"],
            "make_prerequisites": [],
            "make_rule_prerequisites": ["compiler", "lib"],
            "make_order_only_prerequisites": ["obj", "bin"],
        })
        with self.assertRaisesRegex(ValueError, "did not find GNU Make file rules for build"):
            inventory.parse_make_plan(report.replace("build: compiler lib | obj bin\n", ""))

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
              patch.object(inventory, "parse_make_plan", side_effect=inventory.parse_trace),
              patch.object(inventory, "header_inputs", return_value={}),
              self.assertRaisesRegex(ValueError, r"missing\.o")):
            inventory.inventory(Path.cwd(), "make")

    def test_bootstrap_observation_checks_recorded_log_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "bin").mkdir()
            work = root / "obj/bootstrap-nanoisa/run-test"
            work.mkdir(parents=True)
            log = work / "final.log"
            log.write_bytes(b"verified\n")
            step = {"label": "stage2-final-verify", "exit_code": 0, "log": str(log),
                    "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
            receipt = root / "bin/nanoc_bootstrap.json"
            record = {"root": str(root), "phase": "stage2", "work": str(work), "artifacts": {},
                      "stage_timeout_seconds": 1800, "shadow_timeout_seconds": 30,
                      "steps": [step]}
            receipt.write_text(json.dumps(record))
            with patch.object(inventory, "verify_bootstrap") as verify:
                report = inventory.bootstrap_observation(root)
                verify.assert_called_once_with(root / "bin", {"stage_timeout_seconds": 1800,
                                                              "shadow_timeout_seconds": 30})
                self.assertEqual(report["steps"], [step])
                log.write_bytes(b"changed\n")
                with self.assertRaisesRegex(ValueError, "recorded bootstrap log bytes"):
                    inventory.bootstrap_observation(root)
            receipt.write_text(json.dumps({**record, "phase": "stage1"}))
            with self.assertRaisesRegex(ValueError, "both bootstrap generations"):
                inventory.bootstrap_observation(root)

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

    @unittest.skipUnless(shutil.which("cc"), "I require a host C compiler for the header scan.")
    def test_compile_and_link_scan_combines_rules_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tool").write_text("prior binary")
            (root / "main.c").write_text('#include "main header.h"\n')
            (root / "main header.h").touch()
            (root / "part.c").write_text('#include "generated.h"\n')
            result = inventory.header_inputs(
                root, ["cc", "-Werror", "-shared", "-rdynamic", "main.c", "part.c",
                       "-l", "missing", "-lm", "-o", "tool"]
            )
            self.assertTrue({"main.c", "main header.h", "part.c"} <= set(result["observed"]))
            self.assertEqual(result["unresolved"], ["generated.h"])
            self.assertEqual((root / "tool").read_text(), "prior binary")

    @unittest.skipUnless(sys.platform.startswith("linux"), "I use the Linux build graph here.")
    def test_real_make_build_and_bootstrap_inventory(self):
        root = inventory.ROOT
        report = inventory.inventory(root, "make")
        groups = report["recipe_groups"]
        self.assertEqual(groups["build"]["make_rule_prerequisites"],
                         ["schema", "modules-index", ".stage3.built", "bin/nano", "bin/nano-resolver"])
        self.assertEqual(groups["bootstrap"]["make_rule_prerequisites"], [".bootstrap3.built"])
        self.assertIn("bin/nanoc_c", groups[".bootstrap0.built"]["make_rule_prerequisites"])
        for name, group in groups.items():
            with self.subTest(target=name):
                words = group["make_prerequisites"]
                self.assertNotIn(" ".join(words), {"target does not exist", "target is .PHONY"})
                for action in group["actions"]:
                    if action["kind"] != "archive":
                        sources = {arg for arg in action["argv"][1:]
                                   if arg.endswith(".c") and not arg.startswith("-")}
                        if sources:
                            self.assertTrue(sources <= set(action["header_scan"]["observed"]))
        for target, (source_count, header) in {
            "bin/generate_module_index": (6, "src/runtime/directory_walk.h"),
            "bin/nano_as_capture.so": (1, "src/runtime/assembler_capture.h"),
            "bin/nano-resolver": (3, "src/nsi_socket.h"),
        }.items():
            with self.subTest(target=target):
                (action,) = groups[target]["actions"]
                self.assertEqual(action["kind"], "link")
                c_inputs = {arg for arg in action["argv"][1:] if arg.endswith(".c")}
                self.assertEqual(len(c_inputs), source_count)
                self.assertTrue(c_inputs <= set(groups[target]["make_rule_prerequisites"]))
                observed = {(root / path).resolve() for path in action["header_scan"]["observed"]}
                self.assertIn(root / header, observed)
                self.assertEqual(report["native_output_owners"][target], target)
        for target in inventory.RUNTIMES | {"lib/libnano_compiler_inputs.a"}:
            with self.subTest(archive=target):
                (action,) = groups[target]["actions"]
                self.assertEqual(action["kind"], "archive")
                self.assertEqual(report["native_output_owners"][target], target)
                self.assertTrue(action["members"])
                self.assertTrue(set(action["members"]) <= report["native_output_owners"].keys())
        self.assertTrue(inventory.STAGES <= groups.keys())


if __name__ == "__main__":
    unittest.main()
