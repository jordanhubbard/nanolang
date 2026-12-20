"""I keep my public C version and release metadata in agreement."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReleaseVersion(unittest.TestCase):
    def compile_header_version(self, header, directory):
        source = directory / "version.c"
        source.write_text('''#include <stdio.h>
#include "version.h"
int main(void) {
    printf("%s\\n%d.%d.%d%s\\n", NANOLANG_VERSION,
           NANOLANG_VERSION_MAJOR, NANOLANG_VERSION_MINOR,
           NANOLANG_VERSION_PATCH, NANOLANG_VERSION_SUFFIX);
    return 0;
}
''')
        binary = directory / "version"
        subprocess.run(shlex.split(os.environ.get("CC", "cc")) +
                       ["-I", str(header.parent), str(source), "-o", str(binary)],
                       check=True, capture_output=True)
        return subprocess.check_output([str(binary)], text=True).splitlines()

    def test_future_release_updates_header_package_and_mirror(self):
        for version in ("12.34.56", "12.34.56-rc.1"):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                package = directory / "package.json"
                header = directory / "version.h"
                mirror = directory / "litai" / "literate.project.json"
                mirror.parent.mkdir(parents=True)
                mirror.write_text(json.dumps({"project_id": "nanolang", "version": "0.0.0"}, indent=2) + "\n")
                subprocess.run(["python3", str(ROOT / "scripts/generate_root_package_json.py"),
                                version, "--output", str(package),
                                "--version-header", str(header),
                                "--litai-pin", str(ROOT / "tools/litai/pin.json"),
                                "--root", str(directory)], check=True)
                self.assertEqual(json.loads(package.read_text())["version"], version)
                self.assertEqual(self.compile_header_version(header, directory), [version, version])
                self.assertEqual(json.loads(mirror.read_text())["version"], version)
                before = (package.read_bytes(), header.read_bytes(), mirror.read_bytes())
                result = subprocess.run(["python3", str(ROOT / "scripts/generate_root_package_json.py"),
                                         "invalid", "--output", str(package),
                                         "--version-header", str(header),
                                         "--litai-pin", str(ROOT / "tools/litai/pin.json"),
                                         "--root", str(directory)], capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual((package.read_bytes(), header.read_bytes(), mirror.read_bytes()), before)

    def test_release_stages_every_pinned_mirror_and_refuses_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for filename in ("scripts/generate_root_package_json.py", "scripts/litai_sdlc.py",
                             "tools/litai/pin.json", "vscode/package.json", "CHANGELOG.md",
                             "src/version.h", "package.json", "litai/docs/authority.md",
                             "litai/literate.project.json"):
                target = directory / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / filename, target)

            mirror_path = "litai/other [metadata].json"
            mirror = directory / mirror_path
            mirror.write_text('{"version": "old", "nested": {"release/version": "old"}}\n')
            pin_path = directory / "tools/litai/pin.json"
            pin = json.loads(pin_path.read_text())
            pin["version_authority"]["mirrors"].extend([
                {"path": mirror_path, "json_pointer": "/version"},
                {"path": mirror_path, "json_pointer": "/nested/release~1version"},
                {"path": "package.json", "json_pointer": "/version"},
            ])
            pin_path.write_text(json.dumps(pin))
            subprocess.run(["git", "init", "--quiet"], cwd=directory, check=True)
            subprocess.run(["python3", "scripts/generate_root_package_json.py", "12.34.56",
                            "--version-header", "src/version.h", "--litai-pin", "tools/litai/pin.json"],
                           cwd=directory, check=True)
            subprocess.run(["bash", "-c", 'source "$1"; stage_release_metadata 12.34.56',
                            "_", str(ROOT / "scripts/release.sh")], cwd=directory, check=True)
            staged = subprocess.check_output(["git", "diff", "--cached", "--name-only", "-z"],
                                             cwd=directory, text=True).split("\0")[:-1]
            self.assertEqual(set(staged), {
                "CHANGELOG.md", "package.json", "src/version.h", "litai/docs/authority.md",
                "litai/literate.project.json", mirror_path,
            })
            staged_mirror = subprocess.check_output(["git", "show", f":{mirror_path}"], cwd=directory)
            self.assertEqual(json.loads(staged_mirror), {
                "version": "12.34.56", "nested": {"release/version": "12.34.56"},
            })

            verify = ["python3", "scripts/litai_sdlc.py", "check-release-version"]
            subprocess.run(verify + ["12.34.56"], cwd=directory, check=True)
            stale = subprocess.run(verify + ["12.34.57"], cwd=directory, capture_output=True, text=True)
            self.assertEqual(stale.returncode, 1)
            self.assertIn("I require version 12.34.57", stale.stderr)
            for drift in ("12.34.55", None):
                with self.subTest(drift=drift):
                    mirror.write_text(json.dumps({"version": "12.34.56", "nested": {"release/version": drift}}))
                    result = subprocess.run(verify + ["12.34.56", "--print-mirror-paths"],
                                            cwd=directory, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(f"{mirror_path}#/nested/release~1version is {drift!r}", result.stderr)

    def test_current_header_and_compiler_match_release(self):
        version = json.loads((ROOT / "package.json").read_text())["version"]
        litai_project = json.loads((ROOT / "litai" / "literate.project.json").read_text())
        self.assertEqual(litai_project["version"], version)
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(self.compile_header_version(ROOT / "src/version.h", Path(temp)),
                             [version, version])
        result = subprocess.run([str(ROOT / "bin/nanoc_c"), "--version"],
                                check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.splitlines()[0], "nanoc " + version)

    def test_current_candidate_version_is_named_consistently(self):
        version = json.loads((ROOT / "package.json").read_text())["version"]
        release_documents = (
            ROOT / "CHANGELOG.md",
            ROOT / "README.md",
            ROOT / "docs" / "NANOISA_ONLY.md",
            ROOT / "docs" / "RELEASE_5.0.md",
            ROOT / "docs" / "ROADMAP.md",
            ROOT / "docs" / "presentation" / "README.md",
        )
        for document in release_documents:
            with self.subTest(document=document.relative_to(ROOT)):
                self.assertIn("v" + version, document.read_text())

        stale_candidate = "v5.0.1"
        for document in release_documents:
            # The roadmap and the changelog record history, so they may name an
            # earlier candidate: a release's changelog entry is generated from
            # commit subjects such as "prepare v5.0.1 release (#362)".
            if document.name in ("ROADMAP.md", "CHANGELOG.md"):
                continue
            with self.subTest(stale=document.relative_to(ROOT)):
                self.assertNotIn(stale_candidate, document.read_text())


if __name__ == "__main__":
    unittest.main()
