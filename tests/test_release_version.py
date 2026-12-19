"""I keep my public C version and release metadata in agreement."""
import json
import os
from pathlib import Path
import shlex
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

    def test_future_release_updates_both_outputs(self):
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
