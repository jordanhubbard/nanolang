"""I require an archived extern refusal to leave no product or execution log."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from scripts.qualify_collection_corpus import verified_extern_refusal


class ArchivedExternRefusalTests(unittest.TestCase):
    def setUp(self):
        name = 'nl_functions_nanoamp_default_args'
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.stem = self.directory / f'nl_{name}.nano'
        self.case = ET.Element('testcase', name=name)
        ET.SubElement(self.case, 'failure', message='compilation failed: type check')
        self.compile_status = [f'nl\t{name}.nano\t1']
        Path(f'{self.stem}.compile.log').write_text(
            (f'-- E037 UNSAFE EXTERN CALL --- tests/{name}.nano\n'
             "I require an unsafe block or unsafe module for the call to extern function "
             "'nl_fs_list_files_ci'.\n") * 4
        )

    def test_accepts_clean_refusal(self):
        self.assertTrue(verified_extern_refusal(self.case, self.directory, self.compile_status))

    def test_rejects_artifacts_at_output_paths(self):
        for suffix in ('.out', '.out.nvm', '.run.log'):
            path = Path(f'{self.stem}{suffix}')
            for kind in ('regular file', 'dangling symlink'):
                with self.subTest(suffix=suffix, kind=kind):
                    if kind == 'regular file':
                        path.touch()
                    else:
                        path.symlink_to(self.directory / 'missing-target')
                    try:
                        self.assertFalse(
                            verified_extern_refusal(self.case, self.directory, self.compile_status)
                        )
                    finally:
                        path.unlink()


if __name__ == '__main__':
    unittest.main()
