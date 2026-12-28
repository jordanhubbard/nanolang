"""I check which products qualify as evidence in my archived replay."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from scripts.qualify_collection_corpus import (
    advanced_product, BOOTSTRAP_PRODUCTS, boundary_refusals, PRIVATE_RECORD,
    report_exceptions, valid_report_counts, verified_boundary_refusal, verified_resource_cli,
    verify_bootstrap,
)


class BootstrapProductTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.directory = root / 'bin'
        self.directory.mkdir()
        sources = {
            'Makefile.gnu': b'build inputs',
            'scripts/bootstrap_nanoisa.py': b'bootstrap',
            'tests/bootstrap_native_guard.py': b'guard',
            'src_nano/compiler/sample.nano': b'compiler input',
        }
        for name, data in sources.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.compiler_source = root / 'src_nano/compiler/sample.nano'
        self.deadlines = {'stage_timeout_seconds': 5400, 'shadow_timeout_seconds': 120}
        self.receipt = dict(self.deadlines, phase='stage2', raw_stage1_stage2_equal=True,
                            sources={name: sha256(data).hexdigest() for name, data in sources.items()},
                            artifacts={}, tools={}, steps=[
                                {'label': 'stage2-hello-execute', 'exit_code': 0},
                                {'label': 'seed-final-verify', 'exit_code': 0},
                                {'label': 'stage1-final-verify', 'exit_code': 0},
                                {'label': 'stage2-final-verify', 'exit_code': 0},
                            ])
        for name in BOOTSTRAP_PRODUCTS:
            data = b'raw stage' if name in ('nanoc_stage1.nvm', 'nanoc_stage2.nvm') else name.encode()
            (self.directory / name).write_bytes(data)
            self.receipt['artifacts'][name] = sha256(data).hexdigest()
        tools = ['nano_virt', 'nano_vm', 'nanoisa', 'nvm2c', 'nano_aot_runtime.o']
        if sys.platform.startswith('linux'):
            tools.append('nano_as_capture.so')
        for name in tools:
            data = name.encode()
            (self.directory / name).write_bytes(data)
            self.receipt['tools'][name] = sha256(data).hexdigest()

    def verify(self):
        (self.directory / 'nanoc_bootstrap.json').write_text(json.dumps(self.receipt))
        verify_bootstrap(self.directory, self.deadlines)

    def test_requires_the_receipt_products(self):
        self.verify()
        for name in BOOTSTRAP_PRODUCTS:
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(b'replaced')
                with self.assertRaisesRegex(ValueError, 'recorded bootstrap digest'):
                    self.verify()
                path.unlink()
                with self.assertRaisesRegex(ValueError, 'recorded bootstrap product'):
                    self.verify()
                path.write_bytes(original)

    def test_rejects_unequal_stages_even_if_the_receipt_claims_equality(self):
        data = b'different raw stage'
        (self.directory / 'nanoc_stage2.nvm').write_bytes(data)
        self.receipt['artifacts']['nanoc_stage2.nvm'] = sha256(data).hexdigest()
        with self.assertRaisesRegex(ValueError, 'Stage 1 and Stage 2 products to match'):
            self.verify()

    def test_requires_the_original_deadlines(self):
        self.receipt['shadow_timeout_seconds'] = 30
        with self.assertRaisesRegex(ValueError, 'archived deadlines'):
            self.verify()

    def test_rejects_stale_receipt_when_compiler_source_inputs_change(self):
        self.verify()
        original = self.compiler_source.read_bytes()
        self.compiler_source.write_bytes(b'edited compiler input')
        with self.assertRaisesRegex(ValueError, 'recorded bootstrap source inputs'):
            self.verify()

        self.compiler_source.unlink()
        with self.assertRaisesRegex(ValueError, 'recorded bootstrap source inputs'):
            self.verify()
        self.compiler_source.write_bytes(original)

        added = self.compiler_source.with_name('added.nano')
        added.write_bytes(b'added compiler input')
        with self.assertRaisesRegex(ValueError, 'recorded bootstrap source inputs'):
            self.verify()
        added.unlink()
        self.verify()

    def test_requires_all_final_verifications(self):
        completed = self.receipt['steps']
        for index in range(1, len(completed)):
            label = completed[index]['label']
            with self.subTest(label=label, outcome='missing'):
                self.receipt['steps'] = completed[:index] + completed[index + 1:]
                with self.assertRaisesRegex(ValueError, 'successful final NanoVM verification'):
                    self.verify()
            with self.subTest(label=label, outcome='failed'):
                self.receipt['steps'] = completed.copy()
                self.receipt['steps'][index] = {'label': label, 'exit_code': 1}
                with self.assertRaisesRegex(ValueError, 'successful final NanoVM verification'):
                    self.verify()

    def test_rejects_replaced_bootstrap_tools(self):
        self.verify()
        for name in self.receipt['tools']:
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(b'replaced')
                with self.assertRaisesRegex(ValueError, 'recorded bootstrap tools'):
                    self.verify()
                path.write_bytes(original)


class ArchivedBoundaryRefusalTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def refusal(self, category, name, log, *, status='1', message='compilation failed: type check'):
        stem = self.directory / f'{category}_{name}.nano'
        case = ET.Element('testcase', name=name, classname=f'nanolang.{category}.{name}')
        ET.SubElement(case, 'failure', message=message)
        Path(f'{stem}.compile.log').write_text(log)
        return stem, case, [f'{category}\t{name}.nano\t{status}']

    def verify_refusal(self, case, compile_status):
        return verified_boundary_refusal(case, self.directory, compile_status)

    def test_accepts_clean_refusal(self):
        for category, name, log in self.diagnostics():
            with self.subTest(name=name):
                _, case, compile_status = self.refusal(category, name, log)
                self.assertTrue(self.verify_refusal(case, compile_status))

    def diagnostics(self):
        name = 'test_std_modules_env_process_fs_binary'
        heading = f'-- E037 UNSAFE EXTERN CALL --- tests/{name}.nano\n'
        log = ''.join(heading + "I require an unsafe block or unsafe module for the call to "
                      f"extern function '{callee}'.\n" for callee in ('file_write', 'path_join') * 2)
        return (
            ('app', name, log),
            ('app', PRIVATE_RECORD, "E009 PRIVATE ACCESS: I cannot name private record 'Vec.Vector2D'.\n"),
        )

    def test_rejects_other_diagnostics_and_failures(self):
        for category, name, log in self.diagnostics():
            wrong_target = log.replace('Vec.Vector2D', 'Vec.Other').replace('path_join', 'file_write')
            wrong_code = log.replace('E009', 'E001').replace('E037', 'E001')
            extra_error = log + 'E009 PRIVATE ACCESS: I cannot name a different record.\n'
            for invalid in ('', wrong_target, wrong_code, extra_error):
                with self.subTest(name=name, log=invalid):
                    _, case, compile_status = self.refusal(category, name, invalid)
                    self.assertFalse(self.verify_refusal(case, compile_status))
            for status, message in (('142', 'compilation failed: timeout'), ('1', 'runtime failure: assertion')):
                with self.subTest(name=name, status=status, message=message):
                    _, case, compile_status = self.refusal(category, name, log, status=status, message=message)
                    self.assertFalse(self.verify_refusal(case, compile_status))
        category, name, log = self.diagnostics()[0]
        _, case, compile_status = self.refusal(category, name, log.replace('tests/', 'other/'))
        self.assertFalse(self.verify_refusal(case, compile_status))

    def test_rejects_artifacts_at_output_paths(self):
        for category, name, log in self.diagnostics():
            stem, case, compile_status = self.refusal(category, name, log)
            for suffix in ('.out', '.out.nvm', '.run.log'):
                path = Path(f'{stem}{suffix}')
                with self.subTest(name=name, suffix=suffix):
                    path.touch()
                    self.assertFalse(self.verify_refusal(case, compile_status))
                    path.unlink()
                    path.symlink_to(self.directory / 'missing-target')
                    self.assertFalse(self.verify_refusal(case, compile_status))
                    path.unlink()

    def test_applies_only_record_refusal_to_fresh_stages(self):
        for route in ('stage1', 'stage2'):
            self.assertEqual(boundary_refusals(route), {PRIVATE_RECORD})
        for route in ('seed-native', 'seed-vm'):
            self.assertEqual(len(boundary_refusals(route)), 11)
            self.assertIn(PRIVATE_RECORD, boundary_refusals(route))


class AdvancedProductTests(unittest.TestCase):
    def test_requires_a_nonempty_regular_product_for_the_selected_backend(self):
        source = b'original fixture'
        product = b'executed product'
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'other-product'
            target.write_bytes(product)
            for backend, suffix in (('c', '.out'), ('vm', '.out.nvm')):
                with self.subTest(backend=backend):
                    path = root / f'app_test_hashmap_set_advanced.nano{suffix}'
                    self.assertIsNone(advanced_product(root, backend, source))
                    path.symlink_to(target)
                    self.assertIsNone(advanced_product(root, backend, source))
                    path.unlink()
                    path.touch()
                    self.assertIsNone(advanced_product(root, backend, source))
                    path.write_bytes(product)
                    self.assertEqual(advanced_product(root, backend, source), {
                        'path': path.name,
                        'sha256': sha256(product).hexdigest(),
                        'source_sha256': sha256(source).hexdigest(),
                    })


class ReportIntegrityTests(unittest.TestCase):
    def test_exceptions_keep_unmatched_failures_errors_and_skips_in_report_order(self):
        root = ET.fromstring(
            '<testsuite>'
            '<testcase classname="unit" name="matched"><failure/></testcase>'
            '<testcase classname="app" name="wrong_refusal"><failure/></testcase>'
            '<testcase classname="lang" name="skipped"><skipped/></testcase>'
            '<testcase classname="app" name="passed"/>'
            '<testcase classname="app" name="deadline"><error/></testcase>'
            '<testcase classname="unit" name="not_run"><skipped/></testcase>'
            '</testsuite>'
        )
        self.assertEqual(report_exceptions(root, {'matched'}), {
            'unexpected_failures': [
                {'classname': 'app', 'name': 'wrong_refusal'},
                {'classname': 'app', 'name': 'deadline'},
            ],
            'skipped_cases': [
                {'classname': 'lang', 'name': 'skipped'},
                {'classname': 'unit', 'name': 'not_run'},
            ],
        })

    def test_rejects_wrong_counts_even_with_all_case_nodes(self):
        root = ET.fromstring(
            '<testsuites tests="2" failures="1" skipped="0">'
            '<testsuite tests="2" failures="1" skipped="0">'
            '<testcase/><testcase><failure/></testcase>'
            '</testsuite></testsuites>'
        )
        cases = list(root.iter('testcase'))
        self.assertTrue(valid_report_counts(root, cases))
        for node, key in ((root, 'tests'), (root[0], 'failures'), (root, 'skipped')):
            count = node.get(key)
            node.set(key, '99')
            self.assertFalse(valid_report_counts(root, cases))
            node.set(key, count)

    def test_requires_all_cli_statuses_and_the_case_local_exact_diagnostic(self):
        outcomes = [
            ('invalid_arity', 2, ''),
            ('accepted_source', 0, ''),
            ('ownership_refusal', 1, 'I cannot verify ownership: resource remains live at scope exit: owned\n'),
            ('extra_argument', 2, ''),
        ]

        def content(rows):
            return ''.join(json.dumps(dict(case=name, argv=['checker'])) + '\n' + diagnostic + '\n'
                           + json.dumps(dict(case=name, returncode=status, expected=status,
                                             timed_out=False, accepted=True)) + '\n'
                           for name, status, diagnostic in rows)

        with TemporaryDirectory() as directory:
            log = Path(directory) / 'checker.log'
            self.assertFalse(verified_resource_cli(log))
            log.write_text(content(outcomes))
            self.assertTrue(verified_resource_cli(log))
            for invalid in (outcomes[:-1], [*outcomes[:2], ('ownership_refusal', 1, 'ownership\n'), outcomes[3]],
                            [*outcomes[:2], ('ownership_refusal', 0, outcomes[2][2]), outcomes[3]]):
                log.write_text(content(invalid))
                self.assertFalse(verified_resource_cli(log))


if __name__ == '__main__':
    unittest.main()
