#!/usr/bin/env python3
"""I test admission refusals without executing any archived product."""
import copy
import io
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('receipt', ROOT/'verify.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


class ReaderAdmissionTests(unittest.TestCase):
    content = b'int example(void) { return 42; }\n'

    def tree(self, name, content=None, mode='100644'):
        content = self.content if content is None else content
        identity = subprocess.check_output(['git', 'hash-object', '--stdin'], input=content).decode().strip()
        return {name: (mode, 'blob', identity)}

    def test_regular_source_matches_independent_git_hash(self):
        v.source_text('src/example.c', self.content, self.tree('src/example.c'))

    def test_changed_source_is_refused(self):
        with self.assertRaises(AssertionError):
            v.source_text('src/example.c', self.content+b' ', self.tree('src/example.c'))

    def test_symlink_source_is_refused(self):
        with self.assertRaises(AssertionError):
            v.source_text('src/example.c', self.content, self.tree('src/example.c', mode='120000'))

    def test_execution_and_generated_paths_are_refused(self):
        for name in ('bin/example.c', 'obj/example.c', 'modules/.build/example.c', 'modules/index.json'):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                v.source_text(name, self.content, self.tree(name))

    def test_binary_source_is_refused_even_when_git_hash_matches(self):
        content = b'\x7fELF\x00binary'
        with self.assertRaises(AssertionError):
            v.source_text('src/example.c', content, self.tree('src/example.c', content))

    def test_git_quoted_paths_are_decoded(self):
        record = b'100644 blob '+b'1'*40+b'\t"src/with\\tspace.c"\n'
        self.assertIn('src/with\tspace.c', v.tree_entries(record))

    def test_optimized_python_refuses_before_manifest_access(self):
        for flags, env in ((['-O'], os.environ.copy()), ([], dict(os.environ, PYTHONOPTIMIZE='1'))):
            with self.subTest(flags=flags):
                result = subprocess.run([sys.executable, *flags, str(ROOT/'verify.py'),
                                         '--manifest', str(ROOT/'nonexistent-manifest')],
                                        env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('optimized Python is refused', result.stderr)
                self.assertNotIn('FileNotFoundError', result.stderr)

    def test_truncated_native_images_are_refused(self):
        for platform, magic in (('linux', b'\x7fELF\x02\x01'), ('darwin', b'\xcf\xfa\xed\xfe')):
            with self.subTest(platform=platform), self.assertRaises(AssertionError):
                v.image(magic, platform, 'executable')

    def test_cache_reader_refuses_failed_or_reordered_terminal_reports(self):
        counts = (42, 57, 4, 132, 20, 16, 13, 3)
        skips = (0, 9, 0, 24, 1, 0, 0, 0)
        summaries = [f'Ran {count} tests in 1.0s\n\n' for count in counts]
        statuses = ['OK' + (f' (skipped={skip})' if skip else '') + '\n' for skip in skips]
        valid = ''.join(summary + status for summary, status in zip(summaries, statuses))
        def archive(cache):
            class Logs:
                def log(self, name):
                    return cache if name == 'cache-workers.log' else 'Ran 6 tests in 1.0s\n\nOK\n'
            return Logs()
        self.assertEqual(v.check_cache(archive(valid), 'linux')['cache_executed'], 250)
        for corrupt in (valid + 'FAILED (errors=1)\n', ''.join(summaries + statuses)):
            with self.subTest(corrupt=corrupt), self.assertRaises(AssertionError):
                v.check_cache(archive(corrupt), 'linux')

    def test_unittest_reports_keep_summary_and_status_together(self):
        text = 'Ran 42 tests in 1.25s\n\nOK\nRan 57 tests in 2.5s\n\nOK (skipped=9)\n'
        self.assertEqual(v.unittest_results(text), [(42, '1.25', 0), (57, '2.5', 9)])

    def test_unmatched_failed_or_interleaved_statuses_are_refused(self):
        for text in ('OK\nRan 42 tests in 1.25s\n',
                     'Ran 42 tests in 1.25s\n\nFAILED (failures=1)\nOK\n',
                     'Ran 42 tests in 1.25s\nRan 57 tests in 2.5s\nOK\nOK\n',
                     'Ran 42 tests in 1.25s\nignored failure\nOK\n',
                     'Ran 42 tests in 1.25s\nOK\nFAILED (errors=1)\n'):
            with self.subTest(text=text), self.assertRaises(AssertionError):
                v.unittest_results(text)

    def test_missing_tool_artifact_or_host_cannot_shrink_bootstrap_selection(self):
        hosts = ('compiler_support', 'nanoisa', 'std', 'file_source_inputs', 'file_source_catalog', 'file_product')
        for platform in ('linux', 'darwin'):
            suffix = '.so' if platform == 'linux' else '.dylib'
            tools = ['nano_virt', 'nano_vm', 'nanoisa', 'nvm2c', 'nano_aot_runtime.o']
            if platform == 'linux':
                tools.append('nano_as_capture.so')
            boot = dict(tools=dict.fromkeys(tools, 'digest'),
                        artifacts=dict.fromkeys(['nanoc_seed.nvm', 'nanoc_stage1.nvm', 'nanoc_stage2.nvm', 'nanoc_stage1', 'nanoc_stage2'], 'digest'),
                        hosts={f'/root/modules/{name}/.build/.nano-gen-fixture/lib{name}{suffix}': 'digest' for name in hosts})
            v.check_bootstrap_selections(boot, platform)
            for family in ('tools', 'artifacts', 'hosts'):
                changed = copy.deepcopy(boot)
                changed[family].pop(next(iter(changed[family])))
                with self.subTest(platform=platform, family=family), self.assertRaises(AssertionError):
                    v.check_bootstrap_selections(changed, platform)

    def test_complete_producer_image_selection_is_required(self):
        names = ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa', 'nano_aot_runtime.o']
        for platform in ('linux', 'darwin'):
            before = dict.fromkeys(names + (['nano_as_capture.so'] if platform == 'linux' else []), 'digest')
            v.check_images_selection(before, platform, platform == 'linux')
            for name in before:
                changed = dict(before)
                changed.pop(name)
                with self.subTest(platform=platform, name=name), self.assertRaises(AssertionError):
                    v.check_images_selection(changed, platform, platform == 'linux')

    def test_source_selection_follows_the_recorded_product_tree(self):
        tree = {'src/example.c': ('100644', 'blob', '1' * 40),
                'src_nano/example.nano': ('100644', 'blob', '2' * 40),
                'modules/.build/generated.c': ('100644', 'blob', '3' * 40)}
        names = {'Makefile.gnu', 'scripts/bootstrap_nanoisa.py', 'tests/bootstrap_native_guard.py',
                 'modules/index.json', 'src/example.c', 'src_nano/example.nano'}
        v.check_source_selection(names, tree)
        for changed in (names - {'src/example.c'}, names | {'src/unknown.c'},
                        names | {'modules/.build/generated.c'}):
            with self.subTest(changed=changed), self.assertRaises(AssertionError):
                v.check_source_selection(changed, tree)

    def test_tree_hash_matches_the_actual_pinned_product(self):
        raw = subprocess.check_output(['git', 'ls-tree', '--full-tree', '-r', v.PRODUCT], cwd=ROOT)
        expected = subprocess.check_output(['git', 'rev-parse', v.PRODUCT + '^{tree}'], cwd=ROOT).decode().strip()
        tree = v.tree_entries(raw)
        self.assertEqual(v.git_tree_id(tree), expected)
        changed = dict(tree)
        name = next(iter(changed))
        mode, kind, _ = changed[name]
        changed[name] = mode, kind, '0' * 40
        self.assertNotEqual(v.git_tree_id(changed), expected)

    def test_empty_executable_mode_source_matches_git_blob(self):
        v.source_text('src/empty.c', b'', self.tree('src/empty.c', content=b'', mode='100755'))

    def test_structural_native_image_profiles_accept_minimal_fixtures(self):
        elf = bytearray(256)
        elf[:16] = b'\x7fELF\x02\x01\x01' + b'\0' * 9
        struct.pack_into('<HHIQQQIHHHHHH', elf, 16,
                         2, 62, 1, 0x400080, 64, 0, 0, 64, 56, 1, 0, 0, 0)
        struct.pack_into('<IIQQQQQQ', elf, 64, 1, 5, 0, 0x400000, 0x400000, 256, 256, 4096)
        v.image(elf, 'linux', 'executable')
        macho = bytearray(256)
        struct.pack_into('<IiiIIIII', macho, 0, 0xfeedfacf, 0x100000c, 0, 2, 2, 96, 0, 0)
        struct.pack_into('<II16sQQQQiiII', macho, 32,
                         0x19, 72, b'__TEXT', 0x100000000, 256, 0, 256, 7, 5, 0, 0)
        struct.pack_into('<IIQQ', macho, 104, 0x80000028, 24, 128, 0)
        v.image(macho, 'darwin', 'executable')
        for platform, content in [('linux', elf), ('darwin', macho)]:
            with self.subTest(platform=platform), self.assertRaises(AssertionError):
                v.image(content, platform, 'host')

    def test_complete_zip_member_hashes_are_required(self):
        prefix = 'nanolang/nanolang/.test_output/c-repair-original-gates/'
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as z:
            z.writestr(prefix + 'revision.txt', v.PRODUCT)
            z.writestr(prefix + 'source-tree.txt', b'tree fixture')
        raw = stream.getvalue()
        with tempfile.TemporaryDirectory(prefix='reader-zip-') as directory, patch.object(v, 'ROOT', Path(directory).resolve()):
            (Path(directory) / 'fixture.part').write_bytes(raw)
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                members = {row.filename: dict(**v.hashed(z.read(row)), crc32=row.CRC) for row in z.infolist()}
            spec = dict(**v.hashed(raw), parts=[dict(name='fixture.part', **v.hashed(raw))], members=members)
            self.assertEqual(v.Archive(spec).log('revision.txt'), v.PRODUCT)
            corrupt = copy.deepcopy(spec)
            corrupt['members'][prefix + 'source-tree.txt']['sha256'] = '0' * 64
            with self.assertRaises(AssertionError):
                v.Archive(corrupt)

    def storage_fixture(self, *, orphan=False, temp_parent='_temp'):
        prefix = 'nanolang/nanolang/'
        stem = prefix + '.test_output/retirement/storage/nano-qualification-fixture'
        content = b'terminal evidence\n'
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w:gz') as archive:
            entry = tarfile.TarInfo('evidence.txt')
            entry.mode, entry.size = 0o644, len(content)
            archive.addfile(entry, io.BytesIO(content))
        raw = stream.getvalue()
        manifest = dict(archive_sha256=v.sha(raw), entries={
            'evidence.txt': dict(mode=0o644, kind='file', size=len(content), sha256=v.sha(content))})
        common = dict(label='original-cache-workers', temporary_root=f'/runner/{temp_parent}/nano-qualification-fixture')
        events = [dict(common, event='before', command=['make', '-f', 'Makefile.gnu', '-j1', 'CC=cc', 'test-bytecode-shadows', 'test-module-assembly-workers']),
                  dict(common, event='after', returncode=0),
                  dict(common, event='archived', archive='/runner/work/.test_output/retirement/storage/nano-qualification-fixture.tar.gz', archive_sha256=v.sha(raw))]
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as z:
            z.writestr(stem + '.tar.gz', raw)
            z.writestr(stem + '.tar.gz.json', json.dumps(manifest))
            z.writestr(stem + '.jsonl', '\n'.join(json.dumps(event) for event in events))
            if orphan:
                z.writestr(stem + '-orphan.jsonl', '{}')
        class Stored:
            pass
        stored = Stored()
        stored.prefix, stored.zip = prefix, zipfile.ZipFile(io.BytesIO(stream.getvalue()))
        return stored

    def test_complete_storage_triple_accepts_and_orphans_refuse(self):
        valid = self.storage_fixture()
        self.addCleanup(valid.zip.close)
        self.assertEqual(v.nested_storage(valid, 'cache')['entries'], 1)
        for options in [dict(orphan=True), dict(temp_parent='other')]:
            invalid = self.storage_fixture(**options)
            self.addCleanup(invalid.zip.close)
            with self.subTest(options=options), self.assertRaises(AssertionError):
                v.nested_storage(invalid, 'cache')

    def test_timestamped_api_log_keeps_terminal_skip_status(self):
        text = '2026-11-30T00:00:00.0Z Ran 57 tests in 2.5s\n2026-11-30T00:00:00.1Z \n2026-11-30T00:00:00.2Z OK (skipped=9)\n'
        self.assertEqual(v.job_results(text), [(57, '2.5', 9)])
        with self.assertRaises(AssertionError):
            v.job_results(text.replace('OK (skipped=9)', 'FAILED (failures=1)'))

    def test_unlisted_or_failed_post_job_step_is_refused(self):
        name = 'linux-bootstrap'
        job_id, artifact_id, platform, kind = v.EXPECTED[name]
        api = dict(id=artifact_id, expired=False,
                   url=f'https://api.github.com/repos/jordanhubbard/nanolang/actions/artifacts/{artifact_id}',
                   name=f'c-repair-original-ubuntu-latest-bootstrap-{v.PRODUCT}',
                   workflow_run=dict(id=v.RUN, head_sha=v.PRODUCT))
        original = json.loads((ROOT/(name+'-job.json')).read_bytes())
        failed = copy.deepcopy(original)
        next(row for row in failed['steps'] if row['name'].startswith('Post '))['conclusion'] = 'failure'
        unknown = copy.deepcopy(original)
        unknown['steps'].append(dict(name='Unreviewed step', status='completed', conclusion='success'))
        for job in (failed, unknown):
            with self.subTest(job=job['steps'][-1]['name']), self.assertRaises(AssertionError):
                v.check_job(job, api, name, job_id, artifact_id, platform, kind)

    def test_exact_terminal_job_steps_pass(self):
        for name, row in v.EXPECTED.items():
            job_id, artifact_id, platform, kind = row
            label = 'ubuntu-latest' if platform == 'linux' else 'xcode-27'
            api = dict(id=artifact_id, expired=False, url=f'https://api.github.com/repos/jordanhubbard/nanolang/actions/artifacts/{artifact_id}',
                       name=f'c-repair-original-{label}-{kind}-{v.PRODUCT}',
                       workflow_run=dict(id=v.RUN, head_sha=v.PRODUCT))
            job = json.loads((ROOT/(name+'-job.json')).read_bytes())
            with self.subTest(name=name):
                v.check_job(job, api, name, job_id, artifact_id, platform, kind)

    def test_green_job_with_skipped_required_step_is_refused(self):
        name = 'linux-bootstrap'
        job_id, artifact_id, platform, kind = v.EXPECTED[name]
        api = dict(id=artifact_id, expired=False, url=f'https://api.github.com/repos/jordanhubbard/nanolang/actions/artifacts/{artifact_id}',
                   name=f'c-repair-original-ubuntu-latest-bootstrap-{v.PRODUCT}',
                   workflow_run=dict(id=v.RUN, head_sha=v.PRODUCT))
        source = json.loads((ROOT/(name+'-job.json')).read_bytes())
        for step in ('Require a hosted worker before provisioning',
                     'Execute the original native compiler and emitter suites'):
            job = copy.deepcopy(source)
            next(row for row in job['steps'] if row['name']==step)['conclusion']='skipped'
            with self.subTest(step=step), self.assertRaises(AssertionError):
                v.check_job(job, api, name, job_id, artifact_id, platform, kind)


if __name__ == '__main__':
    unittest.main()
