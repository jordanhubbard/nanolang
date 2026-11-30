#!/usr/bin/env python3
"""I test admission refusals without executing any archived product."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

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

    def test_exact_terminal_job_steps_pass(self):
        for name, row in v.EXPECTED.items():
            job_id, artifact_id, platform, kind = row
            label = 'ubuntu-latest' if platform == 'linux' else 'xcode-27'
            api = dict(id=artifact_id, expired=False,
                       name=f'c-repair-original-{label}-{kind}-{v.PRODUCT}',
                       workflow_run=dict(id=v.RUN, head_sha=v.PRODUCT))
            job = json.loads((ROOT/(name+'-job.json')).read_bytes())
            with self.subTest(name=name):
                v.check_job(job, api, name, job_id, artifact_id, platform, kind)

    def test_green_job_with_skipped_required_step_is_refused(self):
        name = 'linux-bootstrap'
        job_id, artifact_id, platform, kind = v.EXPECTED[name]
        api = dict(id=artifact_id, expired=False,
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
