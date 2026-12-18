"""I preserve a caller's POSIX feature selection through my IO source."""
import hashlib
import json
import os
import re
from pathlib import Path
import shlex
import tempfile
import unittest

from tests.native_process import run_captured

ROOT = Path(__file__).resolve().parents[1]


class EvalIOFeatures(unittest.TestCase):
    source_relative = "src/eval/eval_io.c"

    def test_default_and_preselected_features_with_original_fault_header(self):
        source = ROOT / self.source_relative
        header = ROOT / 'tests/support/file_write_faults.h'
        parent = Path(os.environ.get('NANO_EVAL_IO_FEATURES_EVIDENCE',
                                     ROOT / '.test_output/eval-io-features'))
        parent = parent / type(self).__name__
        parent.mkdir(parents=True, exist_ok=True)
        inputs = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [source, header, Path(__file__), ROOT / 'tests/native_process.py']}
        records = []
        compiler = shlex.split(os.environ.get('NANO_NATIVE_TEST_CC', os.environ.get('CC', 'cc')))
        with tempfile.TemporaryDirectory(prefix='feature-', dir=parent) as temporary:
            directory = Path(temporary)
            for selected in [None, 200809, 202405]:
                with self.subTest(selected=selected):
                    wrapper = directory / 'features.c'
                    text = '#include ' + json.dumps(str(source)) + '\n'
                    if selected is not None:
                        text += ('#if _POSIX_C_SOURCE != ' + str(selected) + 'L\n'
                                 '#error I changed the caller feature selection.\n#endif\n')
                    wrapper.write_text(text)
                    command = [*compiler, '-std=c99', '-D_GNU_SOURCE', '-Isrc',
                               '-Wall', '-Wextra', '-Werror', '-fsyntax-only']
                    if selected is not None:
                        prelude = directory / 'preselected.h'
                        prelude.write_text('#include ' + json.dumps(str(header)) + '\n'
                                           '#undef _POSIX_C_SOURCE\n#define _POSIX_C_SOURCE ' +
                                           str(selected) + 'L\n')
                        command += ['-include', str(prelude)]
                    command += [str(wrapper)]
                    result = run_captured(command, timeout=60, cwd=ROOT)
                    records.append(dict(selected=selected, argv=command,
                                        timeout_seconds=60, returncode=result.returncode,
                                        stdout=result.stdout.decode(errors='replace'),
                                        stderr=result.stderr.decode(errors='replace')))
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            records += self.check_unguarded_control(source, header, directory, compiler)
        after = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in inputs}
        (parent / 'result.json').write_text(json.dumps(dict(inputs=inputs, after=after,
            commands=records, native_runtime_executed=False, release_accepted=False), indent=2) + '\n')
        self.assertEqual(after, inputs)

    def check_unguarded_control(self, source, header, directory, compiler):
        """I keep the old unconditional default as a refusal control.

        Removing my guard must reproduce the hosted -Werror redefinition under a
        preselected 202405L header while the standalone default still compiles.
        """
        text = source.read_text()
        guard = ('#ifndef _POSIX_C_SOURCE\n'
                 '#define _POSIX_C_SOURCE 200809L')
        self.assertEqual(text.count(guard), 1, 'I expect exactly one guarded default.')
        start = text.index(guard)
        end = text.index('#endif\n', start) + len('#endif\n')
        guarded = text[start:end]
        self.assertEqual(len(guarded.splitlines()), 3, guarded)
        unguarded = text[:start] + guarded.splitlines()[1] + '\n' + text[end:]
        self.assertNotIn('#ifndef _POSIX_C_SOURCE', unguarded)
        copy = directory / ('unguarded-' + source.name)
        copy.write_text(unguarded)
        records = []
        for selected, expect_success in [(None, True), (202405, False)]:
            with self.subTest(unguarded=True, selected=selected):
                command = [*compiler, '-std=c99', '-D_GNU_SOURCE', '-Isrc',
                           '-I' + str(source.parent), '-Wall', '-Wextra', '-Werror',
                           '-fsyntax-only']
                if selected is not None:
                    prelude = directory / 'unguarded-preselected.h'
                    prelude.write_text('#include ' + json.dumps(str(header)) + '\n'
                                       '#undef _POSIX_C_SOURCE\n#define _POSIX_C_SOURCE ' +
                                       str(selected) + 'L\n')
                    command += ['-include', str(prelude)]
                command += [str(copy)]
                result = run_captured(command, timeout=60, cwd=ROOT)
                output = (result.stdout + result.stderr).decode(errors='replace')
                records.append(dict(selected=selected, unguarded=True, argv=command,
                                    timeout_seconds=60, returncode=result.returncode,
                                    output=output))
                if expect_success:
                    self.assertEqual(result.returncode, 0, output)
                else:
                    self.assertNotEqual(result.returncode, 0, output)
                    self.assertRegex(output, re.escape(copy.name) +
                                     r':\d+:.*_POSIX_C_SOURCE.*redefin')
        return records

    GUARD = '#ifndef _POSIX_C_SOURCE\n#define _POSIX_C_SOURCE 200809L'

    def feature_request_order_problem(self, text):
        """I return why my feature request is not ahead of every include, or None."""
        if text.count(self.GUARD) != 1:
            return 'expected exactly one guarded _POSIX_C_SOURCE request'
        guard = text.index(self.GUARD)
        include = re.search(r'^[ \t]*#[ \t]*include\b', text, re.MULTILINE)
        if include is not None and include.start() < guard:
            return 'an include precedes the guarded _POSIX_C_SOURCE request'
        return None

    def test_feature_request_precedes_every_include(self):
        """I select POSIX features before any header can let libc choose them (#1156)."""
        text = (ROOT / self.source_relative).read_text()
        self.assertIsNone(self.feature_request_order_problem(text))
        # Refusal control: the hosted eb76f0e9b shape requested features after
        # its first include; my ordering check must reject that shape.
        start = text.index(self.GUARD)
        end = text.index('#endif\n', start) + len('#endif\n')
        block, rest = text[start:end], text[:start] + text[end:]
        first = re.search(r'^[ \t]*#[ \t]*include\b.*\n', rest, re.MULTILINE)
        self.assertIsNotNone(first)
        late = rest[:first.end()] + block + rest[first.end():]
        self.assertEqual(self.feature_request_order_problem(late),
                         'an include precedes the guarded _POSIX_C_SOURCE request')


class EvalFeatures(EvalIOFeatures):
    source_relative = "src/eval.c"


if __name__ == '__main__':
    unittest.main()
