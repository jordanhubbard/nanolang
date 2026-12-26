"""I qualify complete-module optional publication eligibility without publishers."""
import json
import os
from pathlib import Path
from tests.record_query_compile_profiles import ALLOCATOR, ALLOCATION_FLAGS, PROVIDERS, compile_flags, provider_sources
import shlex
import sys
import tempfile
import unittest
from tests import test_file_cyclic

ROOT = Path(__file__).resolve().parents[1]



FIXTURE = 'tests/nanoisa/test_record_map_publication.c'
WHITEBOX = '-DRA_WHITEBOX'

class RecordMapPublication(unittest.TestCase):
    command = test_file_cyclic.FileCyclic.command

    @classmethod
    def setUpClass(cls):
        cls.artifacts = Path(tempfile.mkdtemp(prefix='nano-record-map-publication-'))
        print(f'I retain query artifacts at {cls.artifacts}', flush=True)
        cls.cc = shlex.split(os.environ.get('RECORD_ARRAY_CC', 'cc'))
        cls.flags = compile_flags(shlex.split(os.environ.get('RECORD_ARRAY_CFLAGS', '')))
        names = {Path(p).stem for p in PROVIDERS}
        cls.objects = [p for p in shlex.split(os.environ['RECORD_ARRAY_OBJECTS'])
                       if Path(p).stem not in names]
        cls.ldflags = shlex.split(os.environ.get('RECORD_ARRAY_LDFLAGS', '-lm -lcrypto'))
        os.environ['LSAN_OPTIONS'] = ''
        (cls.artifacts / 'selection.json').write_text(json.dumps({
            'python': sys.executable, 'cc': cls.cc, 'flags': cls.flags,
            'objects': cls.objects, 'rebuilt_providers': PROVIDERS,
            'ldflags': cls.ldflags, 'LSAN_OPTIONS': ''}, indent=2) + '\n')

    def test_complete_origin_and_allocation_controls(self):
        for observed in (False, True):
            mode = 'instrumented' if observed else 'linked'
            products = []
            for source in provider_sources(observed):
                obj = self.artifacts / f'{mode}-{Path(source).stem}.o'
                flags = ALLOCATION_FLAGS if observed else []
                self.command(f'{mode}-{Path(source).stem}-build',
                             [*self.cc, *self.flags, *flags, '-c', source, '-o', str(obj)])
                products.append(str(obj))
            exe = self.artifacts / mode
            self.command(mode + '-build', [*self.cc, *self.flags,
                *([WHITEBOX] if observed else []),
                FIXTURE,
                ALLOCATOR, *products, *self.objects,
                *self.ldflags, '-o', str(exe)])
            output = self.command(mode + '-run', [str(exe), *shlex.split(os.environ.get('RECORD_MAP_MODULES', ''))])
            self.assertIn(b'complete-module publication query checks; publishers unchanged', output)
            if observed:
                self.assertIn(b'transient/persistent allocation denials plus retry', output)
            print(output.decode().strip(), flush=True)


if __name__ == '__main__':
    unittest.main()
