"""Direct checked heap adapters; no selected VM execution."""
import json
import os
from pathlib import Path
import shlex
import tempfile
import unittest
from tests import test_file_cyclic

from tests.record_heap_compile_profiles import PROVIDERS, compile_flags, provider_input
from tests.record_query_compile_profiles import ALLOCATOR, ALLOCATION_FLAGS

FIXTURE = 'tests/nanovm/test_record_map_ordinary_heap.c'
RUNTIME = True


class RecordMapOrdinaryHeap(unittest.TestCase):
    command = test_file_cyclic.FileCyclic.command

    def test_ordinary_heap(self):
        self.artifacts = Path(tempfile.mkdtemp(prefix='nano-record-map-ordinary-heap-'))
        print(f'I retain heap artifacts at {self.artifacts}', flush=True)
        cc = shlex.split(os.environ.get('RECORD_ARRAY_VM_CC', 'cc'))
        flags = compile_flags(shlex.split(os.environ.get('RECORD_ARRAY_VM_CFLAGS', '')), RUNTIME)
        (self.artifacts / 'selection.json').write_text(json.dumps({'cc': cc, 'flags': flags,
            'providers': PROVIDERS}, indent=2) + '\n')
        products = []
        for source in PROVIDERS:
            obj = self.artifacts / (Path(source).stem + '.o')
            compiled = provider_input(Path.cwd(), self.artifacts, source)
            self.command(Path(source).stem + '-build', [*cc, *flags, *ALLOCATION_FLAGS, '-c', compiled, '-o', str(obj)])
            products.append(str(obj))
        exe = self.artifacts / 'heap'
        self.command('harness-build', [*cc, *flags, FIXTURE,
            ALLOCATOR, *products, '-lm', '-o', str(exe)])
        output = self.command('heap-run', [str(exe)])
        self.assertIn(b'no VM dispatch or admission', output)
        print(output.decode(), flush=True)

if __name__ == '__main__':
    unittest.main()
