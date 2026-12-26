"""I qualify descriptive union proof and independent public refusal."""
import os
from pathlib import Path
from tests.record_query_compile_profiles import ALLOCATOR, ALLOCATION_FLAGS, provider_sources
import shlex
import unittest
from tests.test_record_array_origins import RecordArrayOrigins

FIXTURE = 'tests/nanoisa/test_union_field_proof.c'
WHITEBOX = '-DUFP_ALLOC'

class UnionFieldProof(RecordArrayOrigins):
    def test_complete_origin_and_allocation_controls(self):
        modules = shlex.split(os.environ.get("UNION_PROOF_MODULES", ""))
        self.assertIn(len(modules), (0, 6))
        for observed in (False, True):
            mode = "instrumented" if observed else "linked"
            products = []
            for source in provider_sources(observed):
                obj = self.artifacts / f"union-{mode}-{Path(source).stem}.o"
                flags = ALLOCATION_FLAGS if observed else []
                self.command(f"union-{mode}-{Path(source).stem}-build",
                    [*self.cc, *self.flags, *flags, "-c", source, "-o", str(obj)])
                products.append(str(obj))
            exe = self.artifacts / ("union-" + mode)
            self.command("union-" + mode + "-build", [*self.cc, *self.flags,
                *([WHITEBOX] if observed else []), FIXTURE,
                ALLOCATOR, *products, *self.objects,
                *self.ldflags, "-o", str(exe)])
            output = self.command("union-" + mode + "-run", [str(exe), *(modules if not observed else [])])
            self.assertIn(b"union proof allocation checks" if observed else b"union proof checks; public execution remains refused", output)
            print(output.decode().strip(), flush=True)

# Avoid collecting the imported base test as a second, unrelated gate.
del RecordArrayOrigins
if __name__ == "__main__":
    unittest.main()
