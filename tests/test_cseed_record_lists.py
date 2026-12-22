"""I keep module-owned record lists distinct through native helpers (#1248)."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(os.environ.get('NANO_RECORD_LIST_COMPILER', ROOT/'bin/nanoc_c'))
OUTPUT_ROOT = os.environ.get('NANO_RECORD_LIST_OUTPUT_ROOT')
RECORD = '''VISIBILITYstruct Item { value: int }
pub fn entries() -> List<Item> {
    let items: List<Item> = (list_Item_new)
    (list_Item_push items Item { value: 17 })
    return items
}
shadow entries {
    let items: List<Item> = (entries)
    assert (== (list_Item_length items) 1)
    (list_Item_free items)
}
pub fn take(items: List<Item>) -> int {
    let item: Item = (list_Item_pop items)
    (list_Item_free items)
    return item.value
}
shadow take { assert (== (take (entries)) 17) }
'''
OTHER = '''pub struct Item { text: string }
pub fn entries() -> List<Item> {
    let items = (list_Item_new)
    (list_Item_push items Item { text: "kept" })
    return items
}
shadow entries {
    let items: List<Item> = (entries)
    assert (== (list_Item_length items) 1)
    (list_Item_free items)
}
pub fn take(items: List<Item>) -> int {
    let item: Item = (list_Item_get items 0)
    (list_Item_free items)
    assert (== item.text "kept")
    return 23
}
shadow take { assert (== (take (entries)) 23) }
'''


class CseedRecordLists(unittest.TestCase):
    def check(self, source, modules, *, reject=False):
        if OUTPUT_ROOT:
            work = Path(tempfile.mkdtemp(prefix=self._testMethodName+'-', dir=OUTPUT_ROOT))
        else:
            temporary = tempfile.TemporaryDirectory(prefix='nano-record-list-')
            self.addCleanup(temporary.cleanup)
            work = Path(temporary.name)
        (work/'main.nano').write_text(source)
        for name, text in modules.items():
            (work/name).write_text(text)
        output = work/'program'
        sentinel = b'I retain prior record-list output.\n'
        output.write_bytes(sentinel)
        env = os.environ.copy()
        env.pop('NANO_SHADOW_TIMEOUT_SECONDS', None)
        self.assertNotIn('NANO_SHADOW_TIMEOUT_SECONDS', env)
        env.update(NANO_SHADOW_TRACE='1', NANO_SHADOW_PHASE_TRACE='1')
        args = [str(COMPILER), str(work/'main.nano'), '-o', str(output)]
        compiled = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, timeout=120)
        (work/'compiler.stdout').write_bytes(compiled.stdout)
        (work/'compiler.stderr').write_bytes(compiled.stderr)
        report = dict(args=args, exit=compiled.returncode, reject=reject, shadow_timeout='default10',
                      compiler_sha256=hashlib.sha256(COMPILER.read_bytes()).hexdigest(),
                      sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in work.glob('*.nano')})
        (work/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        diagnostic = (compiled.stdout+compiled.stderr).decode(errors='replace')
        if reject:
            self.assertNotEqual(compiled.returncode, 0, diagnostic)
            self.assertIn('TYPE MISMATCH', diagnostic)
            self.assertNotIn('C compilation failed', diagnostic)
            self.assertEqual(output.read_bytes(), sentinel)
            return
        self.assertEqual(compiled.returncode, 0, diagnostic)
        self.assertNotEqual(output.read_bytes(), sentinel)
        native = subprocess.run([str(output)], cwd=ROOT, env=env, capture_output=True, timeout=15)
        (work/'native.stdout').write_bytes(native.stdout)
        (work/'native.stderr').write_bytes(native.stderr)
        report.update(native_exit=native.returncode, output_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
        (work/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        self.assertEqual(native.returncode, 0, native.stdout+native.stderr)

    def test_private_module_record_list(self):
        self.check('''module "first.nano" as first
fn main() -> int { assert (== (first.take (first.entries)) 17) return 0 }
shadow main { assert (== (main) 0) }
''', {'first.nano': RECORD.replace('VISIBILITY', '')})

    def test_public_module_record_list(self):
        self.check('''module "first.nano" as first
fn main() -> int { assert (== (first.take (first.entries)) 17) return 0 }
shadow main { assert (== (main) 0) }
''', {'first.nano': RECORD.replace('VISIBILITY', 'pub ')})

    def test_same_spelling_different_shape_owners(self):
        self.check('''module "first.nano" as first
module "second.nano" as second
fn main() -> int {
    assert (== (first.take (first.entries)) 17)
    assert (== (second.take (second.entries)) 23)
    return 0
}
shadow main { assert (== (main) 0) }
''', {'first.nano': RECORD.replace('VISIBILITY', 'pub '), 'second.nano': OTHER})

    def test_declared_owners_are_independent_of_filenames(self):
        self.check('''module "first.nano" as first
module "second.nano" as second
fn main() -> int {
    assert (== (first.take (first.entries)) 17)
    assert (== (second.take (second.entries)) 23)
    return 0
}
shadow main { assert (== (main) 0) }
''', {'first.nano': 'module ActualFirst\n'+RECORD.replace('VISIBILITY', 'pub '),
      'second.nano': 'module ActualSecond\n'+OTHER})

    def test_distinct_owner_list_refusal_preserves_output(self):
        self.check('''module "first.nano" as first
module "second.nano" as second
fn main() -> int { return (first.take (second.entries)) }
shadow main { assert (== (main) 0) }
''', {'first.nano': RECORD.replace('VISIBILITY', 'pub '), 'second.nano': OTHER}, reject=True)

    def test_lexical_callable_keeps_source_name(self):
        self.check('''module "first.nano" as first
fn add(left: int, right: int) -> int { return (+ left right) }
shadow add { assert (== (add 2 3) 5) }
fn main() -> int {
    let list_Item_get: fn(int, int) -> int = add
    assert (== (list_Item_get 20 22) 42)
    assert (== (first.take (first.entries)) 17)
    return 0
}
shadow main { assert (== (main) 0) }
''', {'first.nano': RECORD.replace('VISIBILITY', '')})

    def test_every_admitted_operation_has_a_native_helper(self):
        self.check('''struct Item { value: int }
fn total(items: List<Item>) -> int {
    let mut sum: int = 0
    let mut i: int = 0
    while (< i (list_Item_length items)) {
        let item: Item = (list_Item_get items i)
        set sum (+ (* sum 10) item.value)
        set i (+ i 1)
    }
    return sum
}
shadow total { assert (== (total (list_Item_new)) 0) }
fn main() -> int {
    let items = (list_Item_new)
    (list_Item_push items Item { value: 1 })
    (list_Item_push items Item { value: 3 })
    (list_Item_insert items 1 Item { value: 2 })
    assert (== (total items) 123)
    (list_Item_remove items 0)
    assert (== (total items) 23)
    let last: Item = (list_Item_pop items)
    assert (== last.value 3)
    assert (== (total items) 2)
    (list_Item_clear items)
    assert (list_Item_is_empty items)
    (list_Item_free items)
    return 0
}
shadow main { assert (== (main) 0) }
''', {})

    def test_list_bindings_do_not_inherit_an_earlier_record_name(self):
        # An earlier same-named record binding must not lend its record name to
        # a later declared, inferred or parameter List<Note> binding.
        self.check('''struct Flow { depth: int }
struct Note { code: int }
fn flow_depth(notes: Flow) -> int {
    let rejected: Flow = notes
    return rejected.depth
}
shadow flow_depth { assert (== (flow_depth Flow { depth: 4 }) 4) }
fn count(notes: List<Note>) -> int { return (list_Note_length notes) }
shadow count {
    let rejected: List<Note> = (list_Note_new)
    (list_Note_push rejected Note { code: 1 })
    assert (== (count rejected) 1)
    (list_Note_free rejected)
}
fn forward(notes: List<Note>) -> int { return (count notes) }
shadow forward {
    let rejected = (list_Note_new)
    assert (== (forward rejected) 0)
    (list_Note_free rejected)
}
fn main() -> int {
    let rejected: List<Note> = (list_Note_new)
    (list_Note_push rejected Note { code: 2 })
    assert (== (forward rejected) 1)
    (list_Note_free rejected)
    return 0
}
shadow main { assert (== (main) 0) }
''', {})


if __name__ == '__main__':
    unittest.main()
