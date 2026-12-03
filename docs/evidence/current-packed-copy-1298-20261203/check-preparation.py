"""I verify my port boundary and unchanged qualification logic without native execution."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

OLD = 'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4'
OLD_BASE = '5cc975383194a87e8c5ffd660c1195cf45b29121'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    root = args.repo.resolve()
    git = lambda revision, name: subprocess.check_output(['git', 'show', revision + ':' + name], cwd=root)
    boundary = json.loads((root / 'docs/evidence/current-packed-copy-1298-20261203/source-boundary.json').read_text())
    base = boundary['baseline']
    assert git(base, 'src/env.c') == git(OLD_BASE, 'src/env.c')
    for name, digest in boundary['byte_identical_prior_component_files'].items():
        raw = (root / name).read_bytes()
        assert raw == git(OLD, name) and hashlib.sha256(raw).hexdigest() == digest
    make = (root / 'Makefile.gnu').read_bytes()
    assert make.split(b'# I validate private packed clones while retaining every public name-copy test.', 1)[0] == git(base, 'Makefile.gnu') + b'\n'
    for name in ('src/module_builder.c', 'src/nanolang.h', 'src_nano/typecheck.nano', 'src_nano/compiler/nanoisa_codegen.nano'):
        assert (root / name).read_bytes() == git(base, name)
    script = 'scripts/qualify_short_record_names.py'
    current = ast.parse((root / script).read_text())
    class NormalizeIdentity(ast.NodeTransformer):
        def visit_Constant(self, node):
            if node.value == base:
                node.value = OLD_BASE
            return node

        def visit_Tuple(self, node):
            node = self.generic_visit(node)
            node.elts = [n for n in node.elts if not (isinstance(n, ast.Constant) and
                n.value == 'docs/evidence/current-packed-copy-1298-20261203/')]
            return node
    assert ast.dump(NormalizeIdentity().visit(current)) == ast.dump(ast.parse(git(OLD, script)))
    old_controls = json.loads((root / 'docs/evidence/packed-record-copy-1298-20261203/qualifier-publication-controls.json').read_text())
    assert [r['result_written'] for r in old_controls['controls']] == [True, False, False]
    report = dict(baseline=base, prior_component=OLD, exact_prior_env_fixture_and_make=True,
        public_header_and_puck_loader_unchanged=True, corrected_nanolang_sources_unchanged=True,
        qualifier_ast_unchanged_except_baseline_and_evidence_prefix=True,
        prior_publication_controls_retained=old_controls['controls'],
        native_execution=False, accepted_component=False, accepted_release=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
