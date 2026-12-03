"""I retain original platform assertions and publish only after their last guard."""
import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

HEAD = 'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4'
RUN = 47013148082
LEGACY = 'b487ea329a1022c6c902b77a2767b9dc607edbe5'
PROFILES = {
    'linux-bootstrap': ('ubuntu-latest', 'bootstrap', 143935866843,
        'read-linux-bootstrap.py', 15656211832, 143766488743, 2),
    'linux-cache': ('ubuntu-latest', 'cache', 143935866886,
        'read-linux-cache.py', 15654014469, 143766488732, 2),
    'darwin-bootstrap': ('xcode-27', 'bootstrap', 143935866518,
        'read-current-darwin-cache.py', 15666161555, 143766488636, 1),
    'darwin-cache': ('xcode-27', 'cache', 143935866751,
        'read-current-darwin-cache.py', 15666161555, 143766488636, 1),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(args):
    os_name, kind, job_id, filename, old_artifact, old_job, expected_writes = PROFILES[args.cohort]
    metadata = json.loads(args.metadata.read_text())
    job = json.loads(args.job.read_text())
    name = 'c-repair-original-' + os_name + '-' + kind + '-' + HEAD
    assert not metadata['expired'] and metadata['id'] > 0
    assert metadata['workflow_run']['id'] == job['run_id'] == RUN
    assert metadata['workflow_run']['head_sha'] == job['head_sha'] == HEAD
    assert metadata['name'] == name and job['id'] == job_id
    assert job['status'] == 'completed' and job['conclusion'] == 'success'
    steps = {row['name']: row['conclusion'] for row in job['steps']}
    assert steps['Verify source and selected tool guards'] == 'success'
    if kind == 'bootstrap':
        assert steps['Execute the original bootstrap with its default limits'] == 'success'
        assert steps['Execute the original native compiler and emitter suites'] == 'success'
        assert steps['Check compiler line boundaries and native length work'] == 'success'
    else:
        assert steps['Execute the complete original cache and worker gates'] == 'success'
        assert steps['Execute my array repair regression'] == 'success'
    path = 'docs/evidence/short-record-names-1298-20261202/' + filename
    original = subprocess.check_output(['git', 'show', LEGACY + ':' + path], cwd=args.repo)
    source = original.decode()
    replacements = {
        '1154eb21e70f6af78114aca5b7d5002bb1eac83d': HEAD,
        '46965850616': str(RUN), str(old_job): str(job_id),
        str(old_artifact): str(metadata['id']),
    }
    if os_name == 'xcode-27':
        replacements.update({
            '38147509': str(metadata['size_in_bytes']),
            'fb3950736b1e2b9d58f04d7e76db0016a39a7588138c614ebea0964b728a8fc0':
                metadata['digest'].removeprefix('sha256:'),
        })
    for old, new in replacements.items():
        assert old in source
        source = source.replace(old, new)
    if args.cohort == 'darwin-bootstrap':
        assert source.count("[('darwin-cache'," ) == 1
        source = source.replace('darwin-cache', 'darwin-bootstrap')
        source = source.replace('xcode-27-cache-', 'xcode-27-bootstrap-')
        assert source.count(",'cache')]") == 1
        source = source.replace(",'cache')]", ",'bootstrap')]")
    tree = ast.parse(source)
    assertions = [ast.dump(node) for node in ast.walk(tree) if isinstance(node, ast.Assert)]

    class WithholdLegacyOutput(ast.NodeTransformer):
        count = 0

        def visit_Expr(self, node):
            call = node.value
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == 'write_text'):
                target = call.func.value
                assert isinstance(target, ast.BinOp) and isinstance(target.op, ast.Div)
                assert isinstance(target.left, ast.Name) and target.left.id == 'base'
                assert isinstance(target.right, ast.Constant)
                assert target.right.value == 'verified-' + args.cohort + '.json'
                self.count += 1
                return ast.copy_location(ast.Pass(), node)
            return self.generic_visit(node)

    transform = WithholdLegacyOutput()
    tree = transform.visit(tree)
    assert transform.count == expected_writes
    assert assertions == [ast.dump(node) for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    scope = {'__name__': '__main__', '__file__': filename}
    with tempfile.TemporaryDirectory(prefix='platform-readback-', dir=args.archive.parent) as temporary:
        root = Path(temporary)
        (root / (args.cohort + '.zip')).symlink_to(args.archive.resolve())
        (root / (args.cohort + '.job.json')).write_text(json.dumps(job))
        manifest = ('artifacts-linux-cache.json' if args.cohort == 'linux-cache'
                    else 'artifacts-with-' + args.cohort + '.json')
        (root / manifest).write_text(json.dumps({'artifacts': [metadata]}))
        saved_argv = sys.argv
        try:
            sys.argv = [filename, '--root', str(root), '--repo', str(args.repo.resolve())]
            # I withhold old progress prints as well as their premature file writes.
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(ast.fix_missing_locations(tree), filename, 'exec'), scope)
        finally:
            sys.argv = saved_argv
        assert not list(root.glob('verified-*.json'))
    reports = scope['reports']
    assert len(reports) == 1 and reports[0]['revision'] == HEAD
    if args.cohort == 'darwin-bootstrap':
        with zipfile.ZipFile(args.archive) as archive:
            prefix, guard = scope['prefix'], scope['guard']
            raw = archive.read(prefix + 'bin/nanoc_stage2')
            assert raw[:4] == bytes.fromhex('cffaedfe')
            assert int.from_bytes(raw[4:8], 'little') == 0x0100000c
            log = archive.read(guard + 'compiler-line-splitting.log').decode()
            assert re.search(r'^Ran 2 tests in [^\n]+\n\nOK(?:\n|$)', log, re.M)
            reports[0].update(stage2_macho_arm64=True, line_splitting_methods=2)
    return dict(cohort=args.cohort, run=RUN, job=job_id, artifact=metadata['id'],
        product=HEAD, legacy_revision=LEGACY, legacy_path=path,
        legacy_sha256=sha(original), identity_substitutions=replacements,
        legacy_assertions_retained=len(assertions), premature_writes_withheld=transform.count,
        accepted_original_cohort=True, accepted_release=False, reports=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', required=True, choices=PROFILES)
    for name in ('archive', 'metadata', 'job', 'repo', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    report = read(args)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in
        ('cohort', 'run', 'job', 'artifact', 'legacy_assertions_retained')}))


if __name__ == '__main__':
    main()
