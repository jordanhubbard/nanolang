"""I retain the five-profile ownership assertions and check actual sanitizer symbols."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

HEAD = 'af4c62e10e2559c49494c393586d046fce39ca8d'
RUN = 47042208196
FROZEN = '39856331d627c410644fc834c3d4844eb135cf19'
PATH = 'docs/evidence/private-record-storage-1298-20261202/read-ownership-profiles.py'
PROFILES = {
    'ubuntu-24.04-gcc-normal': 144033096063,
    'ubuntu-24.04-gcc-san': 144033096076,
    'ubuntu-24.04-clang-normal': 144033096062,
    'ubuntu-24.04-clang-san': 144033095683,
    'xcode-27-cc-normal': 144033096060,
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('private-root', 'repo', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    base = args.private_root.resolve()
    git = lambda *argv: subprocess.check_output(['git', *argv], cwd=args.repo)
    metadata = json.loads((base / 'ownership-artifacts.json').read_text())
    assert metadata['total_count'] == len(metadata['artifacts']) == 5
    for meta in metadata['artifacts']:
        name = meta['name'].removeprefix('parser-ownership-')
        assert name in PROFILES
        job = json.loads((base / (str(PROFILES[name]) + '-job.json')).read_text())
        assert job['id'] == PROFILES[name] and job['run_id'] == meta['workflow_run']['id'] == RUN
        assert job['head_sha'] == meta['workflow_run']['head_sha'] == HEAD
        os_name, compiler, profile = name.rsplit('-', 2)
        assert job['name'] == f'Parser ownership ({os_name}, {compiler}, {profile})'
        assert job['status'] == 'completed' and job['conclusion'] == 'success'
    source = git('show', FROZEN + ':' + PATH)
    saved = sys.argv
    output = io.StringIO()
    try:
        sys.argv = [PATH, str(base / 'ownership-artifacts.json'), str(base), '--repository',
                    str(args.repo.resolve()), '--head', HEAD, '--run-id', str(RUN)]
        with contextlib.redirect_stdout(output):
            exec(compile(source, 'frozen-five-profile-reader.py', 'exec'), {'__name__': '__main__'})
    finally:
        sys.argv = saved
    report = json.loads(output.getvalue())
    # I add symbol-table checks after every unchanged inherited assertion.
    image = {'__name__': 'frozen_image_reader'}
    image_source = git('show', HEAD + ':docs/evidence/compound-list-portable-1322-20261202/readback.py')
    exec(compile(image_source, 'frozen-image-symbol-reader.py', 'exec'), image)
    required = set()
    for row in git('ls-tree', '-r', '-z', HEAD, '--', 'src', 'src_nano', 'tests', 'Makefile.gnu').split(b'\0'):
        if row:
            info, name = row.split(b'\t', 1); mode, kind, _ = info.split()
            if kind == b'blob' and mode in (b'100644', b'100755'):
                required.add(name.decode())
    checked = 0
    for meta, profile in zip(metadata['artifacts'], report['profiles']):
        assert meta['id'] == profile['id']
        with zipfile.ZipFile(base / (str(meta['id']) + '.zip')) as z:
            assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
            sources = json.loads(z.read('.test_output/parser-ownership/source-before.json'))
            assert required <= sources.keys(), sorted(required - sources.keys())
            for name in profile['images']:
                assert image['image'](z.read(name), 'xcode-27' in meta['name']) == meta['name'].endswith('-san')
                checked += 1
    assert checked == 60
    report.update(controller_revision=FROZEN, controller_path=PATH,
        controller_sha256=hashlib.sha256(source).hexdigest(), controller_source_unchanged=True,
        actual_image_symbol_profiles_checked=checked, required_regular_source_test_inputs=len(required),
        complete_regular_source_test_keyset_checked=True, accepted_current_ownership_cohort=True,
        complete_tool_sdk_closure=False)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({n: report[n] for n in ('head', 'run', 'total_bytes',
        'actual_image_symbol_profiles_checked', 'accepted_current_ownership_cohort')}))


if __name__ == '__main__':
    main()
