"""I build one source-candidate Darwin seed and attempt its unchanged setup once."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys

TASK = Path('/Users/jkh/.local/state/nanolang/qualification/source-prep.Okuxyq')
SOURCE = Path('/Users/jkh/.worktrees/nanolang/mac-lookup-9c1-20261207')
COMMIT = '9c1aad275c19bfe0f949423d4369d634235189fc'
TREE = '4a5d97956ef9ae2c720e150c264c45b9cf497ccb'
CLANG = '/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang'
DEVELOPER = '/Applications/Xcode.app/Contents/Developer'


def main():
    assert len(sys.argv) == 1 and platform.system() == 'Darwin' and platform.machine() == 'arm64'
    assert Path.cwd() == SOURCE and TASK == TASK.resolve(strict=True)
    helper = TASK / 'run.py'
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == '85cd9fd997e69c9c54228827e9eaf1cb7cae60f7ca9edcdb1f2f20a3317981bf'
    spec = importlib.util.spec_from_file_location('approved_native_helper', helper)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)  # Its checkout/build main is guarded by __main__.
    h.VOLUME = Path('/System/Volumes/Data')
    h.OUTPUT = TASK
    def admit(parent, *, headroom=False):
        # APFS firmlinks can put this mount and its apparent parent on one device.
        # Path.is_mount() then returns false; require the native mount-table row.
        table = subprocess.check_output(['/sbin/mount'], text=True, timeout=15,
                                        env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
        rows = [line for line in table.splitlines()
                if ' on /System/Volumes/Data (' in line]
        h.need(len(rows) == 1 and rows[0].startswith('/dev/') and
               rows[0].split(' on /System/Volumes/Data (', 1)[1].startswith('apfs,') and
               'read-only' not in rows[0] and not h.VOLUME.is_symlink() and
               parent == parent.resolve(strict=True) and
               (parent == TASK or TASK in parent.parents) and
               parent.stat().st_dev == h.VOLUME.stat().st_dev and
               os.statvfs(h.VOLUME).f_favail > 1000 and
               os.statvfs(parent).f_favail > 1000)
        if headroom:
            h.need(os.statvfs(parent).f_bavail * os.statvfs(parent).f_frsize >= 8 * 1024**3)
    h.admit = admit
    h.admit(TASK, headroom=True)
    out = TASK / 'candidate-lookup-native-sdk-bound'
    out.mkdir(mode=0o700)  # Refuse a second invocation; retain every first outcome.
    for name in ('tmp', 'cache'):
        (out / name).mkdir(mode=0o700)
    env = dict(HOME=str(Path.home()), PATH='/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin',
               LANG='C', LC_ALL='C', DEVELOPER_DIR=DEVELOPER, CC=CLANG,
               SDKROOT=DEVELOPER + '/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.0.sdk',
               TMPDIR=str(out / 'tmp'), NANO_BUILD_CACHE=str(out / 'cache'),
               PYTHONDONTWRITEBYTECODE='1', GIT_CONFIG_NOSYSTEM='1',
               GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0')

    def read(argv):
        return subprocess.check_output(argv, cwd=SOURCE, env=env, timeout=15, text=True).strip()

    def identity():
        assert read(['/usr/bin/git', 'rev-parse', 'HEAD']) == COMMIT
        assert read(['/usr/bin/git', 'rev-parse', 'HEAD^{tree}']) == TREE
        assert read(['/usr/bin/git', 'diff', '--exit-code', 'HEAD', '--']) == ''
        assert not (SOURCE / 'docs/evidence').exists()
        assert h.sha(SOURCE / 'tests/selfhost_shadow_emitter.nano') == '0540dbbddf2c22f444be65cd50140932e3b71ffbc0b212bb8eb0fc9aa3435f62'
        assert h.sha(SOURCE / 'src/module_builder.c') == 'bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc'
        return dict(clang_sha256=h.sha(Path(CLANG)),
                    sdk=read(['/usr/bin/xcrun', '--sdk', 'macosx', '--show-sdk-path']),
                    sdk_version=read(['/usr/bin/xcrun', '--sdk', 'macosx', '--show-sdk-version']))

    for sig in h.SIGNALS:
        signal.signal(sig, h.interrupt)
    result = dict(kind='one_candidate_darwin_seed_setup', source=COMMIT, tree=TREE,
                  source_path=str(SOURCE), environment=env, full_emitter_12_passed=False,
                  release_accepted=False, image_reuse=False, failure=None)
    primary = None
    try:
        assert not (SOURCE / 'bin/nanoc_c').exists()
        result['before'] = identity()
        assert result['before']['sdk_version'] == '27.0'
        assert result['before']['sdk'] == env['SDKROOT']
        assert result['before']['clang_sha256'] == '1590ac950a3d627817d09ade5cb60b2115f17a72182a3141e010b4bcc482a0c9'
        assert h.sha(SOURCE / 'src/eval.c') == '3358445f233dbf906105c01ecb40e3d36afdad053e7bf294bc5ddccfd270a377'
        result['build'] = h.command(['/usr/bin/make', '-f', 'Makefile.gnu', '-j2',
                                    'bin/nanoc_c', 'CC=' + CLANG],
                                   SOURCE, env, out, 'build', 900)
        if result['build']['returncode'] == 0 and not result['build']['timed_out']:
            seed = SOURCE / 'bin/nanoc_c'
            result['seed_before_sha256'] = h.sha(seed)
            result['ordinary'] = h.command([seed, SOURCE / 'tests/selfhost_shadow_emitter.nano',
                                             '-o', out / 'ordinary-emitter'],
                                            SOURCE, env, out, 'ordinary', 300)
            result['seed_after_sha256'] = h.sha(seed)
            assert result['seed_before_sha256'] == result['seed_after_sha256']
    except BaseException as exc:
        primary = exc
        result['failure'] = dict(type=type(exc).__name__, message=str(exc))
    finally:
        result['cleanup'] = h.stop_owned()
        try:
            result['after'] = identity()
            assert result['before'] == result['after']
        except BaseException as exc:
            result['identity_failure'] = dict(type=type(exc).__name__, message=str(exc))
            if primary is None:
                primary = exc
        result['ordinary_setup_passed'] = (primary is None and
            result.get('ordinary', {}).get('returncode') == 0 and
            result.get('ordinary', {}).get('timed_out') is False)
        h.write(out / 'result.json', result)
    print(json.dumps(dict(result=str(out / 'result.json'),
                          ordinary_setup_passed=result['ordinary_setup_passed'])), flush=True)
    if primary is not None:
        raise primary
    if not result['ordinary_setup_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
