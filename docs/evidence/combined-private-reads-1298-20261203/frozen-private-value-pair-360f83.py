"""I measure my actual C-seed factory with and without private Value copying."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import subprocess
import time
import traceback

import ci_selfhosted_compound_audit as guard

PRODUCT = '08e38a2a83a6981ababd0f587c5d19676a07e0c6'
ORDER = ['enabled', 'disabled', 'disabled', 'enabled', 'enabled', 'disabled']


def measure(args, root, out, state):
    assert (platform.system(), platform.machine()) == ('Darwin', 'arm64')
    assert os.environ['RUNNER_ENVIRONMENT'] == 'github-hosted'
    forbidden = ['CMD_TIMEOUT', 'CFLAGS', 'CPPFLAGS', 'CXXFLAGS', 'LDFLAGS', 'CC', 'MAKEFLAGS', 'MAKEFILES',
                 'ASAN_OPTIONS', 'UBSAN_OPTIONS', 'LSAN_OPTIONS', 'LD_PRELOAD', 'LD_LIBRARY_PATH']
    assert all(name not in os.environ for name in forbidden)
    assert not any(name.startswith(('NANO_', 'NANOLANG_', 'DYLD_')) for name in os.environ)
    sources = {'enabled': root, 'disabled': root/'.test_output/private-pair-disabled'}
    guard.PRODUCT = PRODUCT
    before = {}
    for role, source in sources.items():
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() == PRODUCT
        guard.save(out/(role+'-checkout-status.json'), dict(status=subprocess.check_output(['git','status','--porcelain','--ignored'], cwd=source, text=True)))
        assert all(not (source/name).exists() for name in ['bin','obj','lib','build','.cache','.nanoc_cache'])
        assert not (source/'obj/module_cache').exists()
        before[role] = guard.source_guard(source)
        for name in ['src/main.c', 'src/nanovirt/shadow_runner.c']:
            assert 'nl_shadow_timeout_seconds(10)' in (source/name).read_text()
    guard.save(out/'sources-before.json', before)
    compiler = Path(shutil.which('cc')).resolve(strict=True)
    config = json.loads((root/'.test_output/retirement/capture-toolchain.json').read_text())
    paths = {name: Path(shutil.which(name)).resolve(strict=True) for name in ['cc', 'make', 'nm', 'python3', 'as', 'ld']}
    assert compiler == Path(config['wrappers']['cc']['path']).resolve(strict=True)
    assert os.environ['SDKROOT'] == config['sdk_root'] and os.environ['DEVELOPER_DIR'] == config['developer_dir']
    for name, row in config['tools'].items():
        assert 'configured-'+name not in paths
        paths['configured-'+name] = Path(row['path'])
    paths['sdk-settings'] = Path(config['sdk_root'])/'SDKSettings.json'
    def tools():
        return {name: dict(path=str(path), sha256=guard.sha(path.read_bytes())) for name, path in paths.items()}
    before_tools = tools()
    guard.save(out/'tools-before.json', before_tools)
    guard.save(out/'capture-toolchain.json', config)
    (out/'selected-tools').mkdir()
    for name, path in paths.items():
        shutil.copyfile(path, out/'selected-tools'/name)
    disabled = out/'disable.mk'
    disabled.write_text('override CFLAGS += -DNANO_DISABLE_PRIVATE_VALUE_COPY\n')
    images = {}
    def save():
        guard.save(out/'result.json', state)
    def run(role, label, argv, seconds):
        source = sources[role]
        row = dict(role=role, label=label, argv=list(map(str,argv)), cwd=str(source), timeout_seconds=seconds, terminal=False, stage='admission')
        state['commands'].append(row)
        state['failing_label'] = label
        save()
        admission = out/(label+'-admission')
        admission.mkdir()
        try:
            guard.admission(source, admission)
        except BaseException:
            row.update(terminal=True, executed=False, failure_stage='admission')
            save()
            raise
        temporary = out/('tmp-'+role)
        temporary.mkdir(exist_ok=True)
        task_home = out/('home-'+role)
        task_cache = out/('cache-'+role)
        task_home.mkdir(exist_ok=True); task_cache.mkdir(exist_ok=True)
        env = dict(os.environ, TMPDIR=str(temporary), HOME=str(task_home), XDG_CACHE_HOME=str(task_cache), CFFIXED_USER_HOME=str(task_home), NANO_BUILD_CACHE=str(source/'obj/module_cache'))
        guard.save(out/(role+'-environment.json'), {name:env.get(name) for name in ['TMPDIR','HOME','CFFIXED_USER_HOME','XDG_CACHE_HOME','PATH','SDKROOT','DEVELOPER_DIR','NANO_BUILD_CACHE',*forbidden]})
        started = time.monotonic()
        row.update(tmpdir=str(temporary), stage='process', executed=True)
        save()
        with (out/(label+'.stdout')).open('wb') as stdout, (out/(label+'.stderr')).open('wb') as stderr:
            process = subprocess.Popen(row['argv'], cwd=source, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
            try:
                process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                row['timed_out'] = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=10)
                row.update(pid=process.pid, exit_code=process.returncode, terminal=True,
                           elapsed_seconds=time.monotonic()-started)
                save()
        assert row['exit_code'] == 0 and not row.get('timed_out'), row
        state['failing_label'] = None
        save()
        return row
    def image(source, name, retained):
        raw = (source/name).read_bytes()
        guard.native_image(raw, True)
        retained.parent.mkdir(parents=True, exist_ok=True)
        if retained.resolve() != (source/name).resolve():
            retained.write_bytes(raw)
        symbols = subprocess.check_output([str(paths['nm']), str(source/name)], timeout=30)
        retained.with_name(retained.name+'.nm').write_bytes(symbols)
        assert b'__asan_init' not in symbols
        images[str(source/name)] = guard.sha(raw)
        return guard.sha(raw)
    save()
    try:
        for role, source in sources.items():
            make = [str(paths['make']), '-f', 'Makefile.gnu', '-j2', 'CC='+str(compiler)]
            if role == 'disabled':
                make += ['-f', str(disabled)]
            run(role, role+'-build', make+['bin/nanoc_c', 'obj/test_private_value_copy'], 600)
            for name in ['bin/nanoc_c', 'obj/test_private_value_copy']:
                image(source, name, out/'images'/role/Path(name).name)
            run(role, role+'-mode', [source/'obj/test_private_value_copy'], 60)
            rows = [json.loads(line) for line in (out/(role+'-mode.stdout')).read_text().splitlines() if line.startswith('{')]
            enabled = int(role == 'enabled')
            expected = [dict(raw_flag_cases=16,value_copy_calls=16*enabled),dict(managed_alias_export_cases=1,value_copy_calls=enabled),dict(public_zero_large_carrier_cases=5,value_copy_calls=0),dict(nested_fallback_cases=2,outer_copy_calls=enabled,inner_copy_calls=enabled),dict(protected_value_spans=16,value_copy_calls=16*enabled),dict(heap_exact_spans=16,value_copy_calls=16*enabled),dict(private_value_copy=enabled)]
            assert rows == expected
        for index, role in enumerate(ORDER):
            source = sources[role]
            target = out/'products'/(str(index)+'-'+role)
            target.parent.mkdir(exist_ok=True)
            row = run(role, 'factory-'+str(index)+'-'+role,
                      [source/'bin/nanoc_c', source/'tests/selfhost_shadow_emitter.nano', '-o', target], 300)
            digest = image(out, str(target.relative_to(out)), target)
            state['samples'].append(dict(role=role, elapsed_seconds=row['elapsed_seconds'], product_sha256=digest))
            save()
        medians = {role: statistics.median(s['elapsed_seconds'] for s in state['samples'] if s['role']==role) for role in sources}
        state.update(comparison_complete=True, median_seconds=medians,
                     enabled_over_disabled=medians['enabled']/medians['disabled'],
                     observed_lower_median=medians['enabled'] < medians['disabled'],
                     product_hashes_match=len({s['product_sha256'] for s in state['samples']})==1)
    finally:
        state['failing_label'] = state.get('failing_label') or 'after-guards'
        save()
        state['guard_errors'] = []
        for name, capture, expected in [
            ('sources',lambda: {role:guard.source_guard(source) for role,source in sources.items()},before),
            ('tools',tools,before_tools),
            ('images',lambda: {name:guard.sha(Path(name).read_bytes()) for name in images},images)]:
            try:
                value = capture()
                guard.save(out/(name+'-after.json'), value)
                guard.save(out/(name+'-before.json'), expected)
                state[name+'_match'] = value == expected
            except BaseException as error:
                state[name+'_match'] = False
                state['guard_errors'].append(dict(guard=name,error=repr(error),traceback=traceback.format_exc()))
            save()
    assert all(state[name] for name in ['sources_match','tools_match','images_match'])
    assert state['comparison_complete']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observer', required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    out = root/'.test_output/private-value-pair'
    assert not (out/'result.json').exists()
    out.mkdir(parents=True, exist_ok=True)
    state = dict(product=PRODUCT, observer=args.observer, order=ORDER, commands=[], samples=[],
                 terminal=False, comparison_complete=False, measured_benefit_accepted=False,
                 original_command_seconds=300, original_shadow_seconds=10, adopted=False, release_accepted=False,
                 path_asymmetry='I use a nested disabled checkout; path lengths and debug paths differ.',
                 interpretation='I report three samples per role, not statistical proof or Stage2/platform acceptance.')
    guard.save(out/'result.json', state)
    try:
        measure(args, root, out, state)
    except BaseException as error:
        state['failure'] = dict(error=repr(error),traceback=traceback.format_exc(),label=state.get('failing_label'))
        raise
    finally:
        state['terminal'] = True
        guard.save(out/'result.json', state)


if __name__ == '__main__':
    main()
