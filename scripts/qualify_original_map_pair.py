#!/usr/bin/env python3
"""I execute my exact original two-role, five-route,24-report comparison."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from install_host_artifacts import declared_artifacts
from prepare_original_map_pair import (BOOTSTRAP_SHA, CORPUS_SHA, PRODUCER_REV, PRODUCER_SHA, reconstruct,
                                       require, sha)

FIXTURES = {'baseline': 'af39c6d8c4b605424ea81a82adcc45a7c951a444d72ce8869bf8bc8616fe61fe',
            'candidate': '6651f6954614c290dc403d0fe18eedfd97330b6faa1eaff0723e5774730c3ee3'}
PROVIDERS = ['nanoc_c', 'nano_virt', 'nano_vm', 'nvm2c', 'nanoisa',
             'nano_aot_runtime.o', 'nano_as_capture.so']
FORBIDDEN_ENV = ['NANO_SHADOW_TIMEOUT_SECONDS', 'NANO_CC', 'NANO_CFLAGS',
                 'NANO_LDFLAGS', 'CMD_TIMEOUT', 'NANO_NATIVE_SHADOW_SOURCE_COMPILER',
                 'NANO_COMPILER_PHASE_RECORDER', 'ASAN_OPTIONS', 'UBSAN_OPTIONS',
                 'LSAN_OPTIONS', 'LD_PRELOAD', 'LD_LIBRARY_PATH', 'LDFLAGS']


def digest(path):
    return sha(Path(path).read_bytes())


def snapshot(paths):
    return {str(p): digest(p) for p in paths}


def admission(output, label):
    locations = [Path.cwd(), Path(tempfile.gettempdir()),
                 Path(os.environ['RUNNER_TEMP']), Path('/var/cache/apt')]
    disks = []
    for location in locations:
        usage = shutil.disk_usage(location)
        disks.append(dict(path=str(location), free=usage.free, total=usage.total))
    memory = {line.split(':')[0]: int(line.split()[1]) * 1024
              for line in Path('/proc/meminfo').read_text().splitlines()
              if line.startswith(('MemTotal:', 'MemAvailable:'))}
    report = dict(disks=disks, memory=memory, cpus=os.cpu_count())
    (output / ('admission-' + label + '.json')).write_text(json.dumps(report, indent=2) + '\n')
    require(all(r['free'] >= 20 * 1024**3 and r['free'] / r['total'] >= .10
                for r in disks), 'I require20GiB and10 percent disk headroom.')
    require(memory['MemAvailable'] / memory['MemTotal'] > .10,
            'I require10 percent available memory.')


def qualify(repo, prepared, output):
    require(not output.exists(), 'I require a fresh qualification directory.')
    output.mkdir(parents=True)
    state = dict(terminal=False, commands=[], roles={}, ordinary_seconds=10,
                 build_seconds=600, run_seconds=60, new_bootstrap=False,
                 paired_five_routes_accepted=False, current_producer_accepted=False,
                 release_accepted=False)
    guarded = {}
    cleanup = None

    def save():
        (output / 'result.json').write_text(json.dumps(state, indent=2) + '\n')

    def guard(paths):
        for p in paths:
            p = Path(p).resolve(strict=True)
            value = digest(p)
            require(str(p) not in guarded or guarded[str(p)] == value,
                    'my already guarded input changed: ' + str(p))
            guarded[str(p)] = value
        state['inputs_before'] = guarded.copy()
        save()

    def command(label, argv, root, env, build=False):
        admission(output, label)
        row = dict(number=len(state['commands']) + 1, label=label,
                   argv=list(map(str, argv)), cwd=str(root), timeout=600 if build else 60)
        state['commands'].append(row)
        save()
        started = time.monotonic()
        p = subprocess.Popen(row['argv'], cwd=root, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             start_new_session=True)
        row['pid'] = p.pid
        save()
        try:
            out, err = p.communicate(timeout=row['timeout'])
        except BaseException:
            row['interrupted_or_timed_out'] = True
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(timeout=10)
            row['timeout_cleanup'] = cleanup.cleanup()
            out, err = p.communicate(timeout=10)
            raise
        finally:
            row.update(exit=p.returncode, seconds=time.monotonic() - started)
            row['cleanup'] = cleanup.cleanup()
            # communicate retains timeout output after the owned session is reaped.
            if 'out' in locals():
                for stream, raw in [('stdout', out), ('stderr', err)]:
                    (output / ('command-%03d.' % row['number'] + stream)).write_bytes(raw)
                    row[stream + '_sha256'] = sha(raw)
            save()
        require(row['exit'] == 0 and not row.get('interrupted_or_timed_out') and
                not row['cleanup']['remaining'] and not row['cleanup']['records'],
                'my command failed: ' + label)
        return out, err

    def product_hosts(binary):
        declarations = declared_artifacts(binary.read_bytes())
        records = {}
        for expected, paths in declarations.items():
            for name in sorted(paths):
                source = Path(name)
                require(digest(source) == expected, 'my generated native host differs: ' + name)
                guard([source])
                dest = output / 'selected-hosts' / expected
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    shutil.copy2(source, dest)
                require(digest(dest) == expected, 'my retained generated host differs.')
                guard([dest])
                records[name] = dict(sha256=expected, retained=str(dest.relative_to(output)))
        state.setdefault('product_hosts', {})[str(binary)] = records
        save()

    save()
    try:
        require(sys.platform.startswith('linux'), 'I require my admitted Linux worker.')
        require(not any(key.startswith('NANO_') for key in os.environ),
                'I require the ordinary product environment without NANO overrides.')
        for key in FORBIDDEN_ENV:
            require(key not in os.environ, 'I preserve the original environment: ' + key)
        require(subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=repo).returncode == 0,
                'my tracked consumer source differs from its Git revision.')
        for name in ['src/main.c', 'src/nanovirt/shadow_runner.c']:
            require('nl_shadow_timeout_seconds(10)' in (repo / name).read_text(),
                    'my C consumer ordinary shadow default changed: ' + name)
        meta = json.loads((prepared / 'prepared.json').read_text())
        receipt_raw = (prepared / 'producer/bootstrap.json').read_bytes()
        require(sha(receipt_raw) == BOOTSTRAP_SHA, 'my admitted bootstrap receipt changed.')
        receipt = json.loads(receipt_raw)
        require(meta['producer_revision'] == PRODUCER_REV and
                meta['producer_hosts'] == receipt['hosts'] and
                meta['producer_root'] == receipt['root'], 'my admitted producer metadata changed.')
        original = reconstruct(repo)
        for name, raw in original.items():
            require((prepared / name).read_bytes() == raw, 'my prepared original changed: ' + name)
        for name, record in meta['files'].items():
            p = prepared / name
            require(p.is_file() and p.stat().st_size == record['bytes'] and
                    digest(p) == record['sha256'], 'my prepared input changed: ' + name)
        require(digest(prepared / 'producer/nanoc_stage2') == PRODUCER_SHA,
                'my genuine producer changed.')
        # My producer embeds absolute hash-qualified library paths. I restore only
        # absent paths, or accept identical existing bytes; I never replace a host.
        require(repo == Path(meta['producer_root']), 'my producer requires its original root.')
        hosts = []
        for absolute, expected in meta['producer_hosts'].items():
            dest = Path(absolute)
            require(dest.is_relative_to(repo / 'obj/module_cache'), 'my host path escapes cache.')
            raw = (prepared / 'hosts' / dest.relative_to(repo)).read_bytes()
            require(sha(raw) == expected, 'my prepared host changed.')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with dest.open('xb') as stream:
                    stream.write(raw)
            require(digest(dest) == expected, 'my host path already contains different bytes.')
            hosts.append(dest)
        producer = prepared / 'producer/nanoc_stage2'
        producer.chmod(0o755)
        spec = importlib.util.spec_from_file_location(
            'original_map_pair_cleanup', prepared / 'original/baseline/owned_cleanup.py')
        cleanup = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cleanup)
        require(cleanup.enable(), 'my original owned cleanup is unavailable.')
        compiler = shlex.split(os.environ.get('CC', 'cc'))
        selected = []
        state['compiler_tool_queries'] = []
        for name in ['as', 'ld', 'cc1', 'collect2']:
            argv = [*compiler, '-print-prog-name=' + name]
            actual = subprocess.check_output(argv, cwd=repo, text=True, timeout=60).strip()
            state['compiler_tool_queries'].append(dict(argv=argv, stdout=actual, timeout=60))
            selected.append(actual)
        tools = [Path(shutil.which(x)).resolve(strict=True)
                 for x in [compiler[0], *selected, 'make', 'python3']]
        state['selected_tools'] = {}
        for index, tool in enumerate(tools):
            dest = output / 'selected-tools' / (str(index) + '-' + tool.name)
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(tool, dest)
            require(digest(dest) == digest(tool), 'my retained selected tool differs.')
            guard([tool, dest])
            state['selected_tools'][str(tool)] = dict(sha256=digest(tool),
                                                      retained=str(dest.relative_to(output)))
        state.update(consumer_revision=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
            producer_revision=meta['producer_revision'], producer_sha256=PRODUCER_SHA,
            producer_emitter_accepted=False, compiler=compiler)
        tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=repo).decode().split('\0')
        sources = [Path(name) for name in tracked if name and
                   not name.startswith('docs/evidence/') and (repo / name).is_file()]
        guard([repo / p for p in sources] + [repo / 'bin' / n for n in PROVIDERS] +
              tools + hosts + [repo / 'modules/index.json', prepared / 'prepared.json'] +
              [prepared / n for n in meta['files']])
        state['source_tree_sha256'] = sha(subprocess.check_output(
            ['git', 'ls-tree', '-r', 'HEAD'], cwd=repo))
        cases = json.loads((prepared / 'original/cases.json').read_text())['cases']
        require(sha((prepared / 'original/cases.json').read_bytes()) == CORPUS_SHA and
                len(cases) == 24, 'my complete corpus changed.')
        for role in ['baseline', 'candidate']:
            admission(output, role + '-setup')
            directory = output / role
            root = directory / 'source'
            root.mkdir(parents=True)
            for relative in sources:
                dest = root / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(repo / relative, dest)
            shutil.copy2(prepared / ('original/' + role + '.nano'), root / 'src_nano/typecheck.nano')
            for name in PROVIDERS:
                dest = root / 'bin' / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(repo / 'bin' / name, dest)
            (root / 'modules/index.json').write_bytes((repo / 'modules/index.json').read_bytes())
            products = directory / 'products'
            products.mkdir()
            tmp = directory / 'tmp'
            tmp.mkdir()
            fixture = directory / 'fixture.nano'
            fixture.write_bytes((root / 'src_nano/typecheck.nano').read_bytes() +
                                (prepared / 'original/harness.nano').read_bytes())
            require(digest(fixture) == FIXTURES[role], 'my exact original fixture changed.')
            binding = json.loads((prepared / 'original/binding.json').read_text())
            require(digest(root / 'src_nano/typecheck.nano') == binding[role + '_file_sha256'],
                    'my original typechecker overlay changed.')
            guard([root / p for p in sources] + [root / 'bin' / n for n in PROVIDERS] +
                  [fixture, root / 'modules/index.json'])
            native_spec = importlib.util.spec_from_file_location(
                'original_map_pair_native_' + role, root / 'tests/native_process.py')
            native_process = importlib.util.module_from_spec(native_spec)
            native_spec.loader.exec_module(native_process)
            link_flags = native_process.native_link_flags()
            env = dict(os.environ, NANOLANG_ROOT=str(root), TMPDIR=str(tmp))
            row = dict(reports=[], controls=[], accepted=False, native_link_flags=link_flags,
                       fixture_sha256=digest(fixture), typechecker_sha256=digest(root / 'src_nano/typecheck.nano'))
            state['roles'][role] = row
            save()
            native = products / 'c-seed-native'
            module = products / 'c-producer.nvm'
            source_module = products / 'nanolang-producer.nvm'
            command(role + '-c-seed-build', [root / 'bin/nanoc_c', fixture, '-o', native], root, env, True)
            guard([native])
            product_hosts(native)
            command(role + '-c-producer-build', [root / 'bin/nano_virt', fixture, '--emit-nvm', '-o', module], root, env, True)
            guard([module])
            command(role + '-c-producer-verify', [root / 'bin/nano_vm', '--verify-only', module], root, env)
            routes = [('c-seed-native', [native]),
                      ('c-producer-nanoisa-vm', [root / 'bin/nano_vm', module, '--'])]

            def sanitized(label, input_module):
                source = products / (label + '.c')
                binary = products / (label + '.native')
                command(role + '-' + label + '-translation',
                        [root / 'bin/nvm2c', input_module, '-o', source], root, env, True)
                guard([source])
                command(role + '-' + label + '-sanitized-build',
                        [*compiler, '-std=c11', '-O1', '-g', '-fsanitize=address,undefined',
                         '-fno-sanitize-recover=all', source, root / 'bin/nano_aot_runtime.o',
                         '-lm', '-ldl', '-Wl,--export-dynamic',
                         *link_flags, '-o', binary], root, env, True)
                guard([binary])
                product_hosts(binary)
                return [binary]

            routes.append(('c-producer-sanitized-native', sanitized('c-producer', module)))
            command(role + '-nanolang-producer-build',
                    [producer, fixture, '--emit-nvm', '-o', source_module], root, env, True)
            guard([source_module])
            command(role + '-nanolang-producer-verify',
                    [root / 'bin/nano_vm', '--verify-only', source_module], root, env)
            routes.extend([('nanolang-producer-nanoisa-vm', [root / 'bin/nano_vm', source_module, '--']),
                           ('nanolang-producer-sanitized-native', sanitized('nanolang-producer', source_module))])
            require(len(routes) == 5, 'I require all five original routes.')
            guard([module, source_module] + [p for p in products.iterdir() if p.is_file()])
            for name, prefix in routes:
                out, err = command(role + '-' + name + '-controls', prefix, root, env)
                require(out == b'SCOPE-COPY-OK\n', 'my original entry assertions failed.')
                row['controls'].append(dict(route=name, command=len(state['commands'])))
                save()
            for index, case in enumerate(cases):
                path = directory / ('case-%02d.nano' % index)
                path.write_bytes(bytes.fromhex(case['source_hex']))
                guard([path])
                for name, prefix in routes:
                    out, err = command(role + '-' + name + '-report-%02d' % index,
                                       [*prefix, path], root, env)
                    require(out == case['expected'].encode(),
                            'my exact original report differs: ' + role + '/' + name + '/' + str(index))
                    row['reports'].append(dict(index=index, route=name,
                                              source_sha256=digest(path), report_sha256=sha(out),
                                              stderr_sha256=sha(err),
                                              command=len(state['commands'])))
                    save()
            require(len(row['reports']) == 120 and len(row['controls']) == 5,
                    'my complete original role is incomplete.')
            row['accepted'] = True
            save()
        state['all_routes_completed'] = True
    except BaseException as error:
        state['exception'] = repr(error)
        (output / 'exception.log').write_text(traceback.format_exc())
        raise
    finally:
        state['inputs_after'] = {p: digest(p) if Path(p).is_file() else None for p in guarded}
        state['all_guards_match'] = state['inputs_after'] == guarded
        state['owned_cleanup'] = cleanup.cleanup() if cleanup else None
        state['paired_five_routes_accepted'] = bool(
            state.get('all_routes_completed') and state['all_guards_match'] and
            state['owned_cleanup'] and not state['owned_cleanup']['remaining'] and
            not state['owned_cleanup']['records'] and not state.get('exception'))
        state['terminal'] = True
        save()
        require(state['paired_five_routes_accepted'], 'my original full comparison is incomplete.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--admission-only', action='store_true')
    parser.add_argument('--admission-label', default='worker')
    args = parser.parse_args()
    if args.admission_only:
        args.output.mkdir(parents=True, exist_ok=True)
        admission(args.output, args.admission_label)
    else:
        if args.prepared is None:
            parser.error('I require --prepared for product qualification.')
        qualify(args.repo.resolve(), args.prepared.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
