#!/usr/bin/env python3
"""I compare fixed, alternating source creations without replacing release gates."""
import argparse
from contextlib import nullcontext
import ctypes
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
ORDER = ('original', 'modified', 'modified', 'original', 'original', 'modified')
PROVIDERS = ('bin/nanoisa', 'bin/nano_vm', 'bin/nvm2c', 'bin/nanoc_c',
             'bin/nano_virt', 'bin/nano_aot_runtime.o')
FACTORY_FILES = ('tests/test_bstring_source_vm.py', 'tests/test_bstring_vm_contracts.py',
                 'tests/test_numeric_builtin_selection.py', 'tests/native_process.py',
                 'scripts/diagnose_bstring_contracts.py')


def digest(path):
    with Path(path).open('rb') as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
        return value.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')



@lru_cache(maxsize=1)
def clone_operation():
    library = ctypes.CDLL('/usr/lib/libSystem.B.dylib', use_errno=True)
    operation = library.clonefile
    operation.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    operation.restype = ctypes.c_int
    return operation


def clone_file(source, destination):
    if clone_operation()(os.fsencode(source), os.fsencode(destination), 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def git_tree(repository, revision):
    raw = subprocess.check_output(['git', 'ls-tree', '-rz', '--full-tree', revision], cwd=repository)
    result = {}
    for entry in raw.split(b'\0'):
        if entry:
            header, path = entry.split(b'\t', 1)
            result[os.fsdecode(path)] = tuple(header.decode().split())
    return result


def prepare_worktree(repository, root, revision):
    if sys.platform != 'darwin':
        subprocess.run(['git', 'worktree', 'add', '--detach', str(root), revision], cwd=repository, check=True)
        return {'mode': 'ordinary full checkout'}
    subprocess.run(['git', 'worktree', 'add', '--detach', '--no-checkout', str(root), revision],
                   cwd=repository, check=True)
    subprocess.run(['git', 'read-tree', revision], cwd=root, check=True)
    baseline, reference = git_tree(repository, revision), git_tree(repository, 'HEAD')
    changed, cloned, links = [], 0, 0
    for name, entry in baseline.items():
        target, source = root/name, repository/name
        target.parent.mkdir(parents=True, exist_ok=True)
        mode, kind, _ = entry
        if mode == '160000':
            target.mkdir(exist_ok=True)  # I match checkout's uninitialized submodule directories.
        elif entry != reference.get(name):
            changed.append(name)
        elif kind == 'blob' and mode == '120000' and source.is_symlink():
            target.symlink_to(os.readlink(source))
            links += 1
        elif kind == 'blob' and mode in ('100644', '100755') and source.is_file() and not source.is_symlink():
            clone_file(source, target)
            if source.stat().st_ino == target.stat().st_ino:
                raise RuntimeError('I refuse shared writable file inodes.')
            if bool(target.stat().st_mode & 0o111) != (mode == '100755'):
                raise RuntimeError('I refuse changed executable modes.')
            cloned += 1
        else:
            changed.append(name)
    if changed:
        subprocess.run(['git', 'checkout-index', '--force', '-z', '--stdin'], cwd=root,
                       input=b''.join(os.fsencode(name)+b'\0' for name in changed), check=True)
    return {'mode': 'complete tracked tree with independent copy-on-write files',
            'tracked_entries': len(baseline), 'cloned_files': cloned,
            'copied_links': links, 'materialized_from_exact_git_index': len(changed)}


def shared_inputs(root):
    paths = list((root/'src_nano').rglob('*.nano'))
    paths += list((root/'modules').rglob('*.nano'))
    paths += [root/p for p in FACTORY_FILES]
    return {str(p.relative_to(root)): digest(p) for p in sorted(set(paths))}


def require_same_inputs(original, modified):
    left, right = shared_inputs(original), shared_inputs(modified)
    if left != right:
        changed = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
        raise ValueError('I refuse different comparison inputs: ' + ', '.join(changed))
    return left


def health(output, label):
    disks = []
    cache = Path.home()/'Library/Caches/Homebrew' if sys.platform == 'darwin' else Path('/var/cache/apt')
    for location in (ROOT, Path.home(), Path(tempfile.gettempdir()),
                     Path(os.environ.get('RUNNER_TEMP', tempfile.gettempdir())), cache):
        existing = location
        while not existing.exists():
            existing = existing.parent
        usage = shutil.disk_usage(existing)
        disks.append({'path': str(location), 'free': usage.free, 'total': usage.total})
    if sys.platform == 'darwin':
        raw = subprocess.check_output(['vm_stat'], text=True, timeout=20)
        pages = {line.split(':')[0]: int(line.split(':')[1].strip().rstrip('.'))
                 for line in raw.splitlines()[1:] if ':' in line}
        page_size = int(subprocess.check_output(['sysctl', '-n', 'hw.pagesize'], text=True, timeout=20))
        total = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True, timeout=20))
        available = page_size * sum(pages.get(k, 0) for k in ('Pages free', 'Pages inactive', 'Pages speculative'))
    else:
        memory = {line.split(':')[0]: int(line.split()[1])*1024
                  for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.startswith(('MemTotal:', 'MemAvailable:'))}
        total, available = memory['MemTotal'], memory['MemAvailable']
    report = {'time_ns': time.time_ns(), 'cpus': os.cpu_count(), 'load_average': os.getloadavg(),
              'disks': disks, 'memory': {'total': total, 'available': available}}
    write(output/'health'/f'{label}.json', report)
    if any(d['free'] < 20*1024**3 or d['free']/d['total'] < .10 for d in disks):
        print('I hold comparison builds for disk pressure and inspect cleanup candidates.', flush=True)
        candidates = [p for p in (ROOT/'obj', ROOT/'bin', ROOT/'.test_output',
                      Path.home()/'.worktrees/nanolang', cache) if p.exists()]
        try:
            inspected = subprocess.run(['du', '-sk', *map(str, candidates)],
                capture_output=True, text=True, timeout=20)
            investigation = {'argv': ['du', '-sk', *map(str, candidates)],
                'returncode': inspected.returncode, 'stdout': inspected.stdout,
                'stderr': inspected.stderr, 'deleted': False}
        except subprocess.TimeoutExpired:
            investigation = {'status': 'unknown: bounded size inspection timed out', 'deleted': False}
        write(output/'health'/f'{label}-cleanup-candidates.json', investigation)
        raise RuntimeError('I hold comparison builds for insufficient disk headroom.')
    if available/total <= .10:
        raise RuntimeError('I hold comparison builds for memory pressure.')


def process_snapshot(root_pid, timeout):
    """I retain only one owned process tree, with explicit observation bounds."""
    started = time.monotonic()
    result = subprocess.run(['ps', '-ww', '-axo', 'pid=,ppid=,stat=,lstart=,comm='],
                            capture_output=True, text=True, timeout=timeout, check=True)
    finished = time.monotonic()
    rows = {}
    for line in result.stdout.splitlines():
        fields = line.split(None, 8)
        if len(fields) != 9:
            raise RuntimeError('I require complete process identities for phase observation.')
        pid, parent = map(int, fields[:2])
        rows[pid] = {'pid': pid, 'ppid': parent, 'status': fields[2],
                     'started': ' '.join(fields[3:8]), 'command_name': fields[8]}
    selected = {root_pid} if root_pid in rows else set()
    while True:
        expanded = selected | {pid for pid, row in rows.items() if row['ppid'] in selected}
        if expanded == selected:
            break
        selected = expanded
    return {'started_monotonic': started, 'finished_monotonic': finished,
            'root_pid': root_pid, 'root_seen': root_pid in selected,
            'processes': [rows[pid] for pid in sorted(selected)]}


def command(argv, cwd, log, env, timeout, *, observe_processes=False):
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    observation_path = log.with_suffix('.processes.jsonl')
    observations, observer_seconds = 0, 0.0
    with log.open('wb') as stream, (observation_path.open('w') if observe_processes
                                   else nullcontext()) as observation:
        child = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if not observe_processes:
                code = child.wait(timeout=timeout)
            else:
                deadline = started + timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    try:
                        snapshot = process_snapshot(child.pid, min(5, remaining))
                    except Exception as error:
                        observation.write(json.dumps({'observation_failed': True,
                            'error_type': type(error).__name__, 'root_pid': child.pid})+'\n')
                        observation.flush()
                        raise
                    observation.write(json.dumps(snapshot)+'\n')
                    observation.flush()
                    observations += 1
                    observer_seconds += snapshot['finished_monotonic']-snapshot['started_monotonic']
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(argv, timeout)
                    try:
                        code = child.wait(timeout=min(.2, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        pass
        except BaseException:
            # I let the factory's native-process wrapper reap its separate C session.
            try:
                os.killpg(child.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait(timeout=10)
            raise
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    record = {'argv': list(map(str, argv)), 'cwd': str(cwd), 'returncode': code,
            'wall_seconds': time.monotonic()-started,
            'child_user_seconds': after.ru_utime-usage.ru_utime,
            'child_system_seconds': after.ru_stime-usage.ru_stime}
    if observe_processes:
        record['process_observation'] = {'path': str(observation_path), 'snapshots': observations,
            'wait_interval_seconds': .2, 'snapshot_wall_seconds': observer_seconds,
            'scope': 'I record process presence within snapshot bounds, not exact CPU time. command_name is ps comm, not an independently resolved executable image. Observer ps costs remain included in child resource totals.'}
    return record


def shadow_trace(text, root):
    events = [json.loads(m.group()) for m in re.finditer(
        r'\{"event":"shadow-(?:start|complete)"[^\n]*?\}', text)]
    starts = [e for e in events if e['event'] == 'shadow-start']
    ends = [e for e in events if e['event'] == 'shadow-complete']
    identity = lambda e: (e['name'], e['source'], e['line'])
    if list(map(identity, ends)) != list(map(identity, starts[:len(ends)])) or len(ends) > len(starts):
        raise ValueError('I refuse unpaired shadow completion events.')
    return {'starts': len(starts), 'completes': len(ends),
            'failures': sum(e['failures'] for e in ends),
            'summed_body_seconds': sum(e['elapsed_seconds'] for e in ends),
            'selection_prefix': [(e['name'], e['source'].replace(str(root)+'/', ''), e['line'])
                                 for e in starts]}



def check_selection(prefix, full_selection, selection, succeeded):
    common = min(len(selection), len(prefix))
    if selection[:common] != prefix[:common]:
        raise ValueError('I refuse a changed selected shadow order.')
    if succeeded:
        if full_selection is not None and selection != full_selection:
            raise ValueError('I refuse a shorter or different successful shadow selection.')
        full_selection = selection
    if full_selection is not None and prefix != full_selection[:len(prefix)]:
        raise ValueError('I refuse a completed selection shorter than an earlier observed prefix.')
    if full_selection is not None and selection != full_selection[:len(selection)]:
        raise ValueError('I refuse a selection outside the completed original selection.')
    return (selection if len(selection) > len(prefix) else prefix), full_selection


def shadow_phases(text, succeeded, expected_deadline=None):
    events, refusals = [], []
    for line in text.splitlines():
        offset = line.find('{"event":"cseed-shadow-phase"')
        if offset < 0:
            continue
        try:
            events.append(json.loads(line[offset:]))
        except ValueError:
            refusals.append('I retain an incomplete or malformed phase record.')
    order = ['dispatch-start', 'report-start', 'report-returned', 'dispatch-returned',
             'completion-written', 'flush-start', 'flush-end']
    if not events:
        return {'events': [], 'valid': False, 'refusals': [*refusals, 'I have no phase observations.']}
    try:
        if events[-1]['phase'] != 'supervisor-status' or sum(e['phase']=='supervisor-status' for e in events) != 1:
            raise ValueError('I require one final supervisor outcome.')
        status, children = events[-1], events[:-1]
        if [e['phase'] for e in children] != order[:len(children)]:
            raise ValueError('I require a contiguous child phase prefix.')
        if any(type(status[key]) is not bool for key in ('reaped', 'completed', 'parent_timeout', 'clock_failure', 'parent_start_clock_ok')):
            raise ValueError('I require boolean supervision states.')
        if any(type(status[key]) is not int for key in ('child_pid', 'wait_result', 'wait_status', 'signal', 'exit_code', 'deadline_seconds')):
            raise ValueError('I require integer wait and deadline states.')
        if not 1 <= status['deadline_seconds'] <= 300 or (expected_deadline is not None and status['deadline_seconds'] != expected_deadline):
            raise ValueError('I refuse a changed observation deadline.')
        stamps = []
        for event in events:
            if event['clock_ok'] is not True or type(event['pid']) is not int or event['pid'] <= 0:
                raise ValueError('I require measured process identities.')
            seconds, nanos = event['monotonic_seconds'], event['monotonic_nanoseconds']
            if type(seconds) is not int or type(nanos) is not int or seconds < 0 or not 0 <= nanos < 10**9:
                raise ValueError('I require valid monotonic timestamps.')
            stamps.append(seconds*10**9+nanos)
        if stamps != sorted(stamps):
            raise ValueError('I refuse reversed phase timestamps.')
        start_seconds, start_nanos = status['parent_start_seconds'], status['parent_start_nanoseconds']
        if (not status['parent_start_clock_ok'] or type(start_seconds) is not int or type(start_nanos) is not int or
                start_seconds < 0 or not 0 <= start_nanos < 10**9 or start_seconds*10**9+start_nanos > stamps[-1]):
            raise ValueError('I require the measured original parent timer origin.')
        if status['pid'] == status['child_pid'] or any(e['pid'] != status['child_pid'] for e in children):
            raise ValueError('I require the actual child and parent identities.')
        if not status['reaped'] or status['wait_result'] != status['child_pid']:
            raise ValueError('I require a reaped child outcome.')
        raw = status['wait_status']
        if not (os.WIFEXITED(raw) or os.WIFSIGNALED(raw)):
            raise ValueError('I require a terminal wait state.')
        if (status['signal'] != (os.WTERMSIG(raw) if os.WIFSIGNALED(raw) else 0) or
                status['exit_code'] != (os.WEXITSTATUS(raw) if os.WIFEXITED(raw) else -1)):
            raise ValueError('I refuse contradictory raw wait status.')
        if succeeded and (len(children) != len(order) or not status['completed'] or
                          status['parent_timeout'] or status['clock_failure'] or
                          status['signal'] or status['exit_code']):
            raise ValueError('I refuse an incomplete successful child observation.')
    except (KeyError, TypeError, ValueError) as error:
        refusals.append(str(error))
    return {'events': events, 'valid': not refusals, 'refusals': refusals,
            'scope': 'I retain monotonic phase and wait observations; event counts alone neither locate an earlier unobserved delay nor qualify release.'}


def run(output, baseline, *, observe_processes=False, observe_shadow_phases=False):
    if not re.fullmatch('[0-9a-f]{40}', baseline):
        raise ValueError('I require a full lowercase baseline commit SHA.')
    if os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS') not in (None, '10'):
        raise ValueError('I require the unchanged ten-second shadow limit.')
    if 'NANO_SHADOW_PHASE_TRACE' in os.environ and not observe_shadow_phases:
        raise ValueError('I require explicit phase-observation mode for the inherited flag.')
    if (output/'plan.json').exists():
        raise ValueError('I refuse to overwrite an existing comparison.')
    sys.path.insert(0, str(ROOT))
    from tests.native_process import native_compile_timeout
    native_budget = native_compile_timeout()
    candidate = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    parent = Path.home()/'.worktrees/nanolang'
    parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix='cseed-profile-', dir=parent))
    roots = {name: workspace/name for name in ('original', 'modified')}
    plan = {'scope': 'I measure first source creations; I do not replace complete component/platform/release qualification.',
            'baseline': baseline, 'candidate': candidate, 'order': ORDER, 'worktrees': {k: str(v) for k,v in roots.items()},
            'shadow_timeout_seconds': 10, 'native_build_budget': native_budget,
            'native_lifecycle_admitted': False, 'fresh_stages_qualified': False}
    if observe_processes:
        plan['process_observation'] = {'wait_interval_seconds': .2,
            'observer_sha256': digest(__file__),
            'scope': 'I observe only actual factory descendants without wrapping or changing tools, inputs, cache keys, selections or deadlines. Observed presence is not exact CPU time; all original attempts remain separate evidence.'}
    if observe_shadow_phases:
        plan['shadow_phase_observation'] = {'environment': 'NANO_SHADOW_PHASE_TRACE=1',
            'scope': 'I enable phase records where implemented in each pinned compiler. Optional writes perturb timing; this is boundary diagnosis, not performance or release acceptance.'}
    write(output/'plan.json', plan)
    base_env = dict(os.environ, NANO_SHADOW_TRACE='1', NANO_NVM2C_SHAPE_TRACE='1',
                    NANO_STRING_OPERAND_COMPILERS='nanoc_c,nano_virt',
                    NANO_PRINT_STATEMENT_COMPILERS='nanoc_c,nano_virt',
                    NANO_EMPTY_RECORD_PROVIDERS='nanoc_c,nano_virt',
                    NANO_NUMERIC_PROVIDERS='nano_virt',
                    NANO_MAP_CONTEXT_PROVIDERS='nanoc_c,nano_virt')
    if observe_shadow_phases:
        base_env['NANO_SHADOW_PHASE_TRACE'] = '1'
    records, providers, environments = {}, {}, {}
    checkouts = {}
    for name, revision in (('original', baseline), ('modified', candidate)):
        checkouts[name] = prepare_worktree(ROOT, roots[name], revision)
        write(output/'checkouts.json', checkouts)
    common = require_same_inputs(roots['original'], roots['modified'])
    write(output/'shared-inputs.json', common)
    cc = os.environ.get('CC', 'cc')
    tool = Path(shutil.which(cc) or cc).resolve(strict=True)
    tool_hash = digest(tool)
    version = subprocess.check_output([cc, '--version'], text=True, timeout=20)
    write(output/'compiler.json', {'path': str(tool), 'sha256': tool_hash, 'version': version,
                                  'environment': {k: os.environ[k] for k in ('CC','CFLAGS','CPPFLAGS','LDFLAGS','CMD_TIMEOUT','DEVELOPER_DIR','SDKROOT') if k in os.environ}})
    for name, root in roots.items():
        health(output, 'before-build-'+name)
        env = dict(base_env, NANOLANG_SELFHOST_COMPILER=str(root/'bin/nano_virt'), NANO_NATIVE_TEST_CC=cc)
        environments[name] = env
        argv = ['make', '-f', 'Makefile.gnu', '-j2', 'CC='+cc, 'nanoisa_dump', 'nano_vm',
                'nvm2c', 'bin/nanoisa', 'bin/nanoc_c', 'nano_virt', 'nvm2c-runtime']
        records[name] = command(argv, root, output/'builds'/f'{name}.log', env, 1500)
        write(output/'builds.json', records)
        if records[name]['returncode']:
            raise RuntimeError('I require both actual C providers to build.')
        if shared_inputs(root) != common:
            raise RuntimeError('I refuse source inputs changed by provider creation.')
        providers[name] = {p: digest(root/p) for p in PROVIDERS}
        providers[name]['src/runtime/gc.c'] = digest(root/'src/runtime/gc.c')
        providers[name]['src/runtime/gc.h'] = digest(root/'src/runtime/gc.h')
        destination = output/'providers'/name
        destination.mkdir(parents=True)
        shutil.copy2(root/'bin/nanoc_c', destination/'nanoc_c')
        if digest(destination/'nanoc_c') != providers[name]['bin/nanoc_c']:
            raise RuntimeError('I refuse a changed copied provider.')
    write(output/'providers-before.json', providers)
    samples, prefix, full_selection = [], [], None
    for index, name in enumerate(ORDER, 1):
        health(output, f'before-sample-{index:02}')
        root = roots[name]
        factory = root/'.test_output/bstring-source-compiler'
        prior = set(factory.iterdir()) if factory.exists() else set()
        if digest(tool) != tool_hash:
            raise RuntimeError('I refuse a changed host compiler.')
        result = command([sys.executable, Path(__file__).resolve(), 'sample', str(root)], root,
                         output/'samples'/f'{index:02}-{name}.log', environments[name], native_budget + 60,
                         observe_processes=observe_processes)
        created = set(factory.iterdir())-prior
        if len(created) != 1:
            raise RuntimeError('I require exactly one actual factory attempt per planned sample.')
        evidence = created.pop()
        copied = output/'samples'/f'{index:02}-{name}'
        shutil.copytree(evidence, copied)
        inputs = json.loads((evidence/'inputs.json').read_text())
        if inputs['before'] != inputs['after'] or shared_inputs(root) != common:
            raise RuntimeError('I refuse changed factory inputs.')
        for path, value in providers[name].items():
            if digest(root/path) != value:
                raise RuntimeError('I refuse a changed provider or runtime input.')
        trace = shadow_trace((evidence/'source-build.stderr').read_text(), root)
        selection = trace['selection_prefix']
        completed = result['returncode'] == 0
        prefix, full_selection = check_selection(prefix, full_selection, selection, completed)
        if completed and (not trace['starts'] or trace['starts'] != trace['completes'] or trace['failures'] or
                          not inputs['product_before_run'] or
                          inputs['product_before_run'] != inputs['product_after_run']):
            raise RuntimeError('I refuse an incomplete successful source creation.')
        for path in evidence.rglob('*'):
            if path.is_file() and digest(path) != digest(copied/path.relative_to(evidence)):
                raise RuntimeError('I refuse changed copied evidence.')
        samples.append({'index': index, 'variant': name, 'process': result, 'creation_succeeded': completed,
                        'trace': trace, 'factory_directory': str(evidence), 'copied_directory': str(copied),
                        'product_sha256': inputs['product_before_run']})
        if observe_shadow_phases:
            samples[-1]['phase_observation'] = shadow_phases((evidence/'source-build.stderr').read_text(), completed, 10)
        summary = {'plan': plan, 'comparison_valid': False,
              'all_planned_samples_finished': len(samples)==len(ORDER),
              'all_creations_passed': all(s['creation_succeeded'] for s in samples), 'samples': samples}
        write(output/'summary.json', summary)
        print(json.dumps({'index': index, 'variant': name, 'creation_succeeded': completed,
                          'completes': trace['completes'], 'body_seconds': trace['summed_body_seconds']}), flush=True)
    after = {name: {p: digest(roots[name]/p) for p in paths} for name, paths in providers.items()}
    write(output/'providers-after.json', after)
    if after != providers:
        raise RuntimeError('I refuse changed providers after comparison.')
    if any(shared_inputs(root) != common for root in roots.values()):
        raise RuntimeError('I refuse changed inputs after comparison.')
    summary['comparison_valid'] = True
    if observe_shadow_phases:
        summary['phase_observation_valid'] = all(s['phase_observation']['valid'] for s in samples if s['variant']=='modified')
    write(output/'summary.json', summary)
    return int(any(not s['creation_succeeded'] for s in samples) or
               (observe_shadow_phases and not summary['phase_observation_valid']))


def require_emitter_delta(original, modified):
    required = {'src/env.c', 'src/main.c', 'src/runtime/shadow_timeout.h',
                'Makefile.gnu', 'tests/test_native_shadow_emitter.py',
                'tests/selfhost_shadow_emitter.nano'}
    if not required <= original.keys() or not required <= modified.keys():
        raise ValueError('I require every original native-emitter factory input.')
    changed = {n for n in original.keys() | modified.keys()
               if not n.startswith('docs/') and original.get(n) != modified.get(n)}
    if changed != {'src/env.c'}:
        raise ValueError('I require only the frozen interpreter-copy source delta.')


def require_emitter_environment(environment):
    if (environment.get('NANO_SHADOW_TIMEOUT_SECONDS') not in (None, '10') or
            any(n in environment for n in ('NANO_SHADOW_TRACE', 'NANO_SHADOW_PHASE_TRACE'))):
        raise ValueError('I require the ordinary ten-second emitter environment.')


def emitter_pair(output, baseline, candidate):
    """I compare only the exact first C-seed factory, not Bstring or Stage2."""
    import ci_selfhosted_compound_audit as guard
    import ci_shadow_cleanup_phases as phases
    import ci_darwin_shadow_lifecycle as lifecycle
    import ci_select_capture_clang as pins
    if sys.platform != 'darwin' or os.uname().machine != 'arm64':
        raise ValueError('I require my qualified native Darwin ARM64 worker.')
    if not all(re.fullmatch('[0-9a-f]{40}', s) for s in (baseline, candidate)):
        raise ValueError('I require both complete frozen product commit SHAs.')
    require_emitter_environment(os.environ)
    for n in ('GH_TOKEN', 'GITHUB_TOKEN', 'ACTIONS_RUNTIME_TOKEN', 'ACTIONS_ID_TOKEN_REQUEST_TOKEN'):
        os.environ.pop(n, None)
    parent = (ROOT/'.test_output/native-emitter-pair').resolve()
    if output != parent/'evidence' or (output/'plan.json').exists():
        raise ValueError('I require one new owned emitter comparison output.')
    output.mkdir(parents=True, exist_ok=True)
    roots = {n: parent/n for n in ('original', 'modified')}
    revisions = dict(original=baseline, modified=candidate)
    def sources(name):
        root = roots[name]
        if root != root.resolve() or subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip() != revisions[name]:
            raise ValueError('I refuse a different frozen product checkout.')
        guard.PRODUCT = revisions[name]
        return guard.source_guard(root)
    before = {n: sources(n) for n in roots}
    require_emitter_delta(before['original'], before['modified'])
    write(output/'sources-before.json', before)
    config = json.loads((ROOT/'.test_output/retirement/capture-toolchain.json').read_text())
    paths = {n: Path(shutil.which(n)).resolve(strict=True) for n in ('cc', 'make', 'python3', 'as', 'ld')}
    paths.update({'compiler-'+n: Path(r['path']) for n, r in config['tools'].items()})
    paths['sdk-settings'] = Path(config['sdk_root'])/'SDKSettings.json'
    def tools():
        return {n: dict(path=str(p), sha256=digest(p)) for n, p in paths.items()}
    tools_before = tools()
    if (config['sdk_root'] != str(pins.SDK) or config['sdk_version'] != pins.SDK_VERSION or
            tools_before['sdk-settings']['sha256'] != config['sdk_settings_sha256'] or
            paths['cc'] != Path(config['wrappers']['cc']['path']) or
            tools_before['cc']['sha256'] != config['wrappers']['cc']['sha256'] or
            paths['cc'].read_text() != pins.wrapper_source(Path(config['tools']['clang']['path'])) or
            os.environ.get('CC', 'cc') not in ('cc', str(paths['cc'])) or
            os.environ.get('SDKROOT') != config['sdk_root'] or
            os.environ.get('DEVELOPER_DIR') != config['developer_dir']):
        raise ValueError('I refuse a changed qualified SDK or compiler wrapper.')
    for n, expected in pins.PINS.items():
        if tools_before['compiler-'+n]['sha256'] != expected:
            raise ValueError('I refuse a changed qualified native tool.')
    write(output/'tools-before.json', tools_before)
    write(output/'capture-toolchain.json', config)
    (output/'selected-tools').mkdir()
    for n, p in paths.items():
        shutil.copyfile(p, output/'selected-tools'/n)
    plan = dict(observer=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                baseline=baseline, candidate=candidate, order=ORDER, factory='first-native-emitter-cseed',
                shadow_seconds=10, command_seconds=300, build_seconds=1500,
                qualification=False, complete_factory_accepted=False, release_accepted=False)
    write(output/'plan.json', plan)
    result = dict(plan=plan, builds={}, samples=[], terminal=False)
    images, environments = {}, {}
    try:
        for n, root in roots.items():
            health(output, 'before-build-'+n)
            directory = output/'builds'/n; directory.mkdir(parents=True)
            environments[n] = dict(os.environ, **phases.original_test_environment(root, directory))
            started = time.monotonic()
            lifecycle.captured(['make', '-f', 'Makefile.gnu', '-j2', 'CC='+environments[n]['CC'], 'bin/nanoc_c'],
                               directory, 'build', cwd=root, env=environments[n], timeout=1500)
            image = root/'bin/nanoc_c'; guard.native_image(image.read_bytes(), True)
            images[n] = digest(image); shutil.copyfile(image, directory/'nanoc_c')
            result['builds'][n] = dict(seconds=time.monotonic()-started, image_sha256=images[n])
        write(output/'images-before.json', images)
        for i, n in enumerate(ORDER):
            health(output, 'before-sample-'+str(i))
            directory = output/'samples'/(str(i)+'-'+n); directory.mkdir(parents=True)
            scratch = directory/'tmp'; scratch.mkdir()
            argv = [str(roots[n]/'bin/nanoc_c'), str(roots[n]/'tests/selfhost_shadow_emitter.nano'),
                    '-o', str(scratch/'nanoc_c')]
            started = time.monotonic(); code = 0; expired = False
            try:
                lifecycle.captured(argv, directory, 'factory', cwd=roots[n],
                                   env=dict(environments[n], TMPDIR=str(scratch)), timeout=300)
            except subprocess.CalledProcessError as error:
                code = error.returncode
            except subprocess.TimeoutExpired:
                code = None; expired = True
            seconds = time.monotonic()-started
            product = scratch/'nanoc_c'
            if code == 0 and not expired:
                guard.native_image(product.read_bytes(), True)
            result['samples'].append(dict(index=i, variant=n, argv=argv, returncode=code,
                timed_out=expired, wall_seconds=seconds,
                product_sha256=digest(product) if product.is_file() else None))
            if sources(n) != before[n] or digest(roots[n]/'bin/nanoc_c') != images[n] or tools() != tools_before:
                raise ValueError('I refuse changed comparison source, image or tool inputs.')
            write(output/'summary.json', result)
        result['all_first_factories_passed'] = all(s['returncode'] == 0 and not s['timed_out'] for s in result['samples'])
        return int(not result['all_first_factories_passed'])
    except BaseException as error:
        result['error'] = repr(error)
        raise
    finally:
        after = {n: sources(n) for n in roots}; tools_after = tools()
        images_after = {n: digest(roots[n]/'bin/nanoc_c') for n in images}
        hosts = {}; (output/'present-hosts').mkdir()
        for n, root in roots.items():
            for base in (root/'modules', root/'obj/module_cache'):
                for path in sorted(base.rglob('*.dylib')):
                    body = path.read_bytes(); guard.native_image(body, True)
                    key = n+'-'+digest(path)+'-'+path.name
                    (output/'present-hosts'/key).write_bytes(body)
                    hosts[n+':'+str(path.relative_to(root))] = dict(retained=key, sha256=digest(path))
        write(output/'present-host-libraries.json', hosts)
        write(output/'sources-after.json', after); write(output/'tools-after.json', tools_after)
        write(output/'images-after.json', images_after)
        result.update(terminal=True, guards_match=before == after and tools_before == tools_after and images == images_after)
        write(output/'summary.json', result)
        if not result['guards_match']:
            raise ValueError('I refuse changed final comparison guards.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    check = sub.add_parser('health'); check.add_argument('--output', type=Path, required=True)
    compare = sub.add_parser('run'); compare.add_argument('--output', type=Path, required=True)
    compare.add_argument('--baseline', required=True)
    compare.add_argument('--observe-processes', action='store_true')
    compare.add_argument('--observe-shadow-phases', action='store_true')
    sample = sub.add_parser('sample'); sample.add_argument('root', type=Path)
    emitter = sub.add_parser('emitter-pair')
    emitter.add_argument('--output', type=Path, required=True)
    emitter.add_argument('--baseline', required=True)
    emitter.add_argument('--candidate', required=True)
    args = parser.parse_args()
    if args.mode == 'emitter-pair':
        return emitter_pair(args.output.resolve(), args.baseline, args.candidate)
    if args.mode == 'sample':
        sys.path.insert(0, str(args.root.resolve()))
        os.chdir(args.root)
        from tests.test_bstring_source_vm import BstringSourceVmContracts
        BstringSourceVmContracts.setUpClass()
        return 0
    if args.mode == 'health':
        health(args.output.resolve(), 'preflight')
        return 0
    return run(args.output.resolve(), args.baseline, observe_processes=args.observe_processes,
               observe_shadow_phases=args.observe_shadow_phases)


if __name__ == '__main__':
    raise SystemExit(main())
