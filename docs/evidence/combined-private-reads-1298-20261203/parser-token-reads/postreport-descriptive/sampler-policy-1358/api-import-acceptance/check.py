"""I run one approved focused validation mode against my unchanged producer package."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import time
import types

D = Path(__file__).resolve().parent
R = Path.cwd()
B = D.parent.parent
K = 'sampler1358-api-import-complete'
SCOPE = 'sampler policy API stdlib initialization controls'


def need(value, message):
    if not value:
        raise RuntimeError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(65536):
            digest.update(block)
    return digest.hexdigest()


class Worker:
    def __init__(self):
        need(len(sys.argv) == 3, 'I require one reviewed mode and output directory.')
        raw = (B / (K + '-invocation.json')).read_bytes()
        invocation = json.loads(raw)
        review_raw = (B / (K + '-review.json')).read_bytes()
        decision = json.loads(review_raw)['structured_output']
        need(invocation['kind'] == K and invocation['exit_code'] == 0 and
             invocation['timed_out'] is False and invocation['seconds'] < 900 and
             invocation['sources_unchanged'] is True and
             invocation['source_before_sha256'] == invocation['source_after_sha256'] and
             invocation['tools'] == ['Read', 'Glob', 'Grep'] and invocation['restricted'] is True and
             invocation['mcp_servers'] == [] and invocation['nested_agents_allowed'] is False and
             invocation['source_edits_allowed'] is False,
             'I require actual restricted focused COMPLETE custody.')
        need(decision['verdict'] == 'approve' and decision['scope'] == SCOPE and
             all(f['severity'].lower() in ('low', 'info', 'advisory') for f in decision['findings']) and
             sha(review_raw) == invocation['review_sha256'] and
             sha((B / (K + '-prompt.txt')).read_bytes()) == invocation['prompt_sha256'],
             'I require actual approval of this exact focused execution scope.')
        self.before = invocation['source_before_sha256']
        self.cache = {}
        self.final_pins()
        self.config = json.loads(self.input(str((D / 'inputs.json').relative_to(R))))
        self.mode = next(m for m in self.config['modes'] if m['name'] == sys.argv[1])
        interpreter = self.config['interpreters'][self.mode['version']]
        need(sys.executable == self.mode['executable'] == interpreter['executable'] and
             sys.version == interpreter['sys_version'] and
             file_sha(Path(sys.executable)) == interpreter['executable_sha256'],
             'I require my exact reviewed interpreter.')
        flags = sys.flags
        need(flags.isolated == flags.no_site == flags.no_user_site == flags.ignore_environment ==
             flags.dont_write_bytecode == flags.safe_path == 1 and
             flags.optimize == int(self.mode['optimized']) and 'site' not in sys.modules,
             'I require my isolated normal or optimized mode.')
        self.output = Path(sys.argv[2])
        self.volume = Path(self.config['workspace_volume'])
        need(os.path.ismount(self.volume) and self.volume == self.volume.resolve() and
             self.output == self.output.resolve(strict=True) and self.output.is_relative_to(self.volume) and
             self.output.stat().st_dev == self.volume.stat().st_dev and self.output.name == self.mode['name'],
             'I require my fresh mode directory on the actual qualification volume.')
        reservation = json.loads((D / 'reservation.json').read_bytes())
        need(reservation['review_invocation_sha256'] == sha(raw) and
             Path(reservation['artifact_root']) == self.output.parent,
             'I require the actual exclusive cohort reservation.')
        old = self.json('old_review')
        aliases = self.config['frozen_input_aliases']
        for name, digest in old['source_before_sha256'].items():
            need(self.before[aliases.get(name, name)] == digest,
                 'I preserve the exact frozen broad-cohort input bytes.')
        self.invocation_sha256 = sha(raw)
        self.artifacts = []
        self.admissions = []
        self.serial = 0
        self.modules = []
        self.failure_context = None
        self.private = self.output / 'private'
        self.admit(self.output, 'private fixture directory')
        self.private.mkdir(mode=0o700)

    def input(self, name):
        name = str(name)
        supplied = Path(name)
        if supplied.is_absolute() and supplied.is_relative_to(R):
            name = str(supplied.relative_to(R))
        if name in self.cache:
            return self.cache[name]
        path = R / name
        need(name in self.before, 'I refuse an input outside my actual review map.')
        raw = path.read_bytes()
        need(len(raw) <= 16 * 1024 * 1024 and sha(raw) == self.before[name],
             'I require my bounded exact reviewed input.')
        self.cache[name] = raw
        return raw

    def raw(self, key):
        return self.input(self.config['inputs'][key])

    def json(self, key):
        return json.loads(self.raw(key))

    def path(self, key):
        return R / self.config['inputs'][key]

    def module(self, key, label):
        self.serial += 1
        name = 'sampler1358_focused_' + label + '_' + str(self.serial)
        need(name not in sys.modules, 'I require a fresh private validation module.')
        module = types.ModuleType(name)
        module.__file__ = str(self.path(key))
        sys.modules[name] = module
        self.modules.append((name, module))
        exec(compile(self.raw(key), module.__file__, 'exec', dont_inherit=True,
                     optimize=sys.flags.optimize), module.__dict__)
        return module

    def admit(self, parent, kind):
        need(os.path.ismount(self.volume), 'I require the qualification mount before allocation.')
        volume_free = os.statvfs(self.volume).f_favail
        parent_free = os.statvfs(parent).f_favail
        need(volume_free > 1000 and parent_free > 1000 and
             parent.stat().st_dev == self.volume.stat().st_dev,
             'I require more than one thousand inodes on the actual allocation filesystem.')
        need(len(self.admissions) < 8192, 'I retain my admission-count budget.')
        self.admissions.append(dict(kind=kind, volume_free_inodes=volume_free,
                                   parent_free_inodes=parent_free, monotonic_ns=time.monotonic_ns()))

    def write(self, name, value):
        need(len(self.artifacts) < 4096, 'I retain my artifact-count budget.')
        need(re.fullmatch('[A-Za-z0-9_.-]{1,120}', name) is not None and
             name not in {a['name'] for a in self.artifacts},
             'I require one fresh bounded artifact name.')
        raw = (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode()
        if len(raw) > 262144:
            need(len(raw) <= 8 * 1024 * 1024, 'I retain my source receipt byte cap.')
            chunks = []
            for index in range(0, len(raw), 65536):
                part = name + '.part-' + str(index // 65536)
                self.write(part, dict(offset=index, hex=raw[index:index + 65536].hex()))
                chunks.append(part)
            return self.write(name, dict(chunked=True, bytes=len(raw), sha256=sha(raw), chunks=chunks))
        need(len(raw) <= 262144, 'I refuse my fixed artifact byte cap.')
        self.admit(self.output, 'artifact ' + name)
        with (self.output / name).open('xb') as stream:
            need(stream.write(raw) == len(raw), 'I require a complete artifact write.')
        self.artifacts.append(dict(name=name, bytes=len(raw), sha256=sha(raw)))

    def final_pins(self):
        for name, digest in self.before.items():
            need(file_sha(R / name) == digest, 'I require every approved input unchanged.')

    def close(self):
        for name, module in reversed(self.modules):
            need(sys.modules.get(name) is module, 'I restore only my own validation aliases.')
            sys.modules.pop(name)


def main():
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, (75, 77))
    worker = None
    result = dict(complete=False, native_execution=False, independent_full_reader_checked=False,
                  whole_main_approved=False, release_accepted=False)
    primary = None
    try:
        worker = Worker()
        for name in worker.config['inputs'].values():
            worker.input(name)
        for row in worker.config['caller_domain']['files'].values():
            worker.input(row['path'])
        for row in worker.json('adoption')['producer'].values():
            worker.input(row['path'])
        need(sum(map(len, worker.cache.values())) <= 16 * 1024 * 1024,
             'I require my bounded immutable focused input cache.')
        for name in worker.config['stdlib_preload']:
            if name in sys.stdlib_module_names:
                importlib.import_module(name)
        if worker.mode['run_callers']:
            caller = worker.module('caller_controls', 'caller_controls')
            result['callers'] = caller.run(worker)
        else:
            result['callers'] = dict(executed=False, prior_evidence=worker.config['prior_caller_evidence'])
        api = worker.module('api_controls', 'api_controls')
        result['api'] = api.run(worker)
        worker.final_pins()
        result.update(complete=True, mode=worker.mode['name'], executable=sys.executable,
                      version=sys.version, optimized=bool(sys.flags.optimize),
                      review_invocation_sha256=worker.invocation_sha256,
                      artifacts=worker.artifacts, admissions=worker.admissions,
                      frozen_implementation_changed=False, broad_suites_reexecuted=False,
                      independent_results_accepted=False)
    except BaseException as error:
        primary = error
        result.update(error_type=type(error).__name__, error=str(error)[:2048])
        if worker is not None:
            if worker.failure_context is not None:
                try:
                    context_raw = json.dumps(worker.failure_context, sort_keys=True, allow_nan=False).encode()
                    need(len(context_raw) <= 8 * 1024 * 1024, 'I retain my original forensic byte budget.')
                    worker.write('failure-context.json', dict(bytes=len(context_raw), sha256=sha(context_raw),
                        case=worker.failure_context['case'], observations=worker.failure_context['observations'],
                        chunks=(len(context_raw) + 65535) // 65536))
                    for index in range(0, len(context_raw), 65536):
                        worker.write('failure-chunk-' + str(index // 65536) + '.json',
                            dict(offset=index, hex=context_raw[index:index + 65536].hex()))
                except BaseException as secondary:
                    result['failure_artifact_error'] = dict(type=type(secondary).__name__, message=str(secondary))
            result.update(artifacts=worker.artifacts, admissions=worker.admissions)
        raise
    finally:
        cleanup_error = None
        if worker is not None:
            try:
                worker.close()
            except BaseException as error:
                result['complete'] = False
                result['validation_cleanup_error'] = type(error).__name__
                if primary is None:
                    cleanup_error = error
        if worker is not None:
            # I freeze the index before writing it; its own pieces are not self-indexed.
            index = dict(artifacts=list(worker.artifacts), admissions=list(worker.admissions),
                         index_excludes_own_pieces=True)
            try:
                worker.write('report-index.json', index)
                result['report_index'] = dict(name='report-index.json',
                    bytes=(worker.output / 'report-index.json').stat().st_size,
                    sha256=file_sha(worker.output / 'report-index.json'))
            except BaseException as error:
                result['complete'] = False
                result['report_index_error'] = dict(type=type(error).__name__, message=str(error)[:2048])
                if primary is None and cleanup_error is None:
                    cleanup_error = error
            result['artifact_count'] = len(worker.artifacts)
            result['admission_count'] = len(worker.admissions)
            result['first_admission'] = worker.admissions[0] if worker.admissions else None
            result['last_admission'] = worker.admissions[-1] if worker.admissions else None
        result.pop('artifacts', None)
        result.pop('admissions', None)
        raw = json.dumps(result, sort_keys=True, allow_nan=False)
        need(len(raw.encode()) <= 49152, 'I require my fixed focused report cap.')
        print(raw, flush=True)
        if cleanup_error is not None:
            raise cleanup_error


if __name__ == '__main__':
    main()
