"""I verify my exact reviewed external selection and original safe startup prefixes."""
import hashlib
import json
import os
import resource
from pathlib import Path
import sys
import types

D = Path(__file__).resolve().parent
R = Path.cwd()
B = D.parent.parent
K = 'sampler1358-metadata-v2-complete'


def need(value, message):
    if not value:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    resource.setrlimit(resource.RLIMIT_FSIZE, (131072, 131072))
    resource.setrlimit(resource.RLIMIT_CPU, (25, 27))
    need(len(sys.argv) == 2, 'I require one reviewed mode.')
    config = json.loads((D.parent / 'api-import-acceptance/inputs.json').read_bytes())
    mode = next(m for m in config['modes'] if m['name'] == sys.argv[1])
    interpreter = config['interpreters'][mode['version']]
    need(sys.executable == mode['executable'] == interpreter['executable'] and
         sys.version == interpreter['sys_version'] and digest(sys.executable) == interpreter['executable_sha256'] and
         sys.flags.isolated == sys.flags.no_site == sys.flags.no_user_site == sys.flags.ignore_environment ==
         sys.flags.dont_write_bytecode == sys.flags.safe_path == 1 and
         sys.flags.optimize == int(mode['optimized']), 'I retain my exact original isolated interpreter mode.')
    invocation = json.loads((B / (K + '-invocation.json')).read_bytes())
    review = json.loads((B / (K + '-review.json')).read_bytes())['structured_output']
    need(invocation['kind'] == K and invocation['exit_code'] == 0 and invocation['timed_out'] is False and
         invocation['sources_unchanged'] is True and
         invocation['source_before_sha256'] == invocation['source_after_sha256'] and
         invocation['tools'] == ['Read', 'Glob', 'Grep'] and invocation['restricted'] is True and
         invocation['mcp_servers'] == [] and invocation['nested_agents_allowed'] is False and
         invocation['source_edits_allowed'] is False and review['verdict'] == 'approve' and
         review['scope'] == 'sampler policy complete metadata and selection controls' and
         digest(B / (K + '-review.json')) == invocation['review_sha256'] and
         digest(B / (K + '-prompt.txt')) == invocation['prompt_sha256'],
         'I require actual COMPLETE approval of my exact post-selection smoke.')
    gate_path = D / 'adoption_gate.py'
    need(digest(gate_path) == invocation['source_before_sha256'][str(gate_path.relative_to(R))],
         'I load only the reviewed results gate.')
    gate = types.ModuleType('_sampler1358_smoke_results_gate')
    gate.__file__ = str(gate_path)
    exec(compile(gate_path.read_bytes(), str(gate_path), 'exec', dont_inherit=True,
                 optimize=sys.flags.optimize), gate.__dict__)
    plan, results_invocation, metadata = gate.require_results(R, D, entry_after=True)
    entry = B / 'selected_epoch.py'
    raw = entry.read_bytes()
    need(entry == entry.resolve(strict=True) and entry.stat().st_nlink == 1 and
         digest(entry) == digest(D / 'selected_epoch.pending.py.txt') == plan['pending_external_sha256'],
         'I execute only the actual installed exact reviewed external entry.')
    need(os.path.ismount('/vol1') and os.statvfs('/vol1').f_favail > 1000,
         'I retain the actual mounted work volume and inode floor.')
    module = types.ModuleType('_sampler1358_actual_external_entry')
    module.__file__ = str(entry)
    exec(compile(raw, str(entry), 'exec', dont_inherit=True, optimize=sys.flags.optimize), module.__dict__)
    selection = module.select()
    summary = selection.summary
    need(summary['selected_files'] == 127 and summary['selected_bytes'] == 11488520 and
         summary['producer_files'] == 97 and summary['code_roles'] == 32 and summary['reader_files'] == 20 and
         all(summary[k] is False for k in ('native_run_authorized', 'independent_full_reader_checked',
             'source_host_authenticated', 'whole_main_approved', 'release_accepted')),
         'I preserve exact successor snapshots and all selection authority boundaries.')
    reader = module.reader(selection)
    need(callable(reader.verify_policy_document) and callable(reader.verify_control) and
         callable(reader.verify_raw_control) and len(reader._entry.EXPECTED_GRAPH) == 26,
         'I retain the actual new policy entry and original document/raw routes.')
    startup = []
    for action in ('help', 'invalid_arguments'):
        child = module.probe(module.select(), action)
        expected = 70 if mode['optimized'] else (0 if action == 'help' else 2)
        need(child['complete'] is True and child['returncode'] == expected and
             child['timed_out'] is False and child['reaped'] is True and child['cleanup_failed'] is False and
             child['timeout_seconds'] == 10 and child['program_bytes'] <= 65536 and
             child['attempted'] == ('missing' if mode['optimized'] else 'False') and
             child['entry_snapshot_prefix_only'] is True and
             all(child[k] is False for k in ('native_execution', 'caller_outcome_authenticated',
                 'source_host_authenticated', 'independent_full_reader_checked', 'whole_main_approved', 'release_accepted')),
             'I preserve each original safe startup10/2second action and false native attempt.')
        startup.append(child)
    raw = json.dumps(dict(complete=True, mode=mode['name'], selection=summary,
                          startup=startup, native_execution=False, independent_full_reader_checked=False,
                          whole_main_approved=False, release_accepted=False), sort_keys=True)
    need(len(raw.encode()) + 1 <= 131072, 'I retain my bounded startup receipt.')
    print(raw, flush=True)


if __name__ == '__main__':
    main()
