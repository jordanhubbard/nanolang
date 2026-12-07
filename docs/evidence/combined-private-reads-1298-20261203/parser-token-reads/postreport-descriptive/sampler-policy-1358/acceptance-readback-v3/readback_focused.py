"""I inspect frozen focused receipts and chunks; I execute no caller or reader."""
import json
import re
from pathlib import Path


def audit(plan, contract, read, bounded, file_sha, check):
    root = Path(plan['focused_root'])
    directory = Path(plan['focused_directory'])
    launch = read(directory / 'tool-results.json')
    config = read(directory / 'inputs.json')
    check(launch['cohort_complete'] is True and launch['all_input_pins_unchanged_after'] is True and
          len(launch['workers']) == 4 and launch['artifact_root'] == str(root) and launch['retries'] == 0,
          'I bind my exact completed unretried focused cohort.')
    check(launch['prior_caller_evidence_sha256'] == plan['prior_callers']['sha256'] and
          launch['prior_caller_count_verified'] == 21 and
          launch['prior_caller_dependency_domain_unchanged'] is True,
          'I preserve explicit exact-input reuse of the first caller mode.')
    prior = plan['prior_callers']
    check(file_sha(prior['path']) == prior['sha256'], 'I bind my original caller stdout bytes.')
    original = read(prior['path'])
    caller_rows = []
    api_rows = []
    output = []
    total_artifacts = 0

    def canonical(value):
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))

    def artifact(base, name, depth=0):
        check(depth <= 1 and type(name) is str and
              re.fullmatch('[A-Za-z0-9_.-]{1,120}', name) is not None,
              'I require a finite direct artifact name and chunk depth.')
        path = base / name
        check(path == path.resolve(strict=True) and path.stat().st_nlink == 1,
              'I retain a direct single-link focused artifact.')
        raw = bounded(path, 262144)
        value = json.loads(raw)
        if type(value) is dict and value.get('chunked') is True:
            check(type(value['bytes']) is int and 262144 < value['bytes'] <= 8 * 1024**2 and
                  1 <= len(value['chunks']) <= 128, 'I retain my unchanged logical receipt cap.')
            pieces = []
            for i, name_ in enumerate(value['chunks']):
                check(name_ == name + '.part-' + str(i), 'I preserve ordered named chunks.')
                chunk = json.loads(artifact(base, name_, depth + 1))
                check(set(chunk) == {'offset', 'hex'} and type(chunk['offset']) is int and
                      chunk['offset'] == i * 65536, 'I require each exact chunk offset.')
                piece = bytes.fromhex(chunk['hex'])
                check(0 < len(piece) <= 65536 and
                      (i == len(value['chunks']) - 1 or len(piece) == 65536),
                      'I preserve complete bounded chunk prefixes.')
                pieces.append(piece)
            raw = b''.join(pieces)
            import hashlib
            check(len(raw) == value['bytes'] and hashlib.sha256(raw).hexdigest() == value['sha256'],
                  'I recompute the complete chunked logical receipt bytes and hash.')
        return raw

    def caller_manifest(base, rows):
        for row in rows:
            name = '-'.join((row['control'], row['phase'], row['fault'])) + '.json'
            packet = json.loads(artifact(base, name))
            check(packet['result'] == row and packet['native_execution'] is False,
                  'I bind every actual caller verdict to its retained manifest artifact.')
            sample = [p for p in packet['manifest']['processes'] if p['label'] == 'sample']
            check(len(sample) == 1 and type(sample[0]['pid']) is int and sample[0]['pid'] > 0,
                  'I retain the actual modeled sampler PID in every final manifest.')
            capsule = packet['capsule']
            if row['phase'] == 'capture':
                check(capsule is None, 'I retain no fabricated snapshot after injected capture refusal.')
            else:
                check(type(capsule) is dict and set(capsule) ==
                      {'schema', 'label', 'pid', 'owned_session', 'cleanup_decided', 'reap_after_finalizers'} and
                      type(capsule['schema']) is int and capsule['schema'] == 1 and
                      capsule['label'] == 'sample' and type(capsule['pid']) is int and
                      capsule['pid'] == sample[0]['pid'] and capsule['owned_session'] is True and
                      capsule['cleanup_decided'] is (row['control'] == 'forced') and
                      capsule['reap_after_finalizers'] is True,
                      'I independently bind each retained primitive policy snapshot to its sampler and route.')

    for i, worker in enumerate(launch['workers']):
        mode = config['modes'][i]
        base = root / worker['mode']
        check(worker['mode'] == mode['name'] and worker['run_callers'] is (i != 0) and
              worker['exit_code'] == 0 and 0 <= worker['seconds'] < 90 and
              file_sha(base / 'stdout.json') == worker['stdout_sha256'] and
              file_sha(base / 'stderr.txt') == worker['stderr_sha256'] and
              bounded(base / 'stderr.txt', 8 * 1024**2) == b'',
              'I preserve each exact successful focused worker and original deadline.')
        value = read(base / 'stdout.json', 49152)
        check(value['complete'] is True and value['mode'] == mode['name'] and
              value['optimized'] is mode['optimized'] and value['executable'] == mode['executable'] and
              value['version'] == config['interpreters'][mode['version']]['sys_version'] and
              all(value[k] is False for k in ('native_execution', 'independent_full_reader_checked',
                  'whole_main_approved', 'release_accepted', 'frozen_implementation_changed',
                  'broad_suites_reexecuted', 'independent_results_accepted')),
              'I retain exact focused attribution and every authority boundary.')
        descriptor = value['report_index']
        check(file_sha(base / descriptor['name']) == descriptor['sha256'] and
              (base / descriptor['name']).stat().st_size == descriptor['bytes'],
              'I bind the complete report index through actual worker stdout.')
        index = json.loads(artifact(base, descriptor['name']))
        for item in index['artifacts']:
            path = base / item['name']
            check(path.stat().st_size == item['bytes'] <= 262144 and file_sha(path) == item['sha256'],
                  'I verify every exact indexed focused artifact.')
            artifact(base, item['name'])
            total_artifacts += 1
        check(index['index_excludes_own_pieces'] is True and
              len(index['artifacts']) + 1 == value['artifact_count'] and
              len(index['admissions']) + 1 == value['admission_count'] and
              all(a['volume_free_inodes'] > 1000 and a['parent_free_inodes'] > 1000
                  for a in index['admissions']),
              'I retain complete focused artifact/admission accounting and strict inode floors.')
        api = value['api']
        check(api['complete'] is True and api['count'] == len(api['checks']) == 48 and
              api['monitored'] is True and api['reader_executions'] == 416 and
              api['direct_graphs'] == 7 and len(api['bound_calls']) == 9 and
              api['forbidden_hits'] == api['seed_forbidden_hits'] == [] and
              api['baseline_suites_executed'] is False,
              'I retain all forty-eight controls inside the unchanged actual finite monitor.')
        check(canonical(api['checks']) == canonical(contract['monitored_policy_checks']),
              'I bind all actual monitored control rows to the exact frozen contract and old cohort.')
        sensitive = [r for r in api['checks'] if r['name'] == 'mandatory capsule sensitivity']
        check(len(sensitive) == 3 and {r['control'] for r in sensitive} == {'live', 'alarm', 'forced'} and
              all(r['inverse_checked'] is True and r['identical_invalid_packet'] is True and
                  r['source_sha256'] != r['variant_sha256'] for r in sensitive),
              'I retain every attributable mandatory-policy sensitivity witness.')
        composed = [r for r in api['checks'] if r['name'] == 'real fresh composed entry']
        check(len(composed) == 6 and all(r['delegated_calls'] == (7 if r['policy_present'] else 6) and
              r['policy_present'] is (r['control'] in ('live', 'alarm', 'forced')) for r in composed),
              'I retain all exact real composed child delegation outcomes.')
        trace = json.loads(artifact(base, 'api-monitor-trace.json'))
        check(len(trace['executions']) == 416 and trace['public_calls'] == api['bound_calls'] and
              trace['forbidden_hits'] == trace['seed_forbidden_hits'] == [],
              'I bind actual reader executions and bound calls to their monitor trace.')
        stats = json.loads(artifact(base, 'api-stat-trace.json'))
        names = {'/__nanolang_trusted_clock_reader_1349__/readers/' + n for n in
                 ('held_writer.py', 'detached_identity.py', 'sample_status.py', 'forced_sampler.py')}
        expected_stats = [[n, 'ENOENT'] for n in trace['executions'] if n in names] if mode['version'].startswith('3.12.') else []
        check(stats['records'] == expected_stats and stats['events'] ==
              [dict(path=n, outcome=o) for n, o in expected_stats],
              'I independently bind the exact versioned finite stat trace.')
        calls = value['callers'] if i else original['callers']
        if not i:
            check(value['callers']['executed'] is False and value['callers']['prior_evidence'] == prior,
                  'I make prior caller reuse explicit rather than inventing a new run.')
        check(calls['complete'] is True and calls['count'] == len(calls['checks']) == 21 and
              all(r['passed'] is True and r['actual_body'] is True and
                  r['real_owner_acknowledged'] is True and r['pre_fixture_boundary_checked'] is True and
                  r['queue_closed_once'] is True and r['descriptors_restored'] is True and
                  r['signals_restored'] is True and r['threads_restored'] is True
                  for r in calls['checks']) and calls['actual_owner_acknowledgments'] == 21 and
              calls['actual_open_queue_refusals'] == 3 and calls['actual_caller_error_identity_checked'] is True,
              'I retain every actual source caller and resource/exception-identity assertion.')
        expected_calls = [(route, phase, fault) for route in ('live', 'alarm', 'forced')
                          for phase, fault in [('success', 'none')] +
                          [(phase, fault) for phase in ('capture', 'verify')
                           for fault in ('PolicyRefusal', 'KeyboardInterrupt', 'SystemExit')]]
        check([(r['control'], r['phase'], r['fault']) for r in calls['checks']] == expected_calls and
              all(r['direct_captures'] == 1 and r['final_checks'] == int(r['phase'] != 'capture') and
                  r['exact_error_identity'] is (r['phase'] != 'success') and
                  r['real_open_queue_refusal'] is (r['phase'] == 'success') for r in calls['checks']),
              'I retain all original focused cases, exact capture/final call counts and injected-primary identity.')
        caller_manifest(base if i else Path(prior['path']).parent, calls['checks'])
        caller_rows.append(calls['checks'])
        api_rows.append(api['checks'])
        output.append(dict(mode=mode['name'],caller_controls=21,api_controls=48,
                           caller_reexecuted=i != 0,reader_executions=416,bound_calls=9))
    check(all(canonical(v) == canonical(caller_rows[0]) for v in caller_rows) and
          all(canonical(v) == canonical(api_rows[0]) for v in api_rows),
          'I preserve exact four-mode caller/API semantic equality.')
    return dict(modes=output,caller_controls=84,api_controls=192,indexed_artifacts=total_artifacts,
                first_mode_callers_reexecuted=False,target_reexecuted=False,native_execution=False,
                independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
