"""I bind the one product capture to raw rows, phases, queries, image and report."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import re
import stat

from .contracts import canonical, digest, integer, keys, need, same, sha
from .reports import METADATA_KEYS, verify_report
from .samplers import OUTPUT, SOURCE, verify_sampler

FALSE = ('accepted_interior_postreport', 'accepted_cleanup_cost', 'accepted_cpu_attribution',
         'accepted_speedup', 'original_gate_passed', 'adopted', 'release_accepted')
PACKET_KEYS = ('kind', 'classification', 'manifest_path', 'forensic_path', 'packet_path',
               'packet_authority', 'command_seconds', 'shadow_seconds', 'attempt_count',
               'sample_attempt_count', 'sample_report_path', 'disk_guard', 'preflight',
               'provider_and_same_job_native_admission_not_checked', 'full_environment_sha256',
               'descriptive_raw_report_valid', *FALSE, 'attempt_count_semantics', 'argv',
               'cwd', 'environment', 'parent_pid', 'sampler_status', 'sample_argv',
               'sampler_row_policy', 'child_pid', 'pre_context', 'post_context',
               'observations', 'cleanup_deadlines_ns', 'owner_remains_unclosed',
               'owner_finalization', 'finalized_window', 'report_data', 'report_custody',
               'parent_returncode', 'parent_reap_observation_ns', 'parent_forced_cleanup')
PROCESS_KEYS = ('label', 'pid', 'argv', 'cwd', 'spawn_start_ns', 'spawn_returned_ns',
                'terminal_ns', 'returncode', 'setup_error', 'channels', 'forced_actions',
                'callback_errors', 'callback_brackets', 'io_errors', 'capture_complete',
                'exit_observation', 'files')
CHANNEL_KEYS = ('registered', 'nonblocking', 'end', 'end_ns', 'retention_valid',
                'retained_bytes', 'total_bytes', 'memory_truncated', 'first_read_zero_ns',
                'eof_processing_complete_ns', 'retention_limit', 'limit_exceeded')
FINAL_KEYS = ('kind', 'window', 'phase_rows', 'owner_manifest_storage', 'owner_manifest_checked',
              'published_manifest_checked', 'raw_stream_custody_checked', 'native_identity_checked',
              'native_notice_source_not_checked', 'full_artifact_readback_not_checked',
              'raw_stack_checked', 'descriptive_raw_report_valid', *FALSE)
BASE = 'single-product/observer/'
ABSOLUTE = OUTPUT + '/' + BASE
LABELS = ('compiler', 'pre-query', 'sample', 'post-query')
QUERY = OUTPUT + '/fixed-preparation/helpers/query_identity'
COMPILER = SOURCE + '/bin/nanoc_c'


@dataclass(frozen=True, slots=True)
class ProductRelations:
    parent_pid: int
    child_pid: int
    compiler_returncode: int
    packet_sha256: str
    owner_sha256: str
    phase_rows: int
    sampler: object
    report: object
    stream_paths: tuple
    source_publication_identity: tuple
    reported_product_relations_match: bool = True
    compiler_passed: bool = False
    environment_origin_authenticated: bool = False
    source_host_authenticated: bool = False
    clock_authenticated: bool = False
    actual_owner_custody_checked: bool = False
    native_execution: bool = False
    independent_full_reader_checked: bool = False


def _tool(value, admitted):
    keys(value, (*METADATA_KEYS, 'path', 'sha256'))
    for key in METADATA_KEYS:
        integer(value[key])
    digest(value['sha256'])
    need(stat.S_ISREG(value['mode']) and value['mode'] & 0o111 and value['links'] >= 1)
    for key in ('path', 'sha256', 'device', 'inode', 'size', 'mode', 'links'):
        need(same(value[key], admitted[key]))


def _callbacks(row, ticks):
    callbacks = row['callback_brackets']
    need(type(callbacks) is list and 2 <= len(callbacks) <= 32768)
    start = [a for a, b in ticks]
    end = [b for a, b in ticks]
    last = row['spawn_returned_ns']
    last_tick = -1
    per_channel_tick = {'stdout': -1, 'stderr': -1}
    eof = set()
    counts = {'stdout': 0, 'stderr': 0}
    for callback in callbacks:
        keys(callback, ('channel', 'eof', 'before_ns', 'after_ns'))
        channel = callback['channel']
        need(channel in counts and channel not in eof and type(callback['eof']) is bool)
        a = integer(callback['before_ns'])
        b = integer(callback['after_ns'])
        need(last <= a <= b <= row['terminal_ns'])
        last = b
        low = bisect_left(end, b)
        high = bisect_right(start, a) - 1
        chosen = max(low, last_tick, per_channel_tick[channel] + 1)
        need(chosen <= high)
        last_tick = chosen
        per_channel_tick[channel] = chosen
        state = row['channels'][channel]
        if callback['eof']:
            need(state['end_ns'] <= a <= b <= state['eof_processing_complete_ns'])
            eof.add(channel)
        else:
            need(b <= state['first_read_zero_ns'])
            counts[channel] += 1
    need(eof == {'stdout', 'stderr'})
    for channel, count in counts.items():
        length = row['channels'][channel]['total_bytes']
        need((count == 0 if length == 0 else 1 <= count <= length) and length <= count * 65536)
    # Chunk sizes and original callback identities were not retained. This is
    # bounded scheduling/data consistency, not authentication of native reads.


def _owner(controls, owner, streams, packet, controller_pid):
    keys(owner, ('kind', 'clock', 'processes', 'ticks', 'memory_prefix_limit',
                 'callback_memory_bounded_by_pump', 'descriptive_only', 'acceptance',
                 'controller_owner'))
    need(owner['kind'] == 'owned_process_capture_only' and owner['clock'] == 'CLOCK_MONOTONIC'
         and owner['memory_prefix_limit'] == 4 * 1024 ** 2 and
         type(owner['memory_prefix_limit']) is int and
         owner['callback_memory_bounded_by_pump'] is False and owner['descriptive_only'] is True
         and owner['acceptance'] is False)
    controls.callable('reader_control_capture', '_owner')(owner['controller_owner'])
    rows = owner['processes']
    need(type(rows) is list and len(rows) == 4 and
         tuple(row.get('label') for row in rows) == LABELS)
    expected_paths = set()
    prior = 0
    for row in rows:
        label = row['label']
        query = label in ('pre-query', 'post-query')
        keys(row, (*PROCESS_KEYS, 'query_packet') if query else PROCESS_KEYS)
        integer(row['pid'], 1, (1 << 31) - 1)
        need(row['pid'] != controller_pid and row['cwd'] == SOURCE)
        for key in ('spawn_start_ns', 'spawn_returned_ns', 'terminal_ns'):
            integer(row[key])
        need(prior <= row['spawn_start_ns'] <= row['spawn_returned_ns'] <= row['terminal_ns'])
        prior = row['spawn_returned_ns']
        integer(row['returncode'], 0, 255)
        need(row['setup_error'] is None and row['io_errors'] == [] and
             row['callback_errors'] == [] and row['forced_actions'] == [] and
             row['capture_complete'] is True)
        keys(row['channels'], ('stdout', 'stderr'))
        keys(row['files'], ('stdout', 'stderr'))
        cap = 8 * 1024 ** 2 if label == 'compiler' else 8192 if label == 'sample' else 24576
        for channel in ('stdout', 'stderr'):
            relative = BASE + 'capture/' + label + '.' + channel
            expected_paths.add(relative)
            need(relative in streams)
            raw = streams[relative]
            need(type(raw) is bytes and len(raw) <= cap)
            state = row['channels'][channel]
            file = row['files'][channel]
            keys(state, CHANNEL_KEYS)
            keys(file, ('path', 'bytes', 'sha256'))
            need(file['path'] == OUTPUT + '/' + relative and
                 type(file['bytes']) is int and file['bytes'] == len(raw) and
                 file['sha256'] == sha(raw))
            for key in ('total_bytes', 'retained_bytes'):
                integer(state[key], len(raw), len(raw))
            need(state['registered'] is False and state['nonblocking'] is True and
                 state['end'] == 'eof' and state['retention_valid'] is True and
                 state['memory_truncated'] is False and state['limit_exceeded'] is False)
            if query:
                need(state['retention_limit'] is None)
            else:
                integer(state['retention_limit'], cap, cap)
            for key in ('first_read_zero_ns', 'end_ns', 'eof_processing_complete_ns'):
                integer(state[key])
            need(row['spawn_returned_ns'] <= state['first_read_zero_ns'] <= state['end_ns'] <=
                 state['eof_processing_complete_ns'] <= row['terminal_ns'])
            if query and channel == 'stderr':
                need(raw == b'')
        if label == 'compiler':
            need(same(row['argv'], packet['argv']))
        elif label == 'sample':
            need(same(row['argv'], packet['sample_argv']) and row['returncode'] == 0)
        else:
            need(same(row['argv'], [QUERY, str(packet['parent_pid']), str(packet['child_pid'])])
                 and row['returncode'] == 0)
            keys(row['query_packet'], ('bytes', 'sha256'))
            need(same(row['query_packet'], {key: row['files']['stdout'][key]
                                            for key in ('bytes', 'sha256')}))
        if label != 'compiler':
            need(row['callback_brackets'] == [])
            controls.callable('reader_control_capture', '_plain_exit')(row['exit_observation'], False)
    need(set(streams) == expected_paths)
    for n, first in enumerate(rows):
        for second in rows[n + 1:]:
            need(first['pid'] != second['pid'] or first['terminal_ns'] <= second['spawn_start_ns'])
    ticks = owner['ticks']
    need(type(ticks) is list and 2 <= len(ticks) <= 32768 and len(ticks) % 2 == 0)
    for tick in ticks:
        integer(tick)
    need(all(a <= b for a, b in zip(ticks, ticks[1:])) and
         rows[0]['spawn_returned_ns'] <= ticks[0] and ticks[-1] >= max(r['terminal_ns'] for r in rows))
    pairs = list(zip(ticks[::2], ticks[1::2]))
    starts = [a for a, b in pairs]
    for row in rows:
        index = bisect_right(starts, row['terminal_ns']) - 1
        need(index >= 0 and pairs[index][0] <= row['terminal_ns'] <= pairs[index][1])
    parent = rows[0]
    controls.callable('reader_control_capture', '_notice')(parent, pairs, None, 'product')
    _callbacks(parent, pairs)
    return {row['label']: row for row in rows}


def _publication(storage, owner_raw):
    keys(storage, ('path', 'published', 'error', 'temporary_path', 'temporary_removed',
                   'nlink', 'bytes', 'sha256', 'device', 'inode'))
    need(storage['path'] == ABSOLUTE + 'capture-manifest.json' and storage['published'] is True and
         storage['error'] is None and storage['temporary_removed'] is True)
    integer(storage['nlink'], 1, 1)
    integer(storage['bytes'], len(owner_raw), len(owner_raw))
    need(storage['sha256'] == sha(owner_raw))
    temporary = storage['temporary_path']
    need(type(temporary) is str and temporary.startswith(ABSOLUTE) and
         re.fullmatch(r'\.owned-capture-[A-Za-z0-9_-]{1,128}', temporary[len(ABSOLUTE):]) is not None)
    return integer(storage['device']), integer(storage['inode'], 1)


def _window(parent, packet):
    ex = parent['exit_observation']
    observations = packet['observations']
    keys(observations, ('pre_start_ns', 'pre_end_ns', 'sample_start_ns', 'sample_end_ns',
                        'post_start_ns', 'post_end_ns'))
    for value in observations.values():
        integer(value)
    index = integer(ex['exit_coverage_index'], 0, len(ex['exit_iterations']) - 1)
    value = dict(schema_version=2, clock='CLOCK_MONOTONIC', parent_pid=parent['pid'],
                 child_pid=packet['child_pid'], command_start_ns=parent['spawn_start_ns'],
                 command_spawn_returned_ns=parent['spawn_returned_ns'], **observations,
                 exit_origin_kind='owned_parent_native_exit_notice', exit_notice_ns=ex['exit_notice_ns'],
                 registration=ex['registration'], iterations=ex['exit_iterations'][index:], pipes={},
                 reap_observation_ns=parent['terminal_ns'], last_prior_poll_ns=ex['last_prior_poll_ns'],
                 capture_complete=True, forced_cleanup=False)
    for channel, state in parent['channels'].items():
        value['pipes'][channel] = dict(kind='anonymous_pipe', eof=state['end'] == 'eof',
            first_read_zero_ns=state['first_read_zero_ns'],
            eof_processing_complete_ns=state['eof_processing_complete_ns'],
            total_bytes=state['total_bytes'], retained_bytes=state['retained_bytes'],
            callback_ok=True, retention_ok=state['retention_valid'])
    return value


def verify_product(parsers, controls, packet, *, packet_raw, document_raw, owner,
                   owner_raw, streams, image, raw_report, prepared, controller_pid):
    keys(packet, PACKET_KEYS)
    need(type(packet_raw) is bytes and packet_raw == document_raw)
    need(packet['kind'] == 'single_original_product_capture_data_only' and
         packet['classification'] == 'product_capture_data_valid' and
         packet['packet_authority'] == 'caller_and_clean_publication_readback_required' and
         packet['attempt_count_semantics'] == 'authorization_consumed_before_spawn')
    for key in ('attempt_count', 'sample_attempt_count'):
        integer(packet[key], 1, 1)
    integer(packet['command_seconds'], 300, 300)
    integer(packet['shadow_seconds'], 10, 10)
    for key in (*FALSE, 'descriptive_raw_report_valid', 'owner_remains_unclosed', 'parent_forced_cleanup'):
        need(packet[key] is False)
    need(packet['provider_and_same_job_native_admission_not_checked'] is True and
         packet['cleanup_deadlines_ns'] == {} and type(packet['cleanup_deadlines_ns']) is dict)
    for key, filename in (('manifest_path', 'capture-manifest.json'), ('forensic_path', 'capture-forensics.json'),
                          ('packet_path', 'product-packet.json'), ('sample_report_path', 'sample.txt')):
        need(packet[key] == ABSOLUTE + filename)
    need(packet['cwd'] == SOURCE and same(packet['argv'],
         [COMPILER, SOURCE + '/tests/selfhost_shadow_emitter.nano', '-o',
          OUTPUT + '/single-product/product/emitter']))
    integer(controller_pid, 1, (1 << 31) - 1)
    integer(packet['parent_pid'], 1, (1 << 31) - 1)
    integer(packet['child_pid'], 1, (1 << 31) - 1)
    need(len({controller_pid, packet['parent_pid'], packet['child_pid']}) == 3)
    digest(packet['full_environment_sha256'])
    env = packet['environment']
    keys(env, ('CC', 'PATH', 'SDKROOT', 'DEVELOPER_DIR', 'NANO_SHADOW_PHASE_TRACE', 'NANO_BUILD_CACHE', 'TMPDIR'))
    need(all(value is None or type(value) is str and len(value) <= 4096 for value in env.values()))
    need(env['NANO_SHADOW_PHASE_TRACE'] == '1' and env['NANO_BUILD_CACHE'] == SOURCE + '/obj/module_cache'
         and env['TMPDIR'] == OUTPUT + '/single-product/product/tmp')
    preflight = packet['preflight']
    keys(preflight, ('report_design_checked', 'exit_design_checked', 'status_design_checked',
                     'image_metadata_checked', 'empty_cache_checked', 'query_tool', 'sample_tool'))
    need(all(preflight[name] is True for name in ('report_design_checked', 'exit_design_checked',
         'status_design_checked', 'image_metadata_checked', 'empty_cache_checked')))
    _tool(preflight['query_tool'], prepared['helpers']['query_identity']['image'])
    _tool(preflight['sample_tool'], prepared['tools']['tools']['sample'])
    need(preflight['query_tool']['path'] == QUERY and
         preflight['sample_tool']['path'] == '/usr/bin/sample')
    rows = _owner(controls, owner, streams, packet, controller_pid)
    parent = rows['compiler']
    need(parent['pid'] == packet['parent_pid'] and same(owner['controller_owner'], packet['owner_finalization']))
    integer(packet['parent_returncode'], 0, 255)
    integer(packet['parent_reap_observation_ns'])
    need(parent['returncode'] == packet['parent_returncode'] and
         parent['terminal_ns'] == packet['parent_reap_observation_ns'])
    final = packet['finalized_window']
    keys(final, FINAL_KEYS)
    need(final['kind'] == 'finalized_exit_window_custody_data_only')
    publication_identity = _publication(final['owner_manifest_storage'], owner_raw)
    for key in ('owner_manifest_checked', 'published_manifest_checked', 'raw_stream_custody_checked',
                'native_notice_source_not_checked', 'full_artifact_readback_not_checked'):
        need(final[key] is True)
    for key in ('native_identity_checked', 'raw_stack_checked', 'descriptive_raw_report_valid', *FALSE):
        need(final[key] is False)
    phase_stream = parsers.callable('phase_window', 'PhaseStream')
    stdout = phase_stream('stdout')
    stderr = phase_stream('stderr')
    stdout.feed(streams[BASE + 'capture/compiler.stdout'])
    stderr.feed(streams[BASE + 'capture/compiler.stderr'])
    need(stdout.finish() == [])
    phase_rows = stderr.finish()
    need(same(phase_rows, final['phase_rows']))
    window = _window(parent, packet)
    need(same(window, final['window']))
    parsers.callable('exit_window', 'validate_window')(phase_rows, window)
    phase_facts = parsers.callable('phase_window', 'phase_chain')(
        phase_rows, parent['pid'], packet['child_pid'])
    dispatch = phase_facts['dispatch-start']
    dispatch_ns = dispatch['monotonic_seconds'] * 1_000_000_000 + dispatch['monotonic_nanoseconds']
    need(parent['exit_observation']['exit_coverage_start_ns'] == dispatch_ns)
    for label, context_key, start_key, end_key in (
            ('pre-query', 'pre_context', 'pre_start_ns', 'pre_end_ns'),
            ('post-query', 'post_context', 'post_start_ns', 'post_end_ns')):
        context = packet[context_key]
        need(context['controller_pid'] == controller_pid and context['parent_pid'] == parent['pid'] and
             context['child_pid'] == packet['child_pid'] and context['helper_pid'] == rows[label]['pid'] and
             context['helper_returncode'] == rows[label]['returncode'] and context['executable'] == COMPILER and
             context['outer_start_ns'] == window[start_key] and context['outer_end_ns'] == window[end_key] and
             context['outer_start_ns'] <= rows[label]['spawn_start_ns'] <= rows[label]['terminal_ns'] <= context['outer_end_ns'])
    sampler = verify_sampler(parsers, controls, 'product', packet, owner, streams)
    status = packet['sampler_status']
    need(same(packet['sample_argv'], ['/usr/bin/sample', str(packet['child_pid']), '1', '10',
                                            '-file', packet['sample_report_path']]))
    need(same(packet['sample_argv'], status['argv']) and
         window['sample_start_ns'] == status['sample_start_ns'] and
         window['sample_end_ns'] == status['sampler_reap_observation_ns'])
    parsers.callable('sample_status', 'validate')(status, window=window)
    report = verify_report(parsers, 'product', packet, raw_report=raw_report, image=image,
        pre_query=streams[BASE + 'capture/pre-query.stdout'],
        post_query=streams[BASE + 'capture/post-query.stdout'], fixture_row=parent)
    return ProductRelations(parent['pid'], packet['child_pid'], parent['returncode'], sha(packet_raw),
                            sha(owner_raw), len(phase_rows), sampler, report, tuple(sorted(streams)),
                            publication_identity)
