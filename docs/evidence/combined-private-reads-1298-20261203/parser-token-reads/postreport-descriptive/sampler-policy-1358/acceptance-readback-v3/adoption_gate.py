"""I require actual independent results acceptance before changing my external entry."""
import hashlib
import json
from pathlib import Path

COMPLETE = 'sampler1358-metadata-v3-complete'
RESULTS = 'sampler1358-results-v3'


def need(value, message):
    if not value:
        raise RuntimeError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(65536):
            result.update(block)
    return result.hexdigest()


def read(path, cap=16 * 1024**2):
    with Path(path).open('rb') as stream:
        raw = stream.read(cap + 1)
    need(len(raw) <= cap, 'I retain my bounded approval/metadata input.')
    return json.loads(raw)


def approval(base, kind, scope):
    invocation = read(base / (kind + '-invocation.json'))
    review = read(base / (kind + '-review.json'))['structured_output']
    need(invocation['kind'] == kind and invocation['exit_code'] == 0 and
         invocation['timed_out'] is False and invocation['seconds'] < 900 and
         invocation['sources_unchanged'] is True and
         invocation['source_before_sha256'] == invocation['source_after_sha256'] and
         invocation['tools'] == ['Read', 'Glob', 'Grep'] and invocation['restricted'] is True and
         invocation['mcp_servers'] == [] and invocation['nested_agents_allowed'] is False and
         invocation['source_edits_allowed'] is False and review['verdict'] == 'approve' and
         review['scope'] == scope and
         all(f['severity'].lower() in ('info', 'low', 'advisory') for f in review['findings']) and
         digest(base / (kind + '-review.json')) == invocation['review_sha256'] and
         digest(base / (kind + '-prompt.txt')) == invocation['prompt_sha256'],
         'I require actual restricted independent approval of this exact scope.')
    return invocation


def require_results(root, directory, *, entry_after):
    base = directory.parent.parent
    complete = approval(base, COMPLETE, 'sampler policy complete metadata and selection controls')
    results = approval(base, RESULTS, 'sampler policy results seal and selection')
    entry = base / 'selected_epoch.py'
    relative_entry = str(entry.relative_to(root))
    for invocation, ledger in ((complete, 'current-reviewed-roadmap.txt'),
                               (results, 'results-reviewed-roadmap.txt')):
        for name, expected in invocation['source_before_sha256'].items():
            source = (directory / ledger if name == 'docs/ROADMAP.md' else
                      directory / 'selected_epoch.before.py.txt' if name == relative_entry else root / name)
            need(digest(source) == expected, 'I preserve every approved input through explicit entry/ledger aliases.')
    plan = read(directory / 'plan.json')
    expected = plan['pending_external_sha256'] if entry_after else plan['current_external_sha256']
    need(digest(entry) == expected and entry == entry.resolve(strict=True) and entry.stat().st_nlink == 1,
         'I require the actual exact external entry for this adoption phase.')
    need(digest(directory / 'selected_epoch.before.py.txt') == plan['current_external_sha256'] and
         digest(directory / 'selected_epoch.pending.py.txt') == plan['pending_external_sha256'],
         'I preserve both exact reviewed entry images.')
    record_path = directory / 'metadata-result.json'
    record = read(record_path)
    before = results['source_before_sha256']
    need(before[str(record_path.relative_to(root))] == digest(record_path) and
         record['exit_code'] == 0 and record['timed_out'] is False and
         record['review_invocation_sha256'] == digest(base / (COMPLETE + '-invocation.json')),
         'I bind actual metadata execution custody into the independent results review.')
    reservation = read(directory / 'reservation.json')
    report = Path(record['report_path'])
    need(report == report.resolve(strict=True) and report.parent == Path(reservation['artifact_root']) and
         report.parent.parent == Path(plan['metadata_output_parent']) and report.name == 'readback.json' and
         report.stat().st_size == record['report_bytes'] <= 16 * 1024**2 and
         digest(report) == record['report_sha256'] == before[str(report)],
         'I require the exact metadata report bytes accepted by the independent results review.')
    metadata = read(report)
    need(metadata['complete'] is True and metadata['metadata_only'] is True and
         metadata['workers'] == 20 and metadata['startup_children'] == 16 and
         metadata['source_cases_per_mode'] == 113 and metadata['real_owner_calls_per_mode'] == 117 and
         metadata['used_queue_views_per_mode'] == 168 and
         metadata['focused']['caller_controls'] == 84 and metadata['focused']['api_controls'] == 192 and
         metadata['count'] == sum(metadata['check_counts'].values()) and
         metadata['unique_check_labels'] == len(metadata['check_counts']) and
         metadata['checks'] == sorted(metadata['check_counts']) and
         metadata['review_invocation_sha256'] == digest(base / (COMPLETE + '-invocation.json')) and
         all(metadata[k] is False for k in ('target_reexecuted', 'native_execution',
             'source_host_authenticated', 'clock_authenticated', 'independent_full_reader_checked',
             'whole_main_approved', 'release_accepted')),
         'I require complete exact-scope metadata acceptance without an authority upgrade.')
    return plan, results, record
