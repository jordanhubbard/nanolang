"""I bind reports and image data; source-host observations remain unauthenticated."""
from dataclasses import dataclass
import stat

from .contracts import canonical, digest, integer, keys, need, same, sha
from .samplers import OUTPUT

MAX_REPORT = 64 * 1024 ** 2
CUSTODY_KEYS = ('path', 'metadata', 'sha256', 'reverified_after_owner_finalization',
                'descriptor_open', 'close_error', 'full_artifact_readback_not_checked')
METADATA_KEYS = ('device', 'inode', 'size', 'links', 'mode', 'mtime_ns', 'ctime_ns')
DISK_KEYS = ('clock', 'realpath_before_hex', 'realpath_after_hex', 'realpath_before_ns',
             'realpath_after_ns', 'sha256_before', 'sha256_after', 'sha256_before_ns',
             'sha256_after_ns', 'original_launch_ns', 'original_terminal_ns')


@dataclass(frozen=True, slots=True)
class ReportRelations:
    route: str
    mode: str
    report_path: str
    report_bytes: int
    report_sha256: str | None
    image_sha256: str
    parsed_report_sha256: str | None
    reported_presence_and_bytes_bound: bool = True
    source_host_custody_authenticated: bool = False
    clock_authenticated: bool = False
    native_execution: bool = False
    independent_full_reader_checked: bool = False


def disk_guard(value, *, image_sha256, executable, owner_row):
    """I compare reported path/hash/clocks; I do no source-host path lookup."""
    keys(value, DISK_KEYS)
    digest(image_sha256)
    need(type(executable) is str and executable.startswith('/') and executable.isascii())
    need(value['clock'] == 'CLOCK_MONOTONIC')
    encoded = executable.encode('ascii').hex()
    need(value['realpath_before_hex'] == value['realpath_after_hex'] == encoded and
         value['sha256_before'] == value['sha256_after'] == image_sha256)
    for key in DISK_KEYS:
        if key.endswith('_ns'):
            integer(value[key])
    need(value['original_launch_ns'] == owner_row['spawn_start_ns'] and
         value['original_terminal_ns'] == owner_row['terminal_ns'])
    need(value['realpath_before_ns'] <= value['sha256_before_ns'] <=
         value['original_launch_ns'] <= value['original_terminal_ns'] <=
         value['realpath_after_ns'] <= value['sha256_after_ns'])


def report_custody(value, *, relative, raw, absent=False, allow_empty=False):
    keys(value, CUSTODY_KEYS)
    need(value['path'] == OUTPUT + '/' + relative and value['descriptor_open'] is False and
         value['close_error'] is None and value['full_artifact_readback_not_checked'] is True)
    if absent:
        need(raw is None and value['metadata'] is None and value['sha256'] is None and
             value['reverified_after_owner_finalization'] is False)
        return
    need(type(raw) is bytes and (0 if allow_empty else 1) <= len(raw) <= MAX_REPORT)
    need(value['reverified_after_owner_finalization'] is True)
    digest(value['sha256'])
    need(value['sha256'] == sha(raw))
    metadata = value['metadata']
    keys(metadata, METADATA_KEYS)
    for item in metadata.values():
        integer(item)
    need(metadata['inode'] > 0 and metadata['links'] == 1 and
         metadata['size'] == len(raw) and stat.S_ISREG(metadata['mode']))


def verify_report(parsers, route, data, *, raw_report, image, pre_query=None,
                  post_query=None, fixture_row):
    need(route in ('live', 'alarm', 'forced', 'product') and type(data) is dict)
    need(type(image) is bytes and 0 < len(image) <= 256 * 1024 ** 2)
    image_hash = sha(image)
    base = 'single-product/observer/' if route == 'product' else 'controls/' + route + '/'
    relative = base + 'sample.txt'
    custody = data['report_custody']
    if route in ('alarm', 'forced'):
        keys(custody, ('mode', 'absence_rechecked_after_finalization', 'report',
                       'descriptive_raw_report_valid'))
        mode = custody['mode']
        need(mode in ('present', 'absent-after-sampler') and data['report_mode'] == mode and
             custody['descriptive_raw_report_valid'] is False)
        absent = mode == 'absent-after-sampler'
        need(custody['absence_rechecked_after_finalization'] is absent)
        report_custody(custody['report'], relative=relative, raw=raw_report,
                       absent=absent, allow_empty=route == 'forced')
        disk_guard(data['disk_guard'], image_sha256=image_hash,
                   executable=fixture_row['argv'][0], owner_row=fixture_row)
        return ReportRelations(route, mode, relative, 0 if absent else len(raw_report),
                               None if absent else sha(raw_report), image_hash, None)
    report_custody(custody, relative=relative, raw=raw_report)
    status = data['sampler_status']
    function = 'read_product_report' if route == 'product' else 'read_fixture_report'
    derived = parsers.callable('sample_report', function)(
        raw_report, image, pre_packet=pre_query, post_packet=post_query,
        pre_context=data['pre_context'], post_context=data['post_context'],
        sample_start_ns=status['sample_start_ns'],
        sample_end_ns=status['sampler_reap_observation_ns'], disk_guard=data['disk_guard'])
    need(same(derived, data['report_data' if route == 'product' else 'report']))
    disk_guard(data['disk_guard'], image_sha256=image_hash,
               executable=fixture_row['argv'][0], owner_row=fixture_row)
    return ReportRelations(route, 'present', relative, len(raw_report), sha(raw_report),
                           image_hash, sha(canonical(derived)))
