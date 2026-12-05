"""I bind one reported preparatory capture; I authenticate no source host."""
from dataclasses import dataclass
import hashlib
import re
import reader_inputs as inputs
import helper_command_deadline as deadline

MAX_MANIFEST=32*1024**2
MAX_STREAM=8*1024**2
MAX_TICKS=131072
MAX_SIGNALS=128
ROOT_KEYS=('kind','clock','processes','ticks','memory_prefix_limit','callback_memory_bounded_by_pump','descriptive_only','acceptance','controller_owner')
PROCESS_KEYS=('label','pid','argv','cwd','spawn_start_ns','spawn_returned_ns','terminal_ns','returncode','setup_error','channels','forced_actions','callback_errors','callback_brackets','io_errors','capture_complete','exit_observation','files')
CHANNEL_KEYS=('registered','nonblocking','end','end_ns','retention_valid','retained_bytes','total_bytes','memory_truncated','first_read_zero_ns','eof_processing_complete_ns','retention_limit','limit_exceeded')
OWNER_KEYS=('cancellation_signals_deferred','interrupted','first_signal','first_signal_monotonic_ns','signal_clock_failure','signal_count','handler_restoration_errors','initial_dispositions','initial_mask','finalization_complete','native_ownership_controls_not_checked')
EXIT_KEYS=('exit_notice_required','exit_refusals','exit_iterations','exit_wait_policy','forced_cleanup','exit_coverage_start_ns','exit_coverage_index','exit_origin_kind','exit_notice_ns','registration','last_prior_poll_ns','polls','errors','queue_closed','wait_policy_kind')
PENDING=('original_owner_caller_publication_and_outer_outcome','source_host_clock_signal_census_environment_session_and_stream_identity_authentication','raw_helper_caller_same_prepared_inventory_bindings_and_resource_image_semantics','trusted_package_full_reader_main_native_and_release')

class CaptureRefusal(RuntimeError):pass
class _Invalid(RuntimeError):pass

@dataclass(frozen=True,slots=True)
class Result:
    manifest_sha256:str
    stdout_sha256:str
    stderr_sha256:str
    stdout_bytes:int
    stderr_bytes:int
    label:str
    pid:int
    argv:tuple
    cwd:str
    tick_count:int
    initial_signal_dispositions:int
    wait_deadline_ns:int
    completion_ns:int
    semantic_obligations:tuple
    reported_capture_relations_match:bool=True
    source_host_authenticated:bool=False
    clock_authenticated:bool=False
    signal_census_checked:bool=False
    child_environment_session_authenticated:bool=False
    source_stream_identity_checked:bool=False
    actual_owner_exit_qualified:bool=False
    publication_caller_outcome_checked:bool=False
    tool_SDK_images_authenticated:bool=False
    full_preparation_semantics_checked:bool=False
    independent_full_reader_checked:bool=False
    whole_main_approved:bool=False
    native_execution:bool=False
    release_accepted:bool=False

def _need(ok):
    if not ok:raise _Invalid('I refuse my reported helper capture.')
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _refuse():
    try:raise CaptureRefusal('I refuse my reported helper capture.')
    except CaptureRefusal as error:
        error.__cause__=None;error.__context__=None;error.__suppress_context__=False
        raise

def _verify(manifest_raw,stdout_raw,stderr_raw,expected_label,expected_argv,expected_cwd,expected_capture_directory,expected_seconds):
    roots=inputs.roots
    for cap in (MAX_MANIFEST,MAX_STREAM,MAX_TICKS,MAX_SIGNALS):_need(type(cap) is int and cap>0)
    _need(type(manifest_raw) is bytes and 0<len(manifest_raw)<=MAX_MANIFEST)
    for raw in (stdout_raw,stderr_raw):_need(type(raw) is bytes and len(raw)<=MAX_STREAM)
    _need(type(expected_label) is str and re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}',expected_label) is not None)
    _need(type(expected_argv) is tuple and 1<=len(expected_argv)<=64)
    for arg in expected_argv:inputs._text(arg);_need(type(arg) is str and len(arg.encode('utf-8'))<=4096)
    inputs._absolute(expected_cwd);inputs._absolute(expected_capture_directory)
    _need(type(expected_seconds) is int and 0<expected_seconds<=60)
    value=inputs._json(manifest_raw,MAX_MANIFEST);_need(manifest_raw==inputs._encode(value));roots._keys(value,ROOT_KEYS)
    _need(value['kind']=='owned_process_capture_only' and value['clock']=='CLOCK_MONOTONIC')
    roots._int(value['memory_prefix_limit'],MAX_STREAM,MAX_STREAM)
    _need(value['callback_memory_bounded_by_pump'] is False and value['descriptive_only'] is True and value['acceptance'] is False)
    processes=value['processes'];_need(type(processes) is list and len(processes)==1);row=processes[0];roots._keys(row,PROCESS_KEYS)
    _need(row['label']==expected_label and row['cwd']==expected_cwd and type(row['argv']) is list and tuple(row['argv'])==expected_argv)
    roots._int(row['pid'],1);roots._int(row['returncode'],0,0)
    for key in ('spawn_start_ns','spawn_returned_ns','terminal_ns'):roots._int(row[key])
    _need(row['setup_error'] is None and row['capture_complete'] is True)
    for key in ('forced_actions','callback_errors','callback_brackets','io_errors'):_need(row[key]==[])
    roots._keys(row['channels'],('stdout','stderr'));roots._keys(row['files'],('stdout','stderr'))
    completions=[];zeros=[]
    for name,raw in (('stdout',stdout_raw),('stderr',stderr_raw)):
        channel=row['channels'][name];file=row['files'][name];roots._keys(channel,CHANNEL_KEYS);roots._keys(file,('path','bytes','sha256'))
        _need(channel['registered'] is False and channel['nonblocking'] is True and channel['end']=='eof' and channel['retention_valid'] is True)
        _need(channel['memory_truncated'] is False and channel['limit_exceeded'] is False)
        roots._int(channel['retention_limit'],MAX_STREAM,MAX_STREAM)
        for key in ('retained_bytes','total_bytes'):roots._int(channel[key],0,MAX_STREAM)
        roots._int(file['bytes'],0,MAX_STREAM);roots._hex(file['sha256'])
        _need(channel['retained_bytes']==channel['total_bytes']==file['bytes']==len(raw) and file['sha256']==_sha(raw))
        _need(file['path']==expected_capture_directory+'/'+expected_label+'.'+name)
        for key in ('first_read_zero_ns','end_ns','eof_processing_complete_ns'):roots._int(channel[key])
        _need(row['spawn_returned_ns']<=channel['first_read_zero_ns']<=channel['end_ns']<=channel['eof_processing_complete_ns']<=row['terminal_ns'])
        completions.append(channel['eof_processing_complete_ns']);zeros.append(channel['first_read_zero_ns'])
    wait_deadline,completion=deadline.verify(row['spawn_start_ns'],row['spawn_returned_ns'],row['terminal_ns'],*completions,expected_seconds)
    ticks=value['ticks'];_need(type(ticks) is list and 2<=len(ticks)<=MAX_TICKS and len(ticks)%2==0)
    for tick in ticks:roots._int(tick)
    _need(all(left<=right for left,right in zip(ticks,ticks[1:])) and row['spawn_returned_ns']<=ticks[0]<=min(zeros) and ticks[-1]>=row['terminal_ns'])
    exit=row['exit_observation'];roots._keys(exit,EXIT_KEYS)
    for key in ('exit_notice_required','forced_cleanup'):_need(exit[key] is False)
    for key in ('exit_refusals','exit_iterations','exit_wait_policy','polls','errors'):_need(exit[key]==[])
    for key in ('exit_coverage_start_ns','exit_coverage_index','exit_notice_ns','registration','last_prior_poll_ns','queue_closed'):_need(exit[key] is None)
    _need(exit['exit_origin_kind']=='unavailable' and exit['wait_policy_kind']=='controller_requested_timeout_attestation')
    owner=value['controller_owner'];roots._keys(owner,OWNER_KEYS)
    for key in ('cancellation_signals_deferred','finalization_complete','native_ownership_controls_not_checked'):_need(owner[key] is True)
    for key in ('interrupted','signal_clock_failure'):_need(owner[key] is False)
    for key in ('first_signal','first_signal_monotonic_ns'):_need(owner[key] is None)
    roots._int(owner['signal_count'],0,0);_need(owner['handler_restoration_errors']==[] and owner['initial_mask']==[])
    dispositions=owner['initial_dispositions'];_need(type(dispositions) is dict and 3<=len(dispositions)<=MAX_SIGNALS)
    for signal,tag in dispositions.items():
        _need(re.fullmatch(r'[1-9][0-9]{0,2}',signal) is not None and 1<=int(signal)<=MAX_SIGNALS)
        _need(tag in ('SIG_DFL','SIG_IGN_restored_by_Popen','default_int_handler'))
        _need(tag!='default_int_handler' or signal=='2')
    _need(dispositions.get('1')==dispositions.get('15')=='SIG_DFL' and dispositions.get('2')=='default_int_handler')
    return Result(_sha(manifest_raw),_sha(stdout_raw),_sha(stderr_raw),len(stdout_raw),len(stderr_raw),row['label'],row['pid'],expected_argv,row['cwd'],len(ticks),len(dispositions),wait_deadline,completion,PENDING)

def verify(manifest_raw,stdout_raw,stderr_raw,expected_label,expected_argv,expected_cwd,expected_capture_directory,expected_seconds):
    ok=False;result=None
    try:result=_verify(manifest_raw,stdout_raw,stderr_raw,expected_label,expected_argv,expected_cwd,expected_capture_directory,expected_seconds);ok=True
    except Exception:pass
    if not ok:_refuse()
    return result
