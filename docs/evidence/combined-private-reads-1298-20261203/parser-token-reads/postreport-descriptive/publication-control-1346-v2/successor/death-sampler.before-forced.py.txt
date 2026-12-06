"""I retain negative death-control sampler data; I never admit an observation."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
BINDING_SHA='d6d13c50ff0fe823de862a3eb7b1802bf6d33e96d5be71125073c75c00e695bf'
_spec=importlib.util.spec_from_file_location('death_control_strict_status',BASE/'sample_status.py')
status=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(status)
require,integer,sha=status.require,status.integer,status.sha
FIELDS=(status.FIELDS-{'expected_stderr_sha256'})|{'strict_attempt'}


def verify_binding(base=BASE):
    def raw(name):
        path=base/name
        require(path.is_file() and not path.is_symlink(),'indirect or missing alarm contract bytes')
        return path.read_bytes()
    binding_raw=raw('alarm-control-contract-binding.json')
    require(sha(binding_raw)==BINDING_SHA,'changed alarm binding bytes')
    binding=json.loads(binding_raw,object_pairs_hook=status.unique)
    for name,digest in binding['files'].items():require(sha(raw(name))==digest,'changed alarm contract bytes')
    for key in ('approved_review','approved_invocation'):
        require(sha(raw(binding[key]))==binding[key+'_sha256'],'changed alarm design review custody')
    review=json.loads(raw(binding['approved_review']),object_pairs_hook=status.unique)['structured_output']
    invocation=json.loads(raw(binding['approved_invocation']),object_pairs_hook=status.unique)
    require(review['verdict']=='approve' and not any(x['severity']=='blocking' for x in review['findings']),
        'unapproved alarm control design')
    require(invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['sources_unchanged'] is True and
        invocation['source_before_sha256']==invocation['source_after_sha256'],'failed or changed alarm design review')
    matches=[digest for name,digest in invocation['source_before_sha256'].items() if name.endswith('/alarm-control-contract.md')]
    require(matches==[binding['files']['alarm-control-contract.md']],'alarm contract outside its actual design review')
    return dict(binding_sha256=BINDING_SHA,implementation_approved=False,native_execution_approved=False)


def _raw_record(row,start):
    """I reject malformed capture before permitting a strict-status refusal as data."""
    start=integer(start,'negative sampler start');spawn=integer(row['spawn_start_ns'],'negative sampler spawn')
    returned=integer(row['spawn_returned_ns'],'negative sampler spawn return');end=integer(row['terminal_ns'],'negative sampler reap')
    require(start<=spawn<=returned<end<=start+status.SAMPLE_NS,'negative sampler outside its original bracket')
    require(row['setup_error'] is None and not row['io_errors'] and not row['callback_errors'] and not row['exit_refusals'],
        'negative sampler capture errors')
    require(row['reap_after_finalizers'] is True and row['cleanup_decided'] is False and row['forced_cleanup'] is False and
        row['forced_actions']==[],'negative sampler forced cleanup or missing finalizer policy')
    code=integer(row['returncode'],'negative sampler natural returncode')
    require(code<=255,'invalid negative sampler natural exit code')
    argv=list(row['argv']);status.expected_stderr(argv)
    pid=integer(row['pid'],'negative sampler PID',1);target=int(argv[1]);require(pid!=target,'colliding negative sampler PIDs')
    require(type(row['label']) is str and status.re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}',row['label']) is not None,
        'invalid negative sampler label')
    require(set(row['channels'])=={'stdout','stderr'} and set(row['buffers'])=={'stdout','stderr'},'negative sampler stream schema')
    pipes={}
    for name,state in row['channels'].items():
        require(state['end']=='eof' and state['retention_valid'] is True and state['limit_exceeded'] is False and
            type(state['retention_limit']) is int and state['retention_limit']==status.LIMIT,'negative sampler overflow or incomplete EOF')
        zero=integer(state['first_read_zero_ns'],'negative sampler zero read')
        done=integer(state['eof_processing_complete_ns'],'negative sampler finalizer')
        require(start<zero<=done<=end,'negative sampler EOF/finalizer/reap order')
        total=integer(state['total_bytes'],'negative sampler total bytes');retained=integer(state['retained_bytes'],'negative sampler retained bytes')
        body=bytes(row['buffers'][name])
        require(total==retained==len(body)<=status.LIMIT,'negative sampler truncated raw bytes')
        pipes[name]=dict(eof=True,first_read_zero_ns=zero,eof_processing_complete_ns=done,total_bytes=total,
            retained_bytes=retained,raw_hex=body.hex(),sha256=sha(body))
    return dict(kind='death_control_sampler_v1',clock='CLOCK_MONOTONIC',label=row['label'],sampler_pid=pid,target_pid=target,
        argv=argv,sample_start_ns=start,sampler_reap_observation_ns=end,normal_exit=True,returncode=code,forced_cleanup=False,pipes=pipes)


def record_from_row(row,*,sample_start_ns):
    try:record=_raw_record(row,sample_start_ns)
    except status.StatusRefusal:raise
    except (KeyError,IndexError,TypeError,ValueError,UnicodeError,OverflowError) as error:
        raise status.StatusRefusal('I refuse malformed negative sampler capture.') from error
    # Only a structurally sound, naturally finalized row reaches this call.
    try:status.record_from_row(row,sample_start_ns=sample_start_ns)
    except status.StatusRefusal as error:record['strict_attempt']=dict(accepted=False,refusal_text=str(error))
    else:record['strict_attempt']=dict(accepted=True,refusal_text=None)
    require(set(record)==FIELDS,'changed negative sampler record schema')
    return copy.deepcopy(record)


def bind_finalized(record,manifest,owner_directory):
    """I rebind my actual negative row to finalized metadata and retained file bytes.

    My caller must first check the concrete owner's published manifest/readback.
    This is point-in-time custody inside that controller, never isolation.
    """
    import os
    import stat
    require(record['kind']=='death_control_sampler_v1' and record['label']=='sample','foreign finalized negative sampler')
    rows=[row for row in manifest['processes'] if row.get('label')=='sample']
    require(len(rows)==1,'ambiguous finalized negative sampler')
    row=rows[0]
    for field,expected in (('pid',record['sampler_pid']),('argv',record['argv']),('returncode',record['returncode']),
                           ('terminal_ns',record['sampler_reap_observation_ns'])):
        require(type(row.get(field)) is type(expected) and row[field]==expected,'changed finalized negative sampler '+field)
    require(row.get('capture_complete') is True and row.get('setup_error') is None and row.get('forced_actions')==[] and
        row.get('io_errors')==[] and row.get('callback_errors')==[],'incomplete finalized negative sampler custody')
    directory=Path(owner_directory)
    require(directory.is_absolute() and directory==directory.resolve(strict=True),'indirect finalized negative sampler directory')
    for name,pipe in record['pipes'].items():
        file=row['files'][name];state=row['channels'][name];path=directory/('sample.'+name)
        require(file.get('path')==str(path) and file.get('sha256')==pipe['sha256'] and
            type(file.get('bytes')) is int and file['bytes']==pipe['retained_bytes']==pipe['total_bytes'],
            'changed finalized negative sampler stream custody')
        require(state.get('end')=='eof' and state.get('retention_valid') is True and
            type(state.get('retained_bytes')) is int and state['retained_bytes']==state.get('total_bytes')==file['bytes'] and
            state.get('first_read_zero_ns')==pipe['first_read_zero_ns'] and
            state.get('eof_processing_complete_ns')==pipe['eof_processing_complete_ns'],
            'changed finalized negative sampler EOF custody')
        with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC),'rb') as stream:
            before=os.fstat(stream.fileno())
            require(stat.S_ISREG(before.st_mode) and before.st_nlink==1 and before.st_size==file['bytes']<=status.LIMIT,
                'invalid finalized negative sampler stream file')
            raw=stream.read(status.LIMIT+1);after=os.fstat(stream.fileno())
            keys=('st_dev','st_ino','st_mode','st_nlink','st_size','st_mtime_ns','st_ctime_ns')
            require(all(getattr(before,key)==getattr(after,key) for key in keys) and len(raw)==file['bytes'] and sha(raw)==pipe['sha256'],
                'changed finalized negative sampler retained bytes')
    return dict(finalized_sampler_metadata_checked=True,retained_sampler_bytes_checked=True,full_artifact_readback_not_checked=True)
