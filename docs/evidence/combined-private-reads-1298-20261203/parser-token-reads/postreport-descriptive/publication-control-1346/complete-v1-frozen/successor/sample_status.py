"""I validate bounded sampler status data; I grant no native or product acceptance."""
import hashlib
import json
import os
from pathlib import Path
import re

BASE=Path(__file__).resolve().parent
TOOL='/usr/bin/sample'
LIMIT=8192
SAMPLE_NS=1_800_000_000
BINDING_SHA='a755775701371b3e3ca45dae95e76062cf8a2696341a83a8f1b70c4cffe765f7'
FIELDS={'kind','clock','label','sampler_pid','target_pid','argv','sample_start_ns',
        'sampler_reap_observation_ns','normal_exit','returncode','forced_cleanup','pipes','expected_stderr_sha256'}
PIPE_FIELDS={'eof','first_read_zero_ns','eof_processing_complete_ns','total_bytes','retained_bytes','raw_hex','sha256'}


class StatusRefusal(RuntimeError):pass


def require(value,message):
    if not value:raise StatusRefusal('I refuse '+message+'.')


def sha(raw):return hashlib.sha256(raw).hexdigest()


def integer(value,name,minimum=0):
    require(type(value) is int and value>=minimum,'an invalid '+name)
    return value


def exact(row,fields,name):require(type(row) is dict and set(row)==fields,'a changed '+name+' schema')


def unique(pairs):
    result={}
    for key,value in pairs:
        require(key not in result,'duplicate binding keys');result[key]=value
    return result


def verified_bytes(name):
    """I read my admitted bundle; an unbound standalone caller must refuse."""
    try:
        reader=globals().get('_bundle_data')
        body=reader.verified_bytes(name)
        require(type(body) is bytes,'a missing or invalid verified bundle-data reader')
        return body
    except Exception:
        require(False,'a missing or invalid verified bundle-data reader')


def verify_binding(base=BASE):
    def read(name):
        require(type(base) is type(BASE) and base==BASE,'a foreign verified contract base')
        return verified_bytes(name)
    raw=read('sample-status-contract-binding.json')
    require(sha(raw)==BINDING_SHA,'changed status binding bytes')
    binding=json.loads(raw,object_pairs_hook=unique)
    for name,digest in binding['files'].items():require(sha(read(name))==digest,'changed reviewed status bytes: '+name)
    review_name='current-postreport-sample-status-design-schema-fixed-1298-review.json'
    review=json.loads(read(review_name),object_pairs_hook=unique)['structured_output']
    invocation=json.loads(read(review_name.replace('-review.json','-invocation.json')),object_pairs_hook=unique)
    require(review['verdict']=='approve' and not any(r['severity']=='blocking' for r in review['findings']),
            'unapproved status design')
    require(invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['sources_unchanged'] is True and
            invocation['source_before_sha256']==invocation['source_after_sha256'],'a failed or changed-source design review')
    for name in ('sample-status-contract.md',):
        matches=[value for key,value in invocation['source_before_sha256'].items() if key.endswith('/'+name)]
        require(matches==[sha(read(name))],'status bytes outside the actual review')
    return dict(binding_sha256=BINDING_SHA,implementation_approved=False,native_execution_approved=False)


def argv_for(target_pid,report_path):
    tool=TOOL
    integer(target_pid,'target PID',1)
    require(type(tool) is str and os.path.isabs(tool) and '\0' not in tool,'an invalid sampler executable')
    path=os.fspath(report_path)
    require(type(path) is str and os.path.isabs(path) and not any(c in path for c in '\r\n\0'),
            'an invalid absolute report argv')
    result=[tool,str(target_pid),'1','10','-file',path]
    expected_stderr(result)
    return result


def expected_stderr(argv):
    tool=TOOL
    require(type(argv) is list and len(argv)==6 and all(type(arg) is str for arg in argv),'invalid sampler argv types')
    require(argv[0]==tool and os.path.isabs(tool) and '\0' not in tool and argv[2:5]==['1','10','-file'],
            'changed sampler command options')
    require(re.fullmatch(r'[1-9][0-9]*',argv[1]) is not None,'a noncanonical sampler target PID')
    require(os.path.isabs(argv[5]) and not any(c in argv[5] for c in '\r\n\0'),'invalid report argv bytes')
    pid=argv[1].encode('ascii')
    try:path=os.fsencode(argv[5])
    except UnicodeError as error:raise StatusRefusal('I refuse unencodable report argv bytes.') from error
    raw=(b'Sampling process '+pid+b' for 1 second with 10 milliseconds of run time between samples\n'
         b'Sampling completed, processing symbols...\nSample analysis of process '+pid+b' written to file '+path+b'\n')
    require(len(raw)<=LIMIT,'expected sampler status beyond8192bytes')
    return raw


def validate(record,*,window=None):
    exact(record,FIELDS,'sampler record')
    require(type(record['kind']) is str and record['kind']=='owned_sampler_status_v1' and
            type(record['clock']) is str and record['clock']=='CLOCK_MONOTONIC','changed sampler record identity')
    require(type(record['label']) is str and re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}',record['label']) is not None,
            'an invalid sampler label')
    target=integer(record['target_pid'],'target PID',1);sampler=integer(record['sampler_pid'],'sampler PID',1)
    require(target!=sampler,'colliding sampler and target PIDs')
    expected=expected_stderr(record['argv'])
    require(record['argv'][1]==str(target),'a sampler argv/target mismatch')
    start=integer(record['sample_start_ns'],'sample start');end=integer(record['sampler_reap_observation_ns'],'sampler reap')
    require(start<end<=start+SAMPLE_NS,'a sampler outside its original1800msbracket')
    require(record['normal_exit'] is True and type(record['returncode']) is int and record['returncode']==0 and
            record['forced_cleanup'] is False,'a failed, signaled or forced sampler')
    require(type(record['expected_stderr_sha256']) is str and record['expected_stderr_sha256']==sha(expected),
            'a changed expected sampler status hash')
    exact(record['pipes'],{'stdout','stderr'},'sampler pipes')
    bodies={}
    for name,row in record['pipes'].items():
        exact(row,PIPE_FIELDS,'sampler '+name)
        require(row['eof'] is True,'a sampler pipe without real EOF')
        zero=integer(row['first_read_zero_ns'],'sampler zero read');done=integer(row['eof_processing_complete_ns'],'sampler EOF processing')
        require(start<zero<=done<=end,'reversed sampler EOF/finalizer/reap stamps')
        total=integer(row['total_bytes'],'sampler total bytes');retained=integer(row['retained_bytes'],'sampler retained bytes')
        require(total==retained<=LIMIT,'overflow or incomplete sampler retention')
        raw_hex=row['raw_hex']
        require(type(raw_hex) is str and len(raw_hex)==2*retained and re.fullmatch(r'(?:[0-9a-f]{2})*',raw_hex) is not None,
                'noncanonical or mismatched sampler hex')
        raw=bytes.fromhex(raw_hex)
        require(type(row['sha256']) is str and row['sha256']==sha(raw),'a changed sampler stream hash')
        bodies[name]=raw
    require(bodies==dict(stdout=b'',stderr=expected),'unexpected whole sampler status bytes')
    if window is not None:
        require(type(window) is dict,'a missing final parent window')
        for name,value in (('sample_start_ns',start),('sample_end_ns',end)):
            require(type(window.get(name)) is int and window[name]==value,'a sampler/parent-window '+name+' mismatch')
        require(type(window.get('post_start_ns')) is int and end<=window['post_start_ns'],
                'sampler status outside the pre-post-query boundary')
        require(type(window.get('reap_observation_ns')) is int and end<window['reap_observation_ns'],
                'colliding sampler and original-parent reap fields')
    return dict(kind='sampler_status_data_validation',data_valid=True,implementation_approved=False,native_execution_approved=False)


def _record_from_row(row,*,sample_start_ns):
    """I bind actual retained row data; the owner must finalize and revalidate it."""
    start=integer(sample_start_ns,'sampler start')
    spawn=integer(row['spawn_start_ns'],'sampler spawn start')
    returned=integer(row['spawn_returned_ns'],'sampler spawn return')
    require(start<=spawn<=returned,'a sample start after spawn or reversed spawn clocks')
    require(row.get('reap_after_finalizers') is True,'sampler reap without the finalizer policy')
    require(row['setup_error'] is None and not row['io_errors'] and not row['callback_errors'] and not row['exit_refusals'],
            'sampler capture errors')
    pipes={}
    for name,state in row['channels'].items():
        require(state['end']=='eof' and state['retention_valid'] and not state['limit_exceeded'] and
                state['retention_limit']==LIMIT,'uncapped or incomplete sampler capture')
        raw=bytes(row['buffers'][name])
        pipes[name]=dict(eof=True,first_read_zero_ns=state['first_read_zero_ns'],
            eof_processing_complete_ns=state['eof_processing_complete_ns'],total_bytes=state['total_bytes'],
            retained_bytes=state['retained_bytes'],raw_hex=raw.hex(),sha256=sha(raw))
    record=dict(kind='owned_sampler_status_v1',clock='CLOCK_MONOTONIC',label=row['label'],sampler_pid=row['pid'],
        target_pid=int(row['argv'][1]),argv=list(row['argv']),sample_start_ns=sample_start_ns,
        sampler_reap_observation_ns=row['terminal_ns'],normal_exit=type(row['returncode']) is int and row['returncode']>=0,
        returncode=row['returncode'],forced_cleanup=bool(row['forced_cleanup'] or row['forced_actions'] or row['cleanup_decided']),
        pipes=pipes,expected_stderr_sha256=sha(expected_stderr(row['argv'])))
    validate(record)
    return record


def record_from_row(row,*,sample_start_ns):
    """I preserve malformed-row refusal; my caller retains manifest/prefix files."""
    try:return _record_from_row(row,sample_start_ns=sample_start_ns)
    except StatusRefusal:raise
    except (KeyError,IndexError,TypeError,ValueError,UnicodeError,OverflowError) as error:
        raise StatusRefusal('I refuse malformed owned sampler row data.') from error
