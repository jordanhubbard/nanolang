"""I validate expected owned-sampler cleanup data; I grant no observation."""
import copy
import importlib.util
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
BINDING_SHA='e48476233e8b5b79125e6c10f5c05ab511b273a279474c7bd4b4e5d53f55ae35'
CONTROL_NS=250_000_000
CLEANUP_NS=500_000_000
REASON='I exercise owned sampler timeout cleanup.'
REFUSAL='I refuse a failed, signaled or forced sampler.'
FIELDS=set('kind clock label sampler_pid target_pid argv sample_start_ns control_deadline_ns refusal_ns cleanup_deadline_ns sampler_reap_observation_ns returncode forced_cleanup forced_actions pipes startup strict_refusal_text'.split())


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


status=load('forced_strict_status','sample_status.py')
checks=load('forced_fixture_checks','fixture_checks.py')
custody=load('forced_stream_custody','sampler_custody.py')
require,integer,sha=status.require,status.integer,status.sha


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
    def raw(name):
        require(type(base) is type(BASE) and base==BASE,'a foreign verified forced contract base')
        return verified_bytes(name)
    value=raw('forced-sampler-contract-binding.json');require(sha(value)==BINDING_SHA,'changed forced binding bytes')
    binding=json.loads(value,object_pairs_hook=status.unique)
    for name,digest in binding['files'].items():require(sha(raw(name))==digest,'changed forced contract input')
    for key in ('approved_review','approved_invocation'):
        require(sha(raw(binding[key]))==binding[key+'_sha256'],'changed forced design review custody')
    review=json.loads(raw(binding['approved_review']),object_pairs_hook=status.unique)['structured_output']
    invocation=json.loads(raw(binding['approved_invocation']),object_pairs_hook=status.unique)
    require(review['verdict']=='approve' and not any(f['severity']=='blocking' for f in review['findings']),'unapproved forced design')
    require(invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['sources_unchanged'] is True and
        invocation['source_before_sha256']==invocation['source_after_sha256'],'failed or changed forced design review')
    matches=[digest for name,digest in invocation['source_before_sha256'].items() if name.endswith('/forced-sampler-contract.md')]
    require(matches==[binding['files']['forced-sampler-contract.md']],'forced contract outside its approving review')
    return dict(binding_sha256=BINDING_SHA,implementation_approved=False,native_execution_approved=False)


def startup_from_row(row,*,observed_ns):
    first=status.expected_stderr(row['argv']).splitlines(keepends=True)[0]
    require(bytes(row['buffers']['stdout'])==b'' and bytes(row['buffers']['stderr'])==first,'unknown or partial forced sampler startup bytes')
    require(row['terminal_ns'] is None and row['process'].returncode is None and row['forced_actions']==[] and
        all(s['end'] is None and s['first_read_zero_ns'] is None and s['eof_processing_complete_ns'] is None
            for s in row['channels'].values()),'terminal or EOF sampler before forced cleanup')
    stamp=integer(observed_ns,'forced startup stamp')
    require(row['spawn_returned_ns']<=stamp,'forced startup before spawn return')
    return dict(observed_ns=stamp,stdout_bytes=0,stdout_sha256=sha(b''),stderr_bytes=len(first),stderr_sha256=sha(first))


def _record(row,start,startup,refusal_ns):
    start=integer(start,'forced sample start');refusal=integer(refusal_ns,'forced refusal stamp')
    spawn=integer(row['spawn_start_ns'],'forced spawn');returned=integer(row['spawn_returned_ns'],'forced spawn return')
    end=integer(row['terminal_ns'],'forced sampler reap');deadline=start+CONTROL_NS;cleanup=deadline+CLEANUP_NS
    require(start<=spawn<=returned<end and deadline<=refusal<=end<=cleanup,'forced sample outside fixed control bounds')
    require(row['setup_error'] is None and row['io_errors']==[] and row['callback_errors']==[] and row['exit_refusals']==[],
        'forced sampler capture errors')
    require(all(row[key] is True for key in ('owned_session','cleanup_decided','forced_cleanup','reap_after_finalizers')),
        'missing forced ownership/cleanup policy')
    require(type(row['returncode']) is int and row['returncode']==-9,'forced sampler without SIGKILL returncode')
    require(row['label']=='sample' and type(row['pid']) is int and row['pid']>0,'foreign forced sampler label/PID')
    argv=list(row['argv']);expected=status.expected_stderr(argv);first=expected.splitlines(keepends=True)[0]
    require(row['pid']!=int(argv[1]),'colliding forced sampler and target PID')
    status.exact(startup,{'observed_ns','stdout_bytes','stdout_sha256','stderr_bytes','stderr_sha256'},'forced startup')
    stamp=integer(startup['observed_ns'],'forced startup stamp')
    require(returned<=stamp<deadline and type(startup['stdout_bytes']) is int and startup['stdout_bytes']==0 and
        startup['stdout_sha256']==sha(b'') and type(startup['stderr_bytes']) is int and startup['stderr_bytes']==len(first) and
        startup['stderr_sha256']==sha(first),'changed forced startup receipt')
    actions=row['forced_actions'];require(type(actions) is list and len(actions)==1,'multiple or missing forced sampler actions')
    action=actions[0];status.exact(action,{'reason','group','monotonic_ns','call_completed'},'forced action')
    moment=integer(action['monotonic_ns'],'forced action stamp')
    require(action['reason']==REASON and action['group'] is True and action['call_completed'] is True and
        refusal<=moment<=end,'failed, absent or mistimed forced sampler action')
    require(set(row['channels'])==set(row['buffers'])=={'stdout','stderr'},'forced stream schema')
    pipes={}
    for name,state in row['channels'].items():
        require(state['end']=='eof' and state['retention_valid'] is True and state['limit_exceeded'] is False and
            type(state['retention_limit']) is int and state['retention_limit']==status.LIMIT,'forced capture without capped real EOF')
        zero=integer(state['first_read_zero_ns'],'forced EOF');done=integer(state['eof_processing_complete_ns'],'forced finalizer')
        require(start<zero and moment<=zero<=done<=end,'forced EOF/finalizer/reap preceding action')
        total=integer(state['total_bytes'],'forced total bytes');retained=integer(state['retained_bytes'],'forced retained bytes')
        body=bytes(row['buffers'][name]);require(total==retained==len(body)<=status.LIMIT,'forced raw bytes truncated or overflowing')
        require(body==b'' if name=='stdout' else len(body)>=len(first) and expected.startswith(body),'unknown final forced sampler bytes')
        pipes[name]=dict(eof=True,first_read_zero_ns=zero,eof_processing_complete_ns=done,total_bytes=total,
            retained_bytes=retained,raw_hex=body.hex(),sha256=sha(body))
    return dict(kind='forced_control_sampler_v1',clock='CLOCK_MONOTONIC',label='sample',sampler_pid=row['pid'],target_pid=int(argv[1]),
        argv=argv,sample_start_ns=start,control_deadline_ns=deadline,refusal_ns=refusal,cleanup_deadline_ns=cleanup,
        sampler_reap_observation_ns=end,returncode=-9,forced_cleanup=True,forced_actions=copy.deepcopy(actions),pipes=pipes,startup=copy.deepcopy(startup))


def record_from_row(row,*,sample_start_ns,startup,refusal_ns):
    try:record=_record(row,sample_start_ns,startup,refusal_ns)
    except status.StatusRefusal:raise
    except (KeyError,IndexError,TypeError,ValueError,UnicodeError,OverflowError) as error:
        raise status.StatusRefusal('I refuse malformed forced sampler custody.') from error
    try:status.record_from_row(row,sample_start_ns=sample_start_ns)
    except status.StatusRefusal as error:
        require(str(error)==REFUSAL,'unrelated strict forced-status refusal');record['strict_refusal_text']=str(error)
    else:raise status.StatusRefusal('I refuse a forced sampler that passed strict status.')
    require(set(record)==FIELDS,'changed forced sampler schema')
    return record


def bind_finalized(record,pump,manifest,*,owner_io):
    owner_io.check_owner_manifest(pump,manifest,require_published=True)
    require(pump._owner_closed is True and pump._pending_signal is None,'open or interrupted forced-control owner')
    evidence=manifest['controller_owner'];storage=pump.final_manifest_storage
    require(evidence['interrupted'] is False and evidence['handler_restoration_errors']==[] and evidence['finalization_complete'] is True and
        storage['published'] is True and storage.get('error') is None and storage.get('temporary_cleanup_error') is None,
        'failed forced-control final owner/publication')
    require(record['kind']=='forced_control_sampler_v1' and record['label']=='sample','foreign forced finalized record')
    matches=[row for row in manifest['processes'] if row.get('label')=='sample'];require(len(matches)==1,'ambiguous finalized forced sampler')
    require(len(manifest['processes'])==5 and {r['label'] for r in manifest['processes']}==
        {'fixture','sample','forced-pre','forced-mid','forced-post'},'unexpected forced-control process set')
    row=matches[0];cached=pump.children['sample']
    for process in manifest['processes']:
        require(process.get('callback_errors')==[],'forced-control final callback failure')
        if process['label']!='sample':
            require(process['capture_complete'] is True and process['returncode']==0 and process['forced_actions']==[] and
                process['setup_error'] is None and process['io_errors']==[],'dirty non-sampler forced-control capture')
    require(row['capture_complete'] is False and row['forced_actions']==record['forced_actions'] and
        row['setup_error'] is None and row['io_errors']==[],'unexpected forced sampler capture classification')
    for field,value in (('pid',record['sampler_pid']),('argv',record['argv']),('returncode',record['returncode']),
                        ('terminal_ns',record['sampler_reap_observation_ns'])):
        require(type(row.get(field)) is type(value) and row[field]==value,'changed finalized forced sampler '+field)
    require(all(cached[key] is True for key in ('owned_session','cleanup_decided','forced_cleanup','reap_after_finalizers')),
        'changed cached forced sampler policy')
    exit_data=pump.exit_evidence(cached)
    require(row['exit_observation']==exit_data and exit_data['forced_cleanup'] is True and exit_data['exit_refusals']==[],
        'changed finalized forced exit custody')
    directory=pump.directory;require(directory.is_absolute() and directory==directory.resolve(strict=True),'indirect forced capture directory')
    custody.bind_streams(record,row,directory,require=require,status=status,sha=sha)
    return dict(final_owner_checked=True,expected_forced_sampler_only=True,retained_sampler_bytes_checked=True,
        full_artifact_readback_not_checked=True)


def bind_lifecycle(*,pre_packet,pre_context,mid_packet,mid_context,post_packet,post_context,
                   ready,rows,writes,finished,fixture_returncode,sampler,spawn_returned_ns,fixture_terminal_ns):
    identity=checks.identity;contexts=(pre_context,mid_context,post_context)
    pre=identity.validate_query(pre_packet,**pre_context)
    for packet,context in ((mid_packet,mid_context),(post_packet,post_context)):
        for name in ('controller_pid','parent_pid','child_pid','executable'):
            require(type(context[name]) is type(pre_context[name]) and context[name]==pre_context[name],'changed forced-control topology')
        identity.validate_query(packet,**context,expected_generations=pre['generations'])
    require(len({c['helper_pid'] for c in contexts})==3,'reused forced-control query helper')
    require(ready['kind']=='live' and ready['nonfatal_fixture'] is False and
        (ready['parent'],ready['controller'],ready['child'])==(pre_context['parent_pid'],pre_context['controller_pid'],pre_context['child_pid']) and
        sampler['target_pid']==ready['child'],'foreign forced live fixture')
    returned=integer(spawn_returned_ns,'forced spawn return');start=sampler['sample_start_ns'];end=sampler['sampler_reap_observation_ns']
    require(pre_context['outer_end_ns']<=start<=returned<=sampler['startup']['observed_ns']<=mid_context['outer_start_ns']<
        mid_context['outer_end_ns']<=returned+identity._phase.REACTION_NS and mid_context['outer_end_ns']<sampler['control_deadline_ns'],
        'out-of-window forced startup/mid-query')
    require(end<=post_context['outer_start_ns']<post_context['outer_end_ns']<=end+identity._phase.POST_NS and
        post_context['outer_end_ns']-pre_context['outer_start_ns']<=identity._phase.ADMISSION_NS,'out-of-window forced post-query')
    require([w['command'] for w in writes]==list('ghxrq'),'unexpected forced fixture write sequence')
    # q completes through owned-finished, not an owned-command q payload.
    commands=[item for item in rows if item['row']['event']=='owned-command']
    require([item['row']['command'] for item in commands]==list('ghxr') and
        len([item for item in rows if item['row']['event']=='owned-finished'])==1,'unexpected forced fixture receipt sequence')
    for item in commands:
        payload=item['row'];require(payload['valid'] is True and payload['wait_status']==0 and
            payload['reaped'] is (payload['command']=='r'),'invalid forced fixture command receipt')
    g,h,x,reap=commands;_,hw,xw,rw,qw=writes
    final=next(item for item in rows if item['row']['event']=='owned-finished')
    require(final['row']==finished and qw['after_ns']<=final['received_ns']<fixture_terminal_ns,
        'misordered forced fixture finished receipt')
    post_end=post_context['outer_end_ns'];h_start,h_end=checks.fixture_bracket(h['row'],'forced heartbeat')
    received=integer(h['received_ns'],'heartbeat receive stamp')
    require(post_end<=hw['before_ns']<=hw['after_ns']<=received<=post_end+identity._phase.POST_NS and
        post_end<=h_start<h_end<=received and g['row']['after_ns']<=pre_context['outer_start_ns'],
        'stale or late forced heartbeat')
    notes=[item for item in rows if item['row']['event']=='owned-exit-note'];require(len(notes)==1,'ambiguous forced target exit note')
    note=notes[0]['row'];nb,ne=checks.fixture_bracket(note,'forced exit note');xb,xe=checks.fixture_bracket(x['row'],'forced exit request')
    rb,re=checks.fixture_bracket(reap['row'],'forced target reap')
    require(note['valid'] is True and note['child']==note['event_pid']==ready['child'] and note['event_filter']==-5 and
        note['count']==1 and note['fflags']&0x80000000 and not note['flags']&0x4000 and note['last_no_event_ns']<=nb,
        'foreign forced target exit note')
    require(received<=xw['before_ns']<=xb<=nb<ne<=xe<=x['received_ns']<=rw['before_ns']<=rb<re<=
        reap['received_ns']<=qw['before_ns']<=qw['after_ns']<fixture_terminal_ns,
        'misordered forced heartbeat/exit/reap/finish')
    require(reap['row']['wait_status']==0,'nonzero forced target exit')
    checks.clean_finish(finished,fixture_returncode,0)
    return dict(kind='forced_target_lifecycle_data_only',generation_and_progress_bound=True,
        native_control_run_not_checked=True,attach_or_suspension_established=False,kill_causation_established=False)
