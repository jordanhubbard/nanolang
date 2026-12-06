"""I validate bound version2 exit/drain data; I grant no native acceptance."""
import importlib.util
from pathlib import Path

BASE=Path(__file__).resolve().parent


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,BASE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


phase=load('exit_window_product_phase','phase_window.py')
binding=load('exit_window_design_binding','verify-exit-origin-binding.py')
require,integer,Refusal=phase.require,phase.integer,phase.Refusal
NS=1_000_000_000
GAP=10_000_000
WINDOW_KEYS=('schema_version clock parent_pid child_pid command_start_ns command_spawn_returned_ns '
    'pre_start_ns pre_end_ns sample_start_ns sample_end_ns post_start_ns post_end_ns '
    'exit_origin_kind exit_notice_ns registration iterations pipes reap_observation_ns '
    'last_prior_poll_ns capture_complete forced_cleanup')
REGISTRATION_KEYS=('pid before_ns after_ns requested_filter requested_flags requested_fflags requested_udata '
    'outcome result_count errno queue_cloexec initial_poll')
PIPE_KEYS=('kind eof first_read_zero_ns eof_processing_complete_ns total_bytes retained_bytes callback_ok retention_ok')


def shape(value,keys,label):
    require(type(value) is dict and set(value)==set(keys.split()),'I refuse a different '+label+' schema')


def typed_int(value,label):
    require(type(value) is int,'I refuse invalid '+label)
    return value


def poll(row):
    shape(row,'before_ns after_ns events','exit poll')
    before=integer(row['before_ns'],'exit poll start');after=integer(row['after_ns'],'exit poll end')
    require(before<after,'I refuse an empty or reversed exit poll')
    require(type(row['events']) is list,'I refuse non-list exit events')
    for event in row['events']:
        shape(event,'ident filter flags fflags data udata','native exit event')
        for name,value in event.items():typed_int(value,'exit event '+name)
        require(event['ident']>0 and event['flags']>=0 and event['fflags']>=0,
                'I refuse invalid native event identifiers or flags')
    return before,after


def capture_deadline(command_start_ns, exit_notice_ns=None):
    """I cap active waiting; my caller retains refusal before owned cleanup."""
    command=integer(command_start_ns,'command start')
    absolute=command+300*NS
    if exit_notice_ns is None:
        return absolute
    notice=integer(exit_notice_ns,'exit notice')
    require(command<=notice,'I refuse a notice before my command')
    return min(absolute,notice+2*NS)


def require_active_budget(now_ns, command_start_ns, exit_notice_ns=None, *,
                          stdout_complete=False, stderr_complete=False, reaped=False):
    """I refuse expired pending work; I neither signal nor reap a process."""
    now=integer(now_ns,'active capture clock')
    command=integer(command_start_ns,'command start')
    require(now>=command,'I refuse an active clock before my command')
    for value in (stdout_complete,stderr_complete,reaped):
        require(type(value) is bool,'I refuse nonboolean active capture state')
    deadline=capture_deadline(command,exit_notice_ns)
    complete=stdout_complete and stderr_complete
    require(exit_notice_ns is None or exit_notice_ns<=now,'I refuse a future native notice')
    require(not reaped or (complete and exit_notice_ns is not None),
            'I refuse ordinary reap before notice and both pipe finalizers')
    require(complete or now<deadline,'I refuse expired pending pipe processing')
    require((complete and reaped and exit_notice_ns is not None) or now<command+300*NS,
            'I refuse an expired pending command capture')
    return deadline


def validate_window(rows,window):
    # This verifies only the approved contract bytes, not that any native API
    # generated the supplied records. The complete controller must prove that.
    binding.verify()
    shape(window,WINDOW_KEYS,'version2 window')
    require(type(window['schema_version']) is int and window['schema_version']==2,
            'I refuse a non-version2 exit window')
    require(window['clock']=='CLOCK_MONOTONIC','I refuse a foreign exit-window clock')
    require(type(window['exit_origin_kind']) is str and window['exit_origin_kind'] in
            ('owned_parent_native_exit_notice','unavailable'),'I refuse an unknown exit origin')
    require(window['exit_origin_kind']=='owned_parent_native_exit_notice','I refuse an unavailable exit origin')
    require(window['capture_complete'] is True and window['forced_cleanup'] is False,
            'I refuse incomplete or forced version2 capture')
    for name in ('parent_pid','child_pid'):integer(window[name],name,1)
    for name in WINDOW_KEYS.split():
        if name.endswith('_ns'):integer(window[name],name)
    phases=phase.validate_product_prefix(rows,window)
    notice=window['exit_notice_ns'];reap=window['reap_observation_ns']
    command=window['command_start_ns'];spawn=window['command_spawn_returned_ns']
    absolute=command+300*NS
    require(command<=spawn,'I refuse reversed command launch stamps')
    registration=window['registration'];shape(registration,REGISTRATION_KEYS,'exit registration')
    for name in ('pid','before_ns','after_ns','result_count','errno'):
        integer(registration[name],'registration '+name)
    for name in ('requested_filter','requested_flags','requested_fflags','requested_udata'):
        typed_int(registration[name],'registration '+name)
    require(type(registration['outcome']) is str and registration['outcome'] in
            ('registered','failed','esrch','first_poll_exit'),'I refuse an unknown registration outcome')
    require(registration['outcome']=='registered' and registration['result_count']==0 and
            registration['errno']==0,'I refuse an ineligible exit registration')
    require(registration['queue_cloexec'] is True and registration['pid']==window['parent_pid'] and
            (registration['requested_filter'],registration['requested_flags'],registration['requested_fflags'],
             registration['requested_udata'])==(-5,21,0x80000000,0),
            'I refuse foreign or unsafe exit registration')
    require(spawn<=registration['before_ns']<registration['after_ns'],
            'I refuse reversed exit registration stamps')
    initial_start,initial_end=poll(registration['initial_poll'])
    require(registration['after_ns']<=initial_start,'I refuse a poll before exit registration')
    require(registration['initial_poll']['events']==[],'I refuse an immediate initial exit event')
    iterations=window['iterations']
    require(type(iterations) is list and bool(iterations),'I refuse missing version2 drain iterations')
    prior_end=initial_end;prior_poll=initial_end;found=[]
    first_start=None;previous_end=None;previous_poll=None
    for iteration in iterations:
        shape(iteration,'start_ns end_ns poll','drain iteration')
        start=integer(iteration['start_ns'],'drain iteration start')
        end=integer(iteration['end_ns'],'drain iteration end')
        before,after=poll(iteration['poll'])
        require(prior_end<=start<=before<after<=end,'I refuse reversed or overlapping drain/poll brackets')
        require(end-start<=GAP,'I refuse a long drain iteration')
        if previous_end is not None:
            require(start-previous_end<=GAP,'I refuse an inter-iteration drain gap')
            require(after-previous_poll<=GAP,'I refuse an inter-poll drain gap')
        if first_start is None:first_start=start
        for event in iteration['poll']['events']:
            require(event['ident']==window['parent_pid'] and event['filter']==-5 and
                    event['fflags'] & 0x80000000 and not event['flags'] & 0x4000 and event['udata']==0,
                    'I refuse a foreign or erroneous native exit event')
            found.append((after,prior_poll))
        prior_end=end;prior_poll=after;previous_end=end;previous_poll=after
    require(len(found)==1,'I refuse a missing or duplicate exit notice')
    require(found[0]==(notice,window['last_prior_poll_ns']),
            'I refuse exit notice clocks differing from actual polls')
    require(phase.stamp(phases['supervisor-status'])<=notice<=reap,
            'I refuse exit notice ordering against supervision or reap')
    pipes=window['pipes'];shape(pipes,'stdout stderr','version2 pipes')
    processing=[]
    for channel in ('stdout','stderr'):
        row=pipes[channel];shape(row,PIPE_KEYS,'pipe EOF')
        require(row['kind']=='anonymous_pipe' and row['eof'] is True and row['callback_ok'] is True and
                row['retention_ok'] is True,'I refuse an incomplete or failed anonymous pipe')
        zero=integer(row['first_read_zero_ns'],'raw zero-read stamp')
        done=integer(row['eof_processing_complete_ns'],'EOF processing stamp')
        total=integer(row['total_bytes'],'total retained stream bytes')
        retained=integer(row['retained_bytes'],'retained stream bytes')
        require(total==retained,'I refuse incomplete byte retention')
        require(command<=zero<=done<=reap,'I refuse reversed EOF processing or reap clocks')
        # I keep the explicit raw-zero rule even though zero<=done and the
        # processing bound imply it. I test its diagnostic with both late.
        require(zero<=notice+2*NS,'I refuse a late raw pipe EOF')
        require(done<=notice+2*NS,'I refuse late EOF processing')
        require(done<=absolute,'I refuse EOF processing beyond my original outer bound')
        processing.append(done)
    require(reap<=absolute,'I refuse reap beyond my original outer bound')
    horizon=max(notice,*processing)
    require(first_start<=phase.stamp(phases['dispatch-start']) and previous_end>=horizon,
            'I refuse incomplete version2 drain coverage')
    return dict(kind='phase_exit_window_v2_data_only',schema_version=2,phase_window_data_valid=True,
        exit_notice_delivery_ns=notice,coverage_horizon_ns=horizon,
        native_notice_source_not_checked=True,native_identity_checked=False,raw_stack_checked=False,
        descriptive_raw_report_valid=False,**{name:False for name in phase.FALSE_CLAIMS})
