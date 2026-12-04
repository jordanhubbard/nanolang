"""I check synthetic v2 data, without spawning or observing any process."""
import copy
import importlib.util
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent


def load(name, filename):
    spec=importlib.util.spec_from_file_location(name,BASE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


x=load('exit_window_controls','exit_window.py')
old=load('legacy_phase_fixture','check_phase_window.py')
NS=x.NS
results=[]


def check(name, action, refuses=False, message=None):
    try: action()
    except x.Refusal as error:
        if not refuses or (message is not None and message not in str(error)): raise
    else:
        if refuses: raise RuntimeError('I missed refusal: '+name)
    results.append(dict(name=name,passed=True))


def equal(actual, expected):
    if actual!=expected: raise RuntimeError((actual,expected))


def event():
    return dict(ident=100,filter=-5,flags=0x8011,fflags=0x80000000,data=-99,udata=0)


def fixture():
    rows,legacy=old.fixture()
    window={k:legacy[k] for k in ('clock','parent_pid','child_pid','pre_start_ns','pre_end_ns',
        'sample_start_ns','sample_end_ns','post_start_ns','post_end_ns')}
    registration=dict(pid=100,before_ns=99_002_000_000,after_ns=99_003_000_000,
        requested_filter=-5,requested_flags=21,requested_fflags=0x80000000,requested_udata=0,
        outcome='registered',result_count=0,errno=0,queue_cloexec=True,
        initial_poll=dict(before_ns=99_003_000_000,after_ns=99_004_000_000,events=[]))
    iterations=[]
    for start in range(100*NS,110_030_000_001,5_000_000):
        iterations.append(dict(start_ns=start,end_ns=start+3_000_000,
            poll=dict(before_ns=start+1_000_000,after_ns=start+2_000_000,events=[])))
    notice_index=next(i for i,r in enumerate(iterations) if r['start_ns']==110_010_000_000)
    iterations[notice_index]['poll']['events']=[event()]
    pipe=dict(kind='anonymous_pipe',eof=True,first_read_zero_ns=110_015_000_000,
        eof_processing_complete_ns=110_020_000_000,total_bytes=42,retained_bytes=42,
        callback_ok=True,retention_ok=True)
    window.update(schema_version=2,command_start_ns=99*NS,command_spawn_returned_ns=99_001_000_000,
        exit_origin_kind='owned_parent_native_exit_notice',exit_notice_ns=110_012_000_000,
        registration=registration,iterations=iterations,pipes=dict(stdout=copy.deepcopy(pipe),
        stderr=copy.deepcopy(pipe)),reap_observation_ns=110_035_000_000,
        last_prior_poll_ns=110_007_000_000,capture_complete=True,forced_cleanup=False)
    return rows,window


def altered(edit):
    rows,window=fixture();edit(rows,window)
    return x.validate_window(rows,window)


def extend(window,horizon):
    iterations=window['iterations']
    for start in range(iterations[-1]['start_ns']+5_000_000,horizon+1,5_000_000):
        iterations.append(dict(start_ns=start,end_ns=start+3_000_000,
            poll=dict(before_ns=start+1_000_000,after_ns=start+2_000_000,events=[])))


def main():
    check('complete v2 data',lambda:x.validate_window(*fixture()))
    def earlier(rows,w):
        for pipe in w['pipes'].values():
            pipe.update(first_read_zero_ns=110_001_000_000,eof_processing_complete_ns=110_002_000_000)
    check('actual EOF and finalization before notice',lambda:altered(earlier))
    def deadline(rows,w,delta=0):
        t=w['exit_notice_ns']+2*NS+delta
        for pipe in w['pipes'].values():
            pipe.update(first_read_zero_ns=t,eof_processing_complete_ns=t)
        w['reap_observation_ns']=t;extend(w,t)
    check('exact two-second completion inclusive',lambda:altered(deadline))
    check('two-second completion plus one refuses',lambda:altered(lambda r,w:deadline(r,w,1)),True)
    check('exact 10ms final iteration',lambda:altered(lambda r,w:w['iterations'][-1].update(
        end_ns=w['iterations'][-1]['start_ns']+x.GAP)))
    check('exact 10ms regular poll spacing',lambda:altered(lambda r,w:w['iterations'].pop(5)))
    def exact_gap(rows,w):
        # A gap of exactly 10ms is already too long for consecutive positive
        # poll brackets. The stronger independent poll-cadence check refuses.
        a,b=w['iterations'][4:6]
        b['start_ns']=a['end_ns']+x.GAP
        b['poll']['before_ns']=b['start_ns']+1
        b['poll']['after_ns']=b['start_ns']+2
        b['end_ns']=b['start_ns']+3
    check('exact 10ms iteration gap cannot evade regular poll cadence',lambda:altered(exact_gap),True)
    check('exact 300s reap bound inclusive',lambda:altered(lambda r,w:w.update(
        reap_observation_ns=w['command_start_ns']+300*NS)))
    check('both raw EOF and processing late reaches explicit raw-zero check',
          lambda:altered(lambda r,w:deadline(r,w,1)),True,'late raw pipe EOF')
    def late_processing(rows,w):
        deadline(rows,w,1)
        for pipe in w['pipes'].values():pipe['first_read_zero_ns']=110_015_000_000
    check('on-time raw EOF but late finalizer',lambda:altered(late_processing),True,'late EOF processing')
    def late_post(rows,w):
        # All inclusive helper budgets and ordering hold. My strict dispatch
        # cutoff is the first refusal at equality, before the parent check.
        old.moment(rows[1],107_800_000_000);old.moment(rows[2],107_900_000_000)
        w.update(pre_start_ns=107_910_000_000,pre_end_ns=107_930_000_000,
                 sample_start_ns=108_000_000_000,sample_end_ns=109_800_000_000,
                 post_start_ns=109_850_000_000,post_end_ns=109_900_000_000)
    check('post cutoff uses actual dispatch rather than notice',lambda:altered(late_post),True,'live cutoff')
    def first_regular(rows,w):
        # I move only the owned registration earlier; a first event still needs
        # the actual supervisor phase and both original sample cutoffs.
        w['iterations'][0]['poll']['events']=[event()]
        for row in w['iterations'][1:]:row['poll']['events']=[]
        w['exit_notice_ns']=w['iterations'][0]['poll']['after_ns']
        w['last_prior_poll_ns']=w['registration']['initial_poll']['after_ns']
    check('first regular event cannot bypass actual supervisor stamp',
          lambda:altered(first_regular),True)
    # An eligible first event is possible with dispatch and supervisor in its
    # <=10ms iteration while the original earlier pre/sample/post stamps stay
    # ordered: I shorten those synthetic helper durations, not their budgets.
    def first_eligible(rows,w):
        first_regular(rows,w)
        for i,row in enumerate(rows):old.moment(row,100*NS+i*100_000)
        old.moment(rows[-1],99*NS,'parent_start_')
        for i,key in enumerate(('pre_start_ns','pre_end_ns','sample_start_ns','sample_end_ns',
                                'post_start_ns','post_end_ns')):w[key]=100*NS+210_000+i*10_000
        for pipe in w['pipes'].values():
            pipe.update(first_read_zero_ns=100_001_000_000,eof_processing_complete_ns=100_001_100_000)
    check('first regular event uses initial-poll predecessor',lambda:altered(first_eligible))
    for selector in ('command_terminal_ns','eof_ns','unknown'):
        check('extra legacy or unknown window '+selector,
              lambda selector=selector:altered(lambda r,w:w.update({selector:1})),True)
    # Every normative record independently rejects missing, extra and bool-int.
    paths=[('window',lambda w:w,'schema_version'),
        ('registration',lambda w:w['registration'],'pid'),
        ('initial poll',lambda w:w['registration']['initial_poll'],'before_ns'),
        ('iteration',lambda w:w['iterations'][0],'start_ns'),
        ('regular poll',lambda w:w['iterations'][0]['poll'],'before_ns'),
        ('event',lambda w:next(t['poll']['events'][0] for t in w['iterations'] if t['poll']['events']),'ident'),
        ('stdout',lambda w:w['pipes']['stdout'],'total_bytes'),
        ('stderr',lambda w:w['pipes']['stderr'],'retained_bytes')]
    for label,target,key in paths:
        check(label+' missing key',lambda target=target,key=key:altered(lambda r,w:target(w).pop(key)),True)
        check(label+' extra key',lambda target=target:altered(lambda r,w:target(w).update(extra=0)),True)
        check(label+' bool is not integer',lambda target=target,key=key:
              altered(lambda r,w:target(w).update({key:True})),True)
    checks={
        'unavailable origin':lambda r,w:w.update(exit_origin_kind='unavailable'),
        'unknown origin':lambda r,w:w.update(exit_origin_kind='reap'),
        'forced cleanup':lambda r,w:w.update(forced_cleanup=True),
        'incomplete capture':lambda r,w:w.update(capture_complete=False),
        'nonboolean complete':lambda r,w:w.update(capture_complete=1),
        'nonboolean cleanup':lambda r,w:w.update(forced_cleanup=0),
        'foreign clock':lambda r,w:w.update(clock='REALTIME'),
        'same PID':lambda r,w:w.update(child_pid=w['parent_pid']),
        'registration precedes spawn':lambda r,w:w['registration'].update(before_ns=0),
        'initial poll precedes registration':lambda r,w:w['registration']['initial_poll'].update(before_ns=0),
        'initial immediate event':lambda r,w:w['registration']['initial_poll'].update(events=[event()]),
        'missing regular notice':lambda r,w:[t['poll']['events'].clear() for t in w['iterations']],
        'duplicate notice':lambda r,w:w['iterations'][-1]['poll']['events'].append(event()),
        'synthetic notice clock':lambda r,w:w.update(exit_notice_ns=w['exit_notice_ns']+1),
        'synthetic prior poll':lambda r,w:w.update(last_prior_poll_ns=0),
        'missing iterations':lambda r,w:w.update(iterations=[]),
        'missing stdout':lambda r,w:w['pipes'].pop('stdout'),
        'extra pipe':lambda r,w:w['pipes'].update(stdin={}),
        'missing final coverage':lambda r,w:w['iterations'].__delitem__(slice(-5,None)),
        'missing initial coverage':lambda r,w:w['iterations'].pop(0),
        'iteration exceeds 10ms':lambda r,w:w['iterations'][-1].update(end_ns=w['iterations'][-1]['start_ns']+x.GAP+1),
        'interiteration gap exceeds 10ms':lambda r,w:w['iterations'].__delitem__(slice(5,8)),
        'regular poll spacing exceeds 10ms':lambda r,w:w['iterations'].__delitem__(slice(5,7)),
        'overlapping iterations':lambda r,w:w['iterations'][1].update(start_ns=w['iterations'][0]['end_ns']-1),
        'reap precedes notice':lambda r,w:w.update(reap_observation_ns=w['exit_notice_ns']-1),
        'reap exceeds original 300s':lambda r,w:w.update(reap_observation_ns=w['command_start_ns']+300*NS+1),
        'late-consumed dispatch':lambda r,w:r.append(old.phase('dispatch-returned',109.36)),
        'sample bracket reversed against post':lambda r,w:w.update(sample_end_ns=110*NS),
    }
    for name,edit in checks.items():check(name,lambda edit=edit:altered(edit),True)
    for key,value in [('outcome','failed'),('outcome','esrch'),('outcome','first_poll_exit'),
        ('result_count',1),('errno',3),('queue_cloexec',False),('queue_cloexec',1),
        ('requested_filter',-4),('requested_flags',20),('requested_fflags',0),('requested_udata',1),('pid',200)]:
        check('registration '+key+' '+str(value),lambda key=key,value=value:
              altered(lambda r,w:w['registration'].update({key:value})),True)
    for key,value in [('ident',200),('filter',-4),('flags',0x4000),('fflags',0),('udata',1),('data',True)]:
        def bad_event(r,w,key=key,value=value):
            next(t['poll']['events'][0] for t in w['iterations'] if t['poll']['events'])[key]=value
        check('event '+key+' '+str(value),lambda:altered(bad_event),True)
    for channel in ('stdout','stderr'):
        for key,value in [('kind','file'),('eof',False),('callback_ok',False),('retention_ok',False),
            ('eof',1),('callback_ok',1),('retention_ok',1),('total_bytes',43),('retained_bytes',-1),
            ('first_read_zero_ns',111*NS),('eof_processing_complete_ns',110*NS),
            ('first_read_zero_ns',113*NS),('eof_processing_complete_ns',113*NS)]:
            check(channel+' '+key+' '+str(value),lambda channel=channel,key=key,value=value:
                  altered(lambda r,w:w['pipes'][channel].update({key:value})),True)
    check('no-notice absolute runtime deadline',lambda:equal(x.capture_deadline(10),300*NS+10))
    check('relative runtime deadline',lambda:equal(x.capture_deadline(10,20),2*NS+20))
    check('relative cannot extend original deadline',lambda:equal(x.capture_deadline(10,299*NS),300*NS+10))
    for now in (2*NS+19,):
        check('one ns before relative runtime deadline',lambda:x.require_active_budget(now,10,20))
    for now in (2*NS+20,2*NS+21):
        check('relative runtime deadline pending '+str(now),lambda now=now:x.require_active_budget(now,10,20),True)
    check('completed pipes may await reap inside absolute budget',lambda:x.require_active_budget(
        3*NS,10,20,stdout_complete=True,stderr_complete=True))
    check('no-notice pending absolute runtime deadline',lambda:x.require_active_budget(300*NS+10,10),True)
    check('finished capture at absolute deadline',lambda:x.require_active_budget(300*NS+10,10,20,
        stdout_complete=True,stderr_complete=True,reaped=True))
    check('reap pending absolute deadline',lambda:x.require_active_budget(300*NS+10,10,20,
        stdout_complete=True,stderr_complete=True),True)
    check('unavailable notice cannot finish capture at absolute deadline',lambda:x.require_active_budget(
        300*NS+10,10,stdout_complete=True,stderr_complete=True,reaped=True),True)
    check('nonboolean runtime state',lambda:x.require_active_budget(11,10,stdout_complete=1),True)
    check('negative runtime clock',lambda:x.require_active_budget(-1,10),True)
    check('notice before command',lambda:x.capture_deadline(10,9),True)
    check('runtime notice cannot be in future',lambda:x.require_active_budget(15,10,20),True,'future native notice')
    check('runtime cannot reap before notice',lambda:x.require_active_budget(15,10,reaped=True),True,'ordinary reap')
    check('runtime cannot reap with pending stdout',lambda:x.require_active_budget(25,10,20,
          stderr_complete=True,reaped=True),True,'ordinary reap')
    check('runtime cannot reap with pending stderr',lambda:x.require_active_budget(25,10,20,
          stdout_complete=True,reaped=True),True,'ordinary reap')
    print(json.dumps(dict(kind='exit_window_v2_data_controls',passed=len(results),
        native_execution=False,descriptive_raw_report_valid=False,controls=results),indent=2))


if __name__=='__main__':main()
