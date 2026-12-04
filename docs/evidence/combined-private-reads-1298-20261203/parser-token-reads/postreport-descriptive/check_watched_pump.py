"""I join real pipe capture to modeled native exit queues; no process runs."""
import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,BASE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


p=load('watched_pump_controls','process_pump.py')
legacy=load('watched_legacy_simulated_process','check_process_pump.py')
phases=load('watched_legacy_phase_fixture','check_phase_window.py')
NS=1_000_000_000
results=[]


def equal(actual,expected):
    if actual!=expected:raise RuntimeError((actual,expected))


def check(name,action,error=None):
    try:action()
    except (RuntimeError,ValueError) as caught:
        if error is None or error not in str(caught):raise
    else:
        if error is not None:raise RuntimeError('I missed refusal: '+name)
    results.append(dict(name=name,passed=True))


class Clock:
    def __init__(self):self.value=99*NS
    def now(self):
        value=self.value;self.value+=1000;return value


class Queue:
    def __init__(self):self.events=[];self.calls=[];self.closed=0;self.registration_error=None;self.poll_error=None
    def fileno(self):return 77
    def control(self,changes,count,timeout):
        self.calls.append((changes,count,timeout))
        equal(timeout,0)
        if changes is not None:
            if self.registration_error:raise self.registration_error
            return []
        if self.poll_error:raise self.poll_error
        events,self.events=self.events,[]
        return events
    def close(self):self.closed+=1


@contextlib.contextmanager
def model(pump_type=None):
    clock=Clock();q=Queue()
    with tempfile.TemporaryDirectory(prefix='watched-pump-data-') as root,contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(p.subprocess,'Popen',legacy.SimulatedPopen))
        stack.enter_context(patch.multiple(p.notice_module.select,create=True,**p.notice_module.KQUEUE_CONSTANTS))
        for obj,key,value in [(p,'now_ns',clock.now),(p.notice_module,'now_ns',clock.now),
            (p.notice_module,'platform_name',lambda:'darwin'),(p.notice_module,'make_queue',lambda:q),
            (p.notice_module,'get_inheritable',lambda fd:False),
            (p.notice_module,'make_event',lambda pid:SimpleNamespace(ident=pid,filter=-5,flags=21,fflags=0x80000000,data=0,udata=0)),
            (p,'get_process_group',lambda pid:pid),
            (p,'signal_group',lambda pid,sig:legacy.SimulatedPopen.instances[pid].kill()),
            (p,'signal_pid',lambda pid,sig:legacy.SimulatedPopen.instances[pid].kill())]:
            stack.enter_context(patch.object(obj,key,value))
        pump=(pump_type or p.Pump)(Path(root)/'capture')
        state=SimpleNamespace(pump=pump,clock=clock,queue=q,root=root,finalized=False)
        yield state
        # I close only simulated writers. I never signal a real PID.
        for row in pump.children.values():
            process=row['process']
            if process is not None and row['terminal_ns'] is None:
                pump.kill_owned(row['label'],'modeled control finalization',process_group=True)
                pump.abandon_capture(row['label'],'modeled control finalization')
        if not state.finalized:pump.close(allow_incomplete=True)


def spawn(m,**kwargs):
    return m.pump.spawn('parent',['not-executed'],cwd=m.root,env={},observe_exit=True,**kwargs)


def emit(m,row):
    m.queue.events=[SimpleNamespace(ident=row['pid'],filter=-5,flags=0x8011,
                                  fflags=0x80000000,data=0,udata=0)]


def main():
    def ownership():
        with model() as m:
            original=p.make_exit_notice;seen=[]
            def factory(process):
                row=m.pump.children['parent']
                equal(row['process'] is process,True)
                equal(row['pid'],process.pid)
                equal([s['nonblocking'] for s in row['channels'].values()],[False,False])
                seen.append('stored-before-register')
                return original(process)
            with patch.object(p,'make_exit_notice',factory):row=spawn(m)
            equal(seen,['stored-before-register']);equal(row['exit_notice'].process is row['process'],True)
            equal(row['exit_notice'].registration['outcome'],'registered')
            equal(row['process'].poll_calls,0)
    check('Popen and notice owners stored before registration or drain',ownership)
    def early_eof():
        with model() as m:
            finalizers=[]
            def finalize():
                state=row['channels']['stdout']
                if state['first_read_zero_ns'] is None:raise RuntimeError('I lost my actual zero-read stamp.')
                equal(state['eof_processing_complete_ns'],None)
                finalizers.append(m.clock.value)
            row=spawn(m,end_callbacks={'stdout':finalize});process=row['process'];process.finish()
            m.pump.tick(0)
            equal(process.poll_calls,0)
            for state in row['channels'].values():
                if not state['first_read_zero_ns']<=state['eof_processing_complete_ns']:
                    raise RuntimeError('I reversed real EOF/finalizer clocks.')
            equal(len(finalizers),1)
            if not finalizers[0]<row['channels']['stdout']['eof_processing_complete_ns']:
                raise RuntimeError('I recorded completion before my finalizer returned.')
            stamps=[s['eof_processing_complete_ns'] for s in row['channels'].values()]
            emit(m,row);m.pump.tick(0)
            equal(process.poll_calls,1);equal(m.pump.done('parent'),True)
            if not max(stamps)<row['exit_notice'].notice_ns<=row['terminal_ns']:
                raise RuntimeError('I relabeled earlier EOF or reaped before notice.')
            equal(m.pump.capture_complete('parent'),True)
    check('EOF before notice stays earlier and never reaps prematurely',early_eof)
    def held_writer():
        with model() as m:
            row=spawn(m);row['process'].exit_status=0;emit(m,row);m.pump.tick(0)
            notice=row['exit_notice'].notice_ns;prior=row['exit_notice'].last_prior_poll_ns
            equal(row['process'].poll_calls,0);equal(m.pump.done('parent'),False)
            m.clock.value=notice+2*NS
            check('held writer reaches independent two-second live refusal',lambda:m.pump.tick(0),'watched capture')
            equal(row['process'].poll_calls,0);equal(row['forced_cleanup'],False)
            m.pump.kill_owned('parent','explicit held-writer cleanup',process_group=True)
            m.pump.tick(0)
            equal(m.pump.done('parent'),True);equal(m.pump.capture_complete('parent'),False)
            evidence=m.pump.exit_evidence(row)
            equal((evidence['exit_notice_ns'],evidence['last_prior_poll_ns']),(notice,prior))
            equal(evidence['forced_cleanup'],True)
            equal(evidence['exit_origin_kind'],'owned_parent_native_exit_notice')
    check('held writer cannot turn reap or cleanup into drain origin',held_writer)
    def one_pipe():
        with model() as m:
            row=spawn(m);process=row['process'];process.exit_status=0
            process.eof('stdout');emit(m,row);m.pump.tick(0)
            if row['channels']['stdout']['eof_processing_complete_ns'] is None:
                raise RuntimeError('I missed the first real EOF.')
            equal(row['channels']['stderr']['eof_processing_complete_ns'],None)
            equal(process.poll_calls,0)
            process.eof('stderr');m.pump.tick(0)
            equal(process.poll_calls,1);equal(m.pump.capture_complete('parent'),True)
    check('notice and one finalized pipe still cannot reap',one_pipe)
    def nongroup():
        with model() as m:
            row=spawn(m)
            check('watched non-group cleanup refuses before signaling',lambda:m.pump.kill_owned('parent','invalid'),
                  'explicit owned-group cleanup')
            equal(row['forced_actions'],[]);equal(row['forced_cleanup'],False)
            equal(row['process'].killed,False)
    check('watched parent requires group cleanup rather than an unreapable PID-only path',nongroup)
    def no_notice_cleanup():
        with model() as m:
            row=spawn(m);emit(m,row)
            m.pump.kill_owned('parent','explicit failure cleanup',process_group=True)
            m.pump.tick(0)
            if not row['exit_refusals']:raise RuntimeError('I lost my explicit cleanup refusal.')
            evidence=m.pump.exit_evidence(row)
            equal(evidence['exit_origin_kind'],'unavailable');equal(evidence['exit_notice_ns'],None)
            equal(row['process'].poll_calls,1);equal(m.pump.capture_complete('parent'),False)
    check('cleanup does not consume a queued event to invent an origin',no_notice_cleanup)
    def registration_failure():
        with model() as m:
            m.queue.registration_error=ProcessLookupError(3,'modeled registration race')
            try:spawn(m)
            except p.SpawnSetupError as error:row=error.row
            else:raise RuntimeError('I missed registration refusal.')
            equal(m.pump.children['parent'] is row,True)
            equal(row['exit_notice'].registration['outcome'],'esrch')
            equal(row['process'].poll_calls,0)
            m.pump.kill_owned('parent','explicit setup cleanup',process_group=True)
            m.pump.abandon_capture('parent','failed registration')
            equal(m.pump.exit_evidence(row)['exit_origin_kind'],'unavailable')
    check('registration race retains ownership and requires explicit cleanup',registration_failure)
    def callback_failure():
        with model() as m:
            def bad():raise ValueError('modeled partial final line')
            row=spawn(m,end_callbacks={'stdout':bad});row['process'].finish();emit(m,row)
            check('invalid finalizer refuses watched tick',lambda:m.pump.tick(0),'watched capture')
            equal(row['channels']['stdout']['eof_processing_complete_ns'],None)
            equal(row['process'].poll_calls,0);equal(m.pump.capture_complete('parent'),False)
    check('finalizer failure prevents both complete capture and ordinary reap',callback_failure)
    def late_processing():
        with model() as m:
            def slow():m.clock.value+=200_000_000
            row=spawn(m,end_callbacks={'stdout':slow});row['process'].exit_status=0;emit(m,row);m.pump.tick(0)
            notice=row['exit_notice'].notice_ns
            m.clock.value=notice+1_900_000_000;row['process'].finish()
            check('long finalizer refuses live capture',lambda:m.pump.tick(0),'watched capture')
            state=row['channels']['stdout']
            if not state['first_read_zero_ns']<=notice+2*NS<state['eof_processing_complete_ns']:
                raise RuntimeError('I lost actual on-time EOF and late finalization.')
            equal(row['process'].poll_calls,0)
    check('actual finalizer completion cannot extend notice budget',late_processing)
    def absolute_bound():
        with model() as m:
            row=spawn(m);m.clock.value=row['spawn_start_ns']+300*NS
            check('no-notice absolute live refusal',lambda:m.pump.tick(0),'watched capture')
            equal(row['exit_notice'].notice_ns,None);equal(row['process'].poll_calls,0)
            equal(row['forced_cleanup'],False)
    check('no-notice wait is still capped at original300seconds',absolute_bound)
    def late_reap():
        with model() as m:
            row=spawn(m);process=row['process'];original=process.poll
            def slow_poll():
                code=original();m.clock.value=row['spawn_start_ns']+300*NS+1;return code
            process.poll=slow_poll;process.finish();emit(m,row)
            check('actual late reap refuses',lambda:m.pump.tick(0),'watched capture')
            equal(m.pump.done('parent'),True);equal(m.pump.capture_complete('parent'),False)
            if not row['terminal_ns']>row['spawn_start_ns']+300*NS:raise RuntimeError('I replaced my late reap stamp.')
    check('post-poll reap clock cannot escape the original300second bound',late_reap)
    def selector_failure():
        with model() as m:
            row=spawn(m)
            with patch.object(m.pump.selector,'select',side_effect=OSError(5,'modeled selector failure')):
                try:m.pump.tick(0)
                except OSError:pass
                else:raise RuntimeError('I lost the selector exception.')
            if not row['exit_refusals']:raise RuntimeError('I lost irreversible failed-tick refusal.')
            if 'failed capture tick' not in row['exit_refusals'][0]['message']:
                raise RuntimeError('I retained a different selector refusal.')
            row['process'].finish();emit(m,row);m.pump.tick(0)
            equal(m.pump.capture_complete('parent'),False);equal(row['process'].poll_calls,0)
    check('selector error remains refusal after later clean EOF and notice',selector_failure)
    def failed_refusal_clock():
        with model() as m:
            rows=[spawn(m)]
            with patch.object(p.notice_module,'make_queue',lambda:Queue()):
                rows.append(m.pump.spawn('other',['not-executed'],cwd=m.root,env={},observe_exit=True))
            original=OSError(5,'original modeled selector exception');clock_failed=False
            real_clock=p.now_ns
            def clock():
                if clock_failed:raise OSError(5,'modeled refusal clock failure')
                return real_clock()
            def select(timeout):
                nonlocal clock_failed
                clock_failed=True;raise original
            with patch.object(p,'now_ns',clock),patch.object(m.pump.selector,'select',select):
                try:m.pump.tick(0)
                except OSError as error:
                    if error is not original:raise RuntimeError('I replaced the original exception with a logging failure.')
                else:raise RuntimeError('I swallowed the original selector failure.')
            for row in rows:
                entry=row['exit_refusals'][0]
                equal(entry['monotonic_ns'],None)
                if 'modeled refusal clock failure' not in entry['clock_error']:
                    raise RuntimeError('I lost the fallible clock evidence.')
                equal(row['process'].poll_calls,0);equal(m.pump.capture_complete(row['label']),False)
    check('failed refusal clocks preserve the original exception and every watched owner',failed_refusal_clock)
    def inner_cancellation(stage):
        with model() as m:
            row=spawn(m);original=KeyboardInterrupt('modeled inner cancellation');clock_failed=False
            real_clock=p.now_ns
            def clock():
                if clock_failed:raise OSError(5,'modeled inner refusal clock failure')
                return real_clock()
            if stage=='close':
                row['process'].finish();emit(m,row);m.pump.tick(0)
                def operation():
                    nonlocal clock_failed
                    clock_failed=True;raise original
                m.queue.close=operation
                action=lambda:m.pump.close(allow_incomplete=True)
            else:
                def operation(changes,count,timeout):
                    nonlocal clock_failed
                    clock_failed=True;raise original
                m.queue.control=operation
                action=lambda:m.pump.tick(0)
            with patch.object(p,'now_ns',clock),patch.object(p.notice_module,'now_ns',clock):
                try:action()
                except KeyboardInterrupt as caught:
                    if caught is not original:raise RuntimeError('I replaced the inner cancellation.')
                else:raise RuntimeError('I swallowed inner cancellation.')
            if not any('clock_error' in entry for entry in row['exit_refusals']):
                raise RuntimeError('I lost the simultaneous logging-clock failure.')
            equal(m.pump.capture_complete('parent'),False)
    check('notice-poll cancellation survives its refusal-clock failure',lambda:inner_cancellation('poll'))
    check('queue-close cancellation survives its refusal-clock failure',lambda:inner_cancellation('close'))
    def invalid_timeout():
        with model() as m:
            row=spawn(m)
            check('invalid active timeout deliberately refuses',lambda:m.pump.tick(.003),'beyond two milliseconds')
            if 'failed capture tick' not in row['exit_refusals'][0]['message']:
                raise RuntimeError('I lost invalid-timeout refusal.')
            row['process'].finish();emit(m,row);m.pump.tick(0)
            equal(m.pump.capture_complete('parent'),False);equal(row['process'].poll_calls,0)
    check('invalid timeout cannot be repaired into an eligible watched capture',invalid_timeout)
    def cross_row():
        with model() as m:
            first=spawn(m);other_queue=Queue()
            with patch.object(p.notice_module,'make_queue',lambda:other_queue):
                other=m.pump.spawn('other',['not-executed'],cwd=m.root,env={},observe_exit=True)
            emit(m,first);m.queue.events[0].ident+=1
            check('one-row failure refuses the shared tick',lambda:m.pump.tick(0),'watched capture')
            for row in (first,other):
                if not row['exit_refusals']:raise RuntimeError('I failed to retain shared-tick refusal.')
                equal(row['process'].poll_calls,0)
            if not any('failed capture tick' in entry['message'] for entry in other['exit_refusals']):
                raise RuntimeError('I changed cross-row refusal policy.')
    check('failed shared tick deliberately refuses every active watched owner',cross_row)
    def interrupted_retention():
        with model() as m:
            row=spawn(m);original=OSError(5,'original selector failure')
            with patch.object(m.pump.selector,'select',side_effect=original),patch.object(
                    m.pump,'_refuse_exit',side_effect=KeyboardInterrupt('modeled early retention interruption')):
                try:m.pump.tick(0)
                except OSError as caught:
                    if caught is not original:raise RuntimeError('I replaced original failure during retention.')
                else:raise RuntimeError('I swallowed original failure during retention.')
            entry=row['exit_refusals'][0]
            if 'retention_error' not in entry:raise RuntimeError('I lost fallback refusal evidence.')
            equal(entry['monotonic_ns'],None)
    check('one early retention interruption still leaves an irreversible refusal',interrupted_retention)
    def trailing_clock_failure():
        with model() as m:
            row=spawn(m);m.pump.arm_exit_coverage('parent',m.clock.value);m.pump.tick(0)
            emit(m,row);actual=m.queue.control;failed=False;clock=p.notice_module.now_ns
            def control(changes,count,timeout):
                nonlocal failed
                events=actual(changes,count,timeout);failed=True;return events
            def failing_clock():
                if failed:raise OSError(5,'modeled successful-poll trailing clock failure')
                return clock()
            with patch.object(m.queue,'control',control),patch.object(p.notice_module,'now_ns',failing_clock):
                check('successful poll with failed trailing clock refuses',lambda:m.pump.tick(0),'watched capture')
            poll=row['exit_notice'].polls[-1]
            equal(poll['after_ns'],None);equal(len(poll['events']),1)
            if 'after_clock_error' not in poll:raise RuntimeError('I lost the trailing clock failure.')
            equal(row['process'].poll_calls,0);equal(m.pump.capture_complete('parent'),False)
    check('missing trailing poll stamp refuses without None arithmetic or lost event data',trailing_clock_failure)
    for eof in (False,True):
        def callback_interrupt(eof=eof):
            with model() as m:
                original=KeyboardInterrupt('modeled callback cancellation')
                def stop(*args):raise original
                row=spawn(m,**{'end_callbacks' if eof else 'callbacks':{'stdout':stop}})
                if eof:row['process'].finish()
                else:row['process'].write('stdout',b'raw bytes')
                try:m.pump.tick(0)
                except KeyboardInterrupt as error:
                    if error is not original:raise RuntimeError('I replaced callback cancellation.')
                else:raise RuntimeError('I swallowed callback cancellation.')
                equal(row['process'].poll_calls,0);equal(m.pump.capture_complete('parent'),False)
                if not row['exit_refusals'] or not row['callback_errors']:
                    raise RuntimeError('I lost callback cancellation evidence.')
        check(('EOF' if eof else 'data')+' callback cancellation retains refusal without reap',callback_interrupt)
    for case in ('foreign','error','duplicate','failed-poll','interrupted-poll'):
        def bad_notice(case=case):
            with model() as m:
                row=spawn(m);row['process'].finish();emit(m,row)
                if case=='foreign':m.queue.events[0].ident+=1
                elif case=='error':m.queue.events[0].flags=0x4000
                elif case=='duplicate':m.queue.events.append(copy.copy(m.queue.events[0]))
                elif case=='failed-poll':m.queue.poll_error=OSError(5,'modeled failed poll')
                else:m.queue.poll_error=KeyboardInterrupt('modeled interrupted poll')
                if case=='interrupted-poll':
                    try:m.pump.tick(0)
                    except KeyboardInterrupt as error:
                        if error is not m.queue.poll_error:raise RuntimeError('I replaced cancellation.')
                    else:raise RuntimeError('I swallowed cancellation.')
                else:check(case+' refuses watched tick',lambda:m.pump.tick(0),'watched capture')
                equal(row['process'].poll_calls,0);equal(m.pump.capture_complete('parent'),False)
                if not row['exit_refusals']:raise RuntimeError('I lost the native notice failure.')
                if case!='duplicate':equal(row['exit_notice'].notice_ns,None)
        check('Pump wiring retains '+case+' notice failure without reap',bad_notice)
    def gap():
        with model() as m:
            row=spawn(m);m.pump.arm_exit_coverage('parent',m.clock.value);m.pump.tick(0)
            m.clock.value+=11_000_000
            check('armed cadence gap refuses',lambda:m.pump.tick(0),'watched capture')
            equal(len(row['exit_iterations']),2);equal(row['process'].poll_calls,0)
    check('actual armed iteration gaps remain in refusal evidence',gap)
    def setup_duration():
        with model() as m:
            row=spawn(m);m.pump.tick(0);m.clock.value+=90*NS;m.pump.tick(0)
            # I preserve pre-dispatch history, then begin qualified coverage
            # from a recent iteration and the actual dispatch marker.
            m.clock.value+=5_000_000;m.pump.tick(0)
            dispatch=m.clock.value;m.pump.arm_exit_coverage('parent',dispatch)
            m.clock.value+=5_000_000;m.pump.tick(0)
            equal(row['exit_refusals'],[])
            if not row['exit_coverage_index']>0:raise RuntimeError('I conflated setup with dispatch coverage.')
    check('original compiler setup does not acquire a ten-second or cadence deadline',setup_duration)
    def retroactive_gap():
        with model() as m:
            row=spawn(m);m.pump.tick(0)
            dispatch=m.clock.value;m.clock.value+=11_000_000;m.pump.tick(0)
            check('late-consumed dispatch retains earlier gap refusal',
                lambda:m.pump.arm_exit_coverage('parent',dispatch),'watched capture')
            equal(row['process'].poll_calls,0)
    check('late dispatch admission checks retained earlier coverage',retroactive_gap)
    def positive_packet(prefix=False):
        with model() as m:
            row=spawn(m);process=row['process'];rows,old_window=phases.fixture()
            child=60000
            for phase in rows:phase['pid']=row['pid'] if phase['phase']=='supervisor-status' else child
            rows[-1].update(child_pid=child,wait_result=child)
            # The modeled parent starts at 99s, while the retained product
            # supervisor starts its own ten-second child at100s.
            if prefix:
                for moment in (99_990_000_000,99_995_000_000):
                    m.clock.value=moment;m.pump.tick(0)
            m.clock.value=100*NS;m.pump.arm_exit_coverage('parent',100*NS)
            for start in range(100*NS,110_020_000_001,5_000_000):
                m.clock.value=start
                if start==110_005_000_000:process.finish()
                if start==110_010_000_000:emit(m,row)
                m.pump.tick(0)
                if m.pump.done('parent'):break
            observations={key:old_window[key] for key in ('pre_start_ns','pre_end_ns','sample_start_ns',
                'sample_end_ns','post_start_ns','post_end_ns')}
            window=m.pump.build_exit_window('parent',rows,observations,child_pid=child)
            equal(window['parent_pid'],process.pid);equal(window['schema_version'],2)
            equal(window['exit_notice_ns'],row['exit_notice'].notice_ns)
            equal(window['reap_observation_ns'],row['terminal_ns'])
            equal(len(window['iterations']),len(row['exit_iterations'])-row['exit_coverage_index'])
            if prefix:
                if not row['exit_coverage_index']>0:raise RuntimeError('I did not exercise sliced coverage.')
                changed=copy.deepcopy(row['exit_wait_policy']);changed[0]['selector_timeout_seconds']=.003
                with patch.dict(row,exit_wait_policy=changed):
                    m.pump.build_exit_window('parent',rows,observations,child_pid=child)
            check('builder rejects forged owned clock field',lambda:m.pump.build_exit_window('parent',rows,
                dict(observations,command_terminal_ns=0),child_pid=child),'different helper observation schema')
            for name,changed,message in [
                ('forced cleanup',dict(forced_cleanup=True),'watched capture'),
                ('incomplete owner',dict(terminal_ns=None),'watched capture'),
                ('nonwatched owner',dict(exit_notice_required=False),'watched capture'),
                ('unarmed coverage',dict(exit_coverage_start_ns=None),'coverage differing'),
                ('foreign dispatch',dict(exit_coverage_start_ns=100*NS+1),'coverage differing'),
                ('missing wait policies',dict(exit_wait_policy=[]),'incomplete controller wait-policy')]:
                with patch.dict(row,changed):
                    check('builder refuses '+name,lambda:m.pump.build_exit_window('parent',rows,observations,
                          child_pid=child),message)
            for key,value in [('selector_timeout_seconds',.003),('notice_poll_timeout_seconds',.001)]:
                changed=copy.deepcopy(row['exit_wait_policy']);changed[row['exit_coverage_index']][key]=value
                with patch.dict(row,exit_wait_policy=changed):
                    check('builder refuses unsafe '+key,lambda:m.pump.build_exit_window('parent',rows,observations,
                          child_pid=child),'unsafe controller wait-policy')
            for policy in row['exit_wait_policy']:
                if not 0<=policy['selector_timeout_seconds']<=.002:raise RuntimeError('I widened my selector wait.')
                equal(policy['notice_poll_timeout_seconds'],0)
            manifest=m.pump.close(allow_incomplete=True)
            m.finalized=True
            equal(manifest['processes'][0]['exit_observation']['queue_closed'],True)
            equal(m.queue.closed,1)
    check('builder derives exact v2 window from actual modeled ownership and pipe clocks',positive_packet)
    check('builder validates a nonzero coverage slice and only its selected policy bounds',lambda:positive_packet(True))
    def first_sliced_notice():
        with model() as m:
            row=spawn(m);child=60000
            for moment in (99_990_000_000,99_995_000_000):m.clock.value=moment;m.pump.tick(0)
            m.clock.value=100*NS;row['process'].finish();emit(m,row);m.pump.tick(0)
            m.pump.arm_exit_coverage('parent',100*NS+1)
            rows,_=phases.fixture()
            for phase,moment in zip(rows,(100*NS+1,100*NS+2,100*NS+3,100*NS+10)):
                phase['pid']=row['pid'] if phase['phase']=='supervisor-status' else child
                phases.moment(phase,moment)
            rows[-1].update(child_pid=child,wait_result=child)
            phases.moment(rows[-1],100*NS,'parent_start_')
            names=('pre_start_ns','pre_end_ns','sample_start_ns','sample_end_ns','post_start_ns','post_end_ns')
            observations={name:100*NS+i+4 for i,name in enumerate(names)}
            check('first sliced notice keeps its real outside predecessor and refuses',lambda:
                m.pump.build_exit_window('parent',rows,observations,child_pid=child),'clocks differing from actual polls')
    check('first-sliced notice ambiguity refuses without rewriting history',first_sliced_notice)
    def actual_owner(interrupt):
        global p
        owner=load('watched_pump_actual_owner','controller_owner.py')
        original=p;p=owner.io.capture
        try:
            with model(pump_type=owner.OwnedPump) as m:
                original_factory=p.make_exit_notice
                def factory(process):
                    if interrupt:m.pump._receive(owner.signal.SIGINT,None)
                    return original_factory(process)
                with patch.object(p,'make_exit_notice',factory):
                    if interrupt:
                        try:spawn(m)
                        except owner.ControllerInterrupted:row=m.pump.children['parent']
                        else:raise RuntimeError('I missed deferred owner cancellation.')
                    else:row=spawn(m)
                if interrupt:
                    manifest=m.pump.capture_forensics('modeled deferred cancellation')
                    evidence=manifest['processes'][0]['exit_observation']
                    equal(evidence['registration']['outcome'],'registered')
                    equal(evidence['exit_origin_kind'],'unavailable')
                    equal(row['process'].poll_calls,0)
                    equal(m.pump.cleanup_owned('parent','modeled explicit cancellation cleanup',
                        m.clock.value+NS),True)
                else:
                    row['process'].finish();emit(m,row);m.pump.tick(0)
                manifest=m.pump.close(allow_incomplete=interrupt);m.finalized=True
                equal(manifest['controller_owner']['interrupted'],interrupt)
                equal(manifest['controller_owner']['finalization_complete'],True)
                equal(manifest['processes'][0]['capture_complete'],not interrupt)
                equal(manifest['processes'][0]['exit_observation']['queue_closed'],True)
        finally:p=original
    check('real standalone owner retains watched final custody',lambda:actual_owner(False))
    check('real standalone owner keeps registration through deferred cancellation and cleanup',lambda:actual_owner(True))
    print(json.dumps(dict(kind='watched_pump_real_pipe_modeled_queue_controls',passed=len(results),
        native_execution=False,descriptive_raw_report_valid=False,controls=results),indent=2))


if __name__=='__main__':main()
