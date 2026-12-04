"""I model queue syscalls; I launch no process and grant no native evidence."""
import contextlib
import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('modeled_exit_notice',Path(__file__).with_name('exit_notice.py'))
n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)
real_make_event=n.make_event
results=[]


class Process:
    def __init__(self,pid=100,returncode=None):self.pid,self.returncode=pid,returncode
    def poll(self):raise RuntimeError('I forbid all modeled premature reap calls.')
    def wait(self):raise RuntimeError('I forbid all modeled premature wait calls.')


class Queue:
    def __init__(self):self.steps=[[],[]];self.calls=[];self.closed=0;self.error=None
    def fileno(self):return 77
    def control(self,changes,count,timeout):
        self.calls.append((changes,count,timeout))
        if timeout!=0:raise RuntimeError('I refuse a blocking modeled notice poll.')
        step=self.steps.pop(0) if self.steps else []
        if isinstance(step,BaseException):raise step
        return step
    def close(self):
        self.closed+=1
        if self.error:raise self.error


def event(**changed):
    row=dict(ident=100,filter=-5,flags=0x8011,fflags=0x80000000,data=-9,udata=0)
    row.update(changed);return SimpleNamespace(**row)


@contextlib.contextmanager
def model():
    q=Queue();clock=itertools.count(1)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(n.subprocess,'Popen',Process))
        stack.enter_context(patch.multiple(n.select,create=True,**n.KQUEUE_CONSTANTS))
        for key,value in dict(make_queue=lambda:q,make_event=lambda pid:('request',pid),
            get_inheritable=lambda fd:False,platform_name=lambda:'darwin',now_ns=lambda:next(clock)).items():
            stack.enter_context(patch.object(n,key,value))
        yield n.ExitNotice(Process()),q


def check(name,action,refuses=False):
    try:action()
    except n.NoticeRefusal:
        if not refuses:raise
    else:
        if refuses:raise RuntimeError('I missed notice refusal: '+name)
    results.append(dict(name=name,passed=True))


def equal(actual,expected):
    if actual!=expected:raise RuntimeError((actual,expected))


def main():
    def happy():
        with model() as (notice,q):
            reg=notice.register();equal(reg['outcome'],'registered')
            equal(reg['errno'],0);equal(reg['result_count'],0);equal(reg['queue_cloexec'],True)
            equal(q.calls,[([('request',100)],0,0),(None,2,0)])
            empty=notice.poll();equal(empty['events'],[]);equal(notice.notice_ns,None)
            q.steps=[[event()]];row=notice.poll()
            equal(notice.notice_ns,row['after_ns']);equal(notice.last_prior_poll_ns,empty['after_ns'])
            equal(row['events'][0]['data'],-9)
            equal(notice.process.pid,100);notice.close();notice.close();equal(q.closed,1)
    check('owned registration nonblocking polling raw event and exactly-once close',happy)
    def first():
        with model() as (notice,q):
            reg=notice.register();q.steps=[[event()]];notice.poll()
            equal(notice.last_prior_poll_ns,reg['initial_poll']['after_ns'])
    check('first regular notice retains initial-poll predecessor',first)
    def request_literals():
        with model() as (notice,q):
            notice.register();calls=[]
            def recorder(*args,**kwargs):calls.append((args,kwargs));return 'event'
            with patch.object(n.select,'kevent',recorder,create=True):
                equal(real_make_event(100),'event')
            reg=notice.registration
            equal(calls,[((reg['pid'],),dict(filter=reg['requested_filter'],
                flags=reg['requested_flags'],fflags=reg['requested_fflags'],data=0,
                udata=reg['requested_udata']))])
            equal(reg['requested_flags'],sum(n.KQUEUE_CONSTANTS[k] for k in
                  ('KQ_EV_ADD','KQ_EV_ENABLE','KQ_EV_ONESHOT')))
            equal(reg['requested_filter'],n.KQUEUE_CONSTANTS['KQ_FILTER_PROC'])
            equal(reg['requested_fflags'],n.KQUEUE_CONSTANTS['KQ_NOTE_EXIT'])
    check('real event constructor matches retained requests and pinned constants',request_literals)
    def registration_clock_failure():
        with model() as (notice,q):
            original=KeyboardInterrupt('modeled registration cancellation');failed=False
            real_clock=n.now_ns
            def clock():
                if failed:raise OSError(5,'modeled registration clock failure')
                return real_clock()
            def cancel(changes,count,timeout):
                nonlocal failed
                failed=True;raise original
            q.control=cancel
            with patch.object(n,'now_ns',clock):
                try:notice.register()
                except KeyboardInterrupt as caught:
                    if caught is not original:raise RuntimeError('I replaced registration cancellation.')
                else:raise RuntimeError('I swallowed registration cancellation.')
            equal(notice.refused,True);equal(notice.registration['after_ns'],None)
            if 'after_clock_error' not in notice.registration or 'clock_error' not in notice.errors[0]:
                raise RuntimeError('I lost registration or refusal-clock evidence.')
            notice.close()
    check('registration cancellation survives trailing and refusal-clock failures',registration_clock_failure)
    def registration_event():
        with model() as (notice,q):
            q.steps=[[event()]]
            try:notice.register()
            except n.NoticeRefusal:pass
            equal(notice.refused,True);equal(notice.registration['result_count'],1)
            equal(notice.registration['initial_poll'],None);equal(notice.notice_ns,None)
            notice.poll()
    check('nonempty registration syscall result refuses',registration_event,True)
    for stage in ('registration','initial poll','regular poll','close'):
        for exception in (KeyboardInterrupt,SystemExit):
            def cancel(stage=stage,exception=exception):
                with model() as (notice,q):
                    error=exception('modeled cancellation')
                    if stage=='registration':q.steps=[error]
                    elif stage=='initial poll':q.steps=[[],error]
                    else:
                        notice.register()
                        if stage=='regular poll':q.steps=[error]
                        else:q.error=error
                    try:notice.close() if stage=='close' else notice.poll() if stage=='regular poll' else notice.register()
                    except exception as caught:
                        if caught is not error:raise RuntimeError('I replaced my cancellation exception.')
                    else:raise RuntimeError('I swallowed my cancellation exception.')
                    equal(notice.refused,True)
                    if not notice.errors:raise RuntimeError('I lost cancellation evidence.')
                    if stage!='close':notice.close()
            check(stage+' preserves '+exception.__name__+' and refusal',cancel)
    def registration_error(error,outcome):
        with model() as (notice,q):
            q.steps=[error]
            try:notice.register()
            except n.NoticeRefusal:pass
            equal(notice.registration['outcome'],outcome);equal(notice.refused,True)
            equal(notice.registration['errno'],error.errno or 0)
            if not (notice.registration['before_ns']<notice.registration['after_ns']):
                raise RuntimeError('I lost my failed syscall bracket.')
            check('failed registration cannot retry '+outcome,notice.register,True)
            notice.close();equal(q.closed,1)
    for error,outcome in [(ProcessLookupError(3,'absent'),'esrch'),(OSError(22,'invalid'),'failed'),
                          (InterruptedError(4,'interrupted'),'failed')]:
        check('retained registration exception '+repr(error),lambda error=error,outcome=outcome:
              registration_error(error,outcome))
    def initial_event(raw):
        with model() as (notice,q):
            q.steps=[[],[raw]]
            try:notice.register()
            except n.NoticeRefusal:pass
            equal(notice.registration['outcome'],'first_poll_exit')
            equal(notice.notice_ns,None);equal(notice.refused,True)
            notice.poll()
    check('immediate first poll refuses without origin',lambda:initial_event(event()),True)
    check('immediate error first poll refuses without origin',lambda:initial_event(event(flags=0x4000)),True)
    def fail_registration(field,value):
        with model() as (notice,q):
            if field=='platform':
                with patch.object(n,'platform_name',lambda:value):notice.register()
            elif field=='inheritable':
                with patch.object(n,'get_inheritable',lambda fd:value):notice.register()
            elif field=='constant':
                with patch.object(n.select,'KQ_EV_ADD',value):notice.register()
            elif field=='returncode':notice.process.returncode=value;notice.register()
    for field,value in [('platform','linux'),('inheritable',True),('constant',2),('returncode',0)]:
        check('refuse '+field,lambda field=field,value=value:fail_registration(field,value),True)
    def bad_creation():
        with model() as (notice,q):
            def fail():raise OSError(24,'fd limit')
            with patch.object(n,'make_queue',fail):
                try:notice.register()
                except n.NoticeRefusal:pass
            equal(notice.refused,True);equal(notice.registration['errno'],24)
            equal(notice.queue,None);notice.close()
    check('queue creation failure retains refusal',bad_creation)
    for error in (OSError(5,'read'),InterruptedError(4,'interrupted')):
        def failed_poll(error=error):
            with model() as (notice,q):
                notice.register();q.steps=[error]
                try:notice.poll()
                except n.NoticeRefusal:pass
                equal(notice.refused,True);equal(notice.notice_ns,None)
                row=notice.polls[-1]
                if not row['before_ns']<row['after_ns']:raise RuntimeError('I lost my failed poll bracket.')
                notice.poll()
        check('failed regular poll sticky '+repr(error),failed_poll,True)
    for key,value in [('ident',200),('filter',-4),('flags',0x4000),('fflags',0),('udata',1),
                      ('data',True),('ident',True),('flags',-1),('fflags',-1)]:
        def bad_event(key=key,value=value):
            with model() as (notice,q):
                notice.register();q.steps=[[event(**{key:value})]];notice.poll()
        check('foreign event '+key+' '+str(value),bad_event,True)
    def duplicate(same_poll):
        with model() as (notice,q):
            notice.register()
            q.steps=[[event(),event()]] if same_poll else [[event()],[event()]]
            notice.poll()
            notice.poll()
    check('same-poll duplicate event',lambda:duplicate(True),True)
    check('later duplicate event',lambda:duplicate(False),True)
    def early_reap():
        with model() as (notice,q):
            notice.register();notice.process.returncode=0;notice.poll()
    check('external early reap refuses',early_reap,True)
    def repeat():
        with model() as (notice,q):notice.register();notice.register()
    check('registration cannot repeat',repeat,True)
    def closed():
        with model() as (notice,q):notice.register();notice.close();notice.poll()
    check('closed queue cannot poll',closed,True)
    def close_failure():
        with model() as (notice,q):
            notice.register();q.error=OSError(5,'close')
            try:notice.close()
            except n.NoticeRefusal:pass
            equal(notice.refused,True);notice.close();equal(q.closed,1)
    check('close failure retained without retry',close_failure)
    with model():
        for label,process in [('foreign object',object()),('zero PID',Process(0)),
                              ('boolean PID',Process(True)),('string PID',Process('100'))]:
            check('independent Popen identity '+label,lambda process=process:n.ExitNotice(process),True)
    print(json.dumps(dict(kind='exit_notice_modeled_queue_controls',passed=len(results),
        native_execution=False,descriptive_raw_report_valid=False,controls=results),indent=2))


if __name__=='__main__':main()
