"""I retain independent owned-parent exit delivery, never physical exit time.

I neither drain nor reap. My caller must register immediately after storing its
Popen result, poll once per bounded drain iteration, and prevent ordinary reap
until my notice and both actual pipe finalizers. This component alone grants no
native or observation acceptance. Queue syscalls are modeled in local controls.
"""
import errno
import os
import select
import subprocess
import sys
import time

KQUEUE_CONSTANTS=dict(KQ_FILTER_PROC=-5,KQ_EV_ADD=1,KQ_EV_ENABLE=4,KQ_EV_ONESHOT=16,
                      KQ_EV_ERROR=0x4000,KQ_NOTE_EXIT=0x80000000)
MAX_EVENTS=2
platform_name=lambda:sys.platform
make_queue=lambda:select.kqueue()
make_event=lambda pid:select.kevent(pid,filter=-5,flags=21,fflags=0x80000000,data=0,udata=0)
get_inheritable=os.get_inheritable


def now_ns():return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class NoticeRefusal(RuntimeError):pass


class ExitNotice:
    def __init__(self,process):
        if not isinstance(process,subprocess.Popen) or type(process.pid) is not int or process.pid<=0:
            raise NoticeRefusal('I require my independently stored Popen-owned parent.')
        self.process=process  # I keep the unreaped PID reserved through capture.
        self.queue=None
        self.closed=False
        self.refused=False
        self.errors=[]
        self.polls=[]
        self.notice_ns=None
        self.last_prior_poll_ns=None
        self._prior_poll_ns=None
        self.registration=dict(pid=process.pid,before_ns=None,after_ns=None,
            requested_filter=-5,requested_flags=21,requested_fflags=0x80000000,
            requested_udata=0,outcome='failed',result_count=None,errno=0,
            queue_cloexec=False,initial_poll=None)

    def _fail(self,message,error=None):
        self.refused=True
        record=dict(message=message,error=None if error is None else repr(error),monotonic_ns=None)
        self.errors.append(record)
        try:record['monotonic_ns']=now_ns()
        except BaseException as clock_error:
            record['clock_error']=repr(clock_error)
            if error is None and not isinstance(clock_error,Exception):raise
        if error is not None and not isinstance(error,Exception):
            raise error
        raise NoticeRefusal(message) from error

    def register(self):
        if self.closed or self.refused or self.queue is not None or self.registration['before_ns'] is not None:
            self._fail('I refuse repeated or closed exit registration.')
        if platform_name()!='darwin' or any(getattr(select,key,None)!=value
                                           for key,value in KQUEUE_CONSTANTS.items()):
            self._fail('I refuse unsupported native exit constants or platform.')
        if self.process.returncode is not None:
            self._fail('I refuse an already reaped owned parent.')
        try:
            self.queue=make_queue()
            self.registration['queue_cloexec']=not get_inheritable(self.queue.fileno())
            if not self.registration['queue_cloexec']:
                self._fail('I refuse an inheritable native exit queue.')
            event=make_event(self.process.pid)
            self.registration['before_ns']=now_ns()
            try:
                # max_events=0 submits the changelist only. I collect any
                # immediate event separately, with an independent empty poll.
                events=self.queue.control([event],0,0)
            except BaseException:
                try:self.registration['after_ns']=now_ns()
                except BaseException as clock_error:self.registration['after_clock_error']=repr(clock_error)
                raise
            self.registration['after_ns']=now_ns()
            self.registration['result_count']=len(events)
            if events:self._fail('I refuse registration-time native events.')
            self.registration['outcome']='registered'
            row=self._poll_raw()
            self.registration['initial_poll']=row
            if row['events']:
                self.registration['outcome']='first_poll_exit'
                self._fail('I refuse an immediate initial native event.')
            self._prior_poll_ns=row['after_ns']
        except NoticeRefusal:raise
        except BaseException as error:
            number=error.errno if isinstance(error,OSError) and type(error.errno) is int else 0
            self.registration['errno']=number
            self.registration['outcome']='esrch' if number==errno.ESRCH else 'failed'
            self._fail('I refuse failed native exit registration without fallback.',error)
        return self.registration

    def _poll_raw(self):
        row=dict(before_ns=now_ns(),after_ns=None,events=[])
        # I retain even failed and partially decoded polls for forensic use.
        self.polls.append(row)
        try:events=self.queue.control(None,MAX_EVENTS,0)
        except BaseException:
            try:row['after_ns']=now_ns()
            except BaseException as clock_error:row['after_clock_error']=repr(clock_error)
            raise
        after_error=None
        try:row['after_ns']=now_ns()
        except BaseException as error:
            row['after_clock_error']=repr(error);after_error=error
        for event in events:
            row['events'].append({name:getattr(event,name) for name in
                                 ('ident','filter','flags','fflags','data','udata')})
        if after_error is not None:raise after_error
        return row

    def poll(self):
        if self.closed or self.refused or self.registration['outcome']!='registered' or self._prior_poll_ns is None:
            self._fail('I refuse polling an ineligible native exit queue.')
        if self.process.returncode is not None:
            self._fail('I refuse a parent reaped before capture ends.')
        try:row=self._poll_raw()
        except BaseException as error:self._fail('I refuse failed native exit polling.',error)
        try:
            for event in row['events']:
                if not (all(type(value) is int for value in event.values()) and
                        event['ident']==self.process.pid and event['filter']==-5 and
                        event['flags']>=0 and not event['flags'] & 0x4000 and
                        event['fflags']>=0 and event['fflags'] & 0x80000000 and event['udata']==0):
                    self._fail('I refuse a foreign or erroneous native exit event.')
                if self.notice_ns is not None:self._fail('I refuse duplicate native exit delivery.')
                self.notice_ns=row['after_ns'];self.last_prior_poll_ns=self._prior_poll_ns
        finally:self._prior_poll_ns=row['after_ns']
        return row

    def close(self):
        if self.closed:return
        self.closed=True
        if self.queue is not None:
            try:self.queue.close()
            except BaseException as error:self._fail('I could not close my native exit queue.',error)
