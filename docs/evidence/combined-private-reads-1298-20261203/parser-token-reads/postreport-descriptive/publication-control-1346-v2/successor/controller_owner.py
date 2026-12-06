"""I own standalone controller launch/finalization; I grant no observation.

I defer the controller's ordinary SIGINT/TERM/HUP handlers until a Popen result
has been stored by Pump. I require a main-thread, single-threaded controller
with no foreign Python signal handlers. I change no signal mask or child exec
handler disposition. I cannot survive SIGKILL, interpreter failure or arbitrary
asynchronous exceptions. Actual hosted controls and whole-observer review remain
required before native use.
"""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
import threading

spec=importlib.util.spec_from_file_location("standalone_controller_io",Path(__file__).with_name("controller_io.py"))
io=importlib.util.module_from_spec(spec)
spec.loader.exec_module(io)
publication=io._load('owned_capture_publication','publication.py')


class ControllerInterrupted(BaseException):
    def __init__(self, signum, label=None, manifest=None):
        super().__init__("I retain owned capture after controller interruption: "+str(signum))
        self.signum,self.label,self.manifest=signum,label,manifest


class UnclosedOwnership(BaseException):
    def __init__(self,owner,primary):
        super().__init__('I retain unresolved owned processes; my standalone entry point must terminate this phase.')
        self.owner,self.primary=owner,primary
        self.manifest=owner.final_manifest


MAX_STAGE_OWNERS=2
_STAGE_OWNERS=[]


def _owner_boundary_require(value,message):
    if not value:raise RuntimeError('I refuse my standalone owner boundary: '+message+'.')


def _register_owner(pump):
    _owner_boundary_require(type(_STAGE_OWNERS) is list,'a malformed owner registry')
    _owner_boundary_require(type(pump) is OwnedPump,'a foreign owner class')
    _owner_boundary_require(len(_STAGE_OWNERS)<MAX_STAGE_OWNERS,'too many unacknowledged owners')
    _owner_boundary_require(not any(prior is pump for prior in _STAGE_OWNERS),'a repeated owner registration')
    _STAGE_OWNERS.append(pump)


def verify_owner_boundary():
    """I check cached Python resource APIs; I prove no kernel or capture fact."""
    _owner_boundary_require(type(_STAGE_OWNERS) is list and len(_STAGE_OWNERS)<=MAX_STAGE_OWNERS,'a malformed owner registry')
    _owner_boundary_require(len({id(pump) for pump in _STAGE_OWNERS})==len(_STAGE_OWNERS),'duplicate registered owners')
    for pump in _STAGE_OWNERS:
        _owner_boundary_require(type(pump) is OwnedPump,'a foreign owner class')
        state=vars(pump)
        _owner_boundary_require(state.get('_owner_closed') is True,'an unclosed owner')
        _owner_boundary_require(type(state.get('_installed')) is list and not state['_installed'],'unrestored owner handlers')
        _owner_boundary_require(state['selector'].get_map() is None,'an open selector')
        children=state['children']
        _owner_boundary_require(type(children) is dict,'malformed cached children')
        for row in children.values():
            _owner_boundary_require(type(row) is dict and type(row['outputs']) is dict,'a malformed cached row')
            process=row['process']
            if process is None:
                _owner_boundary_require(type(row.get('setup_error')) is str,'an ambiguous reserved child')
            else:
                _owner_boundary_require(type(process.returncode) is int,'an unreaped process')
                for channel in ('stdin','stdout','stderr'):
                    stream=getattr(process,channel)
                    _owner_boundary_require(stream is None or stream.closed is True,'an open process stream')
            for stream in row['outputs'].values():
                _owner_boundary_require(stream.closed is True,'an open retained output')
            notice=row.get('exit_notice')
            if notice is not None:
                _owner_boundary_require(notice.closed is True,'an open exit notice')
                _owner_boundary_require(notice.queue is None or notice.queue.closed is True,'an open exit queue')
    _owner_boundary_require(threading.current_thread() is threading.main_thread() and threading.active_count()==1,'a changed standalone thread context')
    _owner_boundary_require(not signal.pthread_sigmask(signal.SIG_BLOCK,[]),'a changed standalone signal mask')
    expected={signal.SIGINT:signal.default_int_handler,signal.SIGTERM:signal.SIG_DFL,signal.SIGHUP:signal.SIG_DFL}
    _owner_boundary_require(all(signal.getsignal(number)==handler for number,handler in expected.items()),'changed standalone cancellation defaults')
    ignores={getattr(signal,name) for name in ('SIGPIPE','SIGXFZ','SIGXFSZ') if hasattr(signal,name)}
    for number in signal.valid_signals():
        handler=signal.getsignal(number)
        allowed=(handler==signal.SIG_DFL or number==signal.SIGINT and handler is signal.default_int_handler or number in ignores and handler==signal.SIG_IGN)
        _owner_boundary_require(allowed,'a foreign signal disposition')
    _STAGE_OWNERS.clear()


class OwnedPump(io.capture.Pump):
    def __init__(self,directory,**kwargs):
        if threading.current_thread() is not threading.main_thread() or threading.active_count()!=1:
            raise RuntimeError("I require a standalone main-thread controller without Python workers.")
        self._signals=(signal.SIGINT,signal.SIGTERM,signal.SIGHUP)
        expected={signal.SIGINT:signal.default_int_handler,signal.SIGTERM:signal.SIG_DFL,signal.SIGHUP:signal.SIG_DFL}
        self._previous={number:signal.getsignal(number) for number in self._signals}
        if self._previous!=expected:
            raise RuntimeError("I refuse non-default standalone cancellation dispositions.")
        self._initial_handlers={}
        self._initial_dispositions={}
        reset_ignores={getattr(signal,name) for name in ('SIGPIPE','SIGXFZ','SIGXFSZ') if hasattr(signal,name)}
        for number in signal.valid_signals():
            handler=signal.getsignal(number)
            allowed=(handler==signal.SIG_DFL or
                     (number==signal.SIGINT and handler is signal.default_int_handler) or
                     (number in reset_ignores and handler==signal.SIG_IGN))
            if not allowed:
                raise RuntimeError("I refuse foreign or ignored signal dispositions during owned launch.")
            self._initial_handlers[number]=handler
            self._initial_dispositions[str(int(number))]=('SIG_DFL' if handler==signal.SIG_DFL else
                'SIG_IGN_restored_by_Popen' if handler==signal.SIG_IGN else 'default_int_handler')
        mask=signal.pthread_sigmask(signal.SIG_BLOCK,[])
        if mask:
            raise RuntimeError("I refuse blocked standalone control signals.")
        self._initial_mask=sorted(int(number) for number in mask)
        self._owner_closed=False
        self._cleanup_depth=0
        self._pending_signal=None
        self._pending_stamp=None
        self._signal_clock_failure=False
        self._pending_count=0
        self._manifest=None
        self._manifest_storage=None
        self._forensic_history=[]
        self._handler=self._receive
        self._installed=[]
        _register_owner(self)
        try:
            for number in self._signals:
                signal.signal(number,self._handler)
                self._installed.append(number)
            super().__init__(directory,**kwargs)
        except BaseException as error:
            error.controller_owner_failure=self._owner_evidence(self._restore())
            raise

    def _receive(self,number,frame):
        # I do not raise during the Popen-return/ownership-store interval.
        if self._pending_signal is None:
            self._pending_signal=number
            try:self._pending_stamp=io.capture.now_ns()
            except BaseException:self._signal_clock_failure=True
        self._pending_count=min(self._pending_count+1,2**31-1)

    def _open(self):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("I require main-thread owner operations.")
        if self._owner_closed:
            raise RuntimeError("I refuse operations after owner finalization.")

    def _pending(self,label=None):
        if not self._cleanup_depth and self._pending_signal is not None:
            raise ControllerInterrupted(self._pending_signal,label)

    def _dispositions(self):
        if any(signal.getsignal(number) is not self._handler for number in self._signals):
            raise RuntimeError("I refuse changed controller cancellation handlers.")
        if signal.getsignal(signal.SIGCHLD)!=signal.SIG_DFL:
            raise RuntimeError("I refuse changed standalone child reaping.")

    def spawn(self,label,*args,**kwargs):
        self._open()
        if self._cleanup_depth:
            raise RuntimeError("I refuse a new launch during failed-capture cleanup.")
        self._dispositions()
        self._pending(label)
        if threading.active_count()!=1:
            raise RuntimeError("I refuse Python worker threads during owned launch.")
        if signal.pthread_sigmask(signal.SIG_BLOCK,[]):
            raise RuntimeError("I refuse a changed standalone signal mask.")
        if any(signal.getsignal(number)!=handler for number,handler in self._initial_handlers.items()
               if number not in self._signals):
            raise RuntimeError("I refuse changed inherited signal dispositions.")
        row=super().spawn(label,*args,**kwargs)
        self._pending(label)
        return row

    def tick(self,*args,**kwargs):
        self._open()
        self._dispositions()
        self._pending()
        super().tick(*args,**kwargs)
        self._pending()

    def wait_until(self,*args,**kwargs):
        self._open()
        self._pending()
        return super().wait_until(*args,**kwargs)

    def kill_owned(self,*args,**kwargs):
        self._open()
        return super().kill_owned(*args,**kwargs)

    def abandon_capture(self,*args,**kwargs):
        self._open()
        return super().abandon_capture(*args,**kwargs)

    @contextlib.contextmanager
    def failure_drain(self):
        """I allow draining/explicit cleanup after failure, never new launches."""
        self._open()
        self._cleanup_depth+=1
        try:yield
        finally:self._cleanup_depth-=1

    def drain_until(self,deadline_ns):
        """I preserve natural product deadlines; I do not kill on timeout."""
        self._open()
        if type(deadline_ns) is not int:raise ValueError("I require a monotonic drain deadline.")
        with self.failure_drain():
            while not all(self.done(label) for label in self.children):
                left=deadline_ns-io.capture.now_ns()
                if left<=0:return False
                self.tick(min(.002,left/1_000_000_000))
        return True

    def cleanup_owned(self,label,reason,deadline_ns):
        """I explicitly force only an owned group; every such action is retained.

        The top-level controller chooses when cleanup is permitted. It must let
        the product's original parent/deadlines run after an observation refusal.
        A refused watched row is cleanup-only: its eventual returncode is
        post-cleanup data, not proof of an unmodified natural product outcome.
        I do not turn failed cleanup or missing terminal evidence into success.
        """
        self._open()
        if type(deadline_ns) is not int:raise ValueError("I require a monotonic cleanup deadline.")
        with self.failure_drain():
            if self.done(label):return True
            self.kill_owned(label,reason,process_group=True)
            if super().wait_until(label,deadline_ns):return True
            self.abandon_capture(label,reason)
            return self.done(label)

    def _restore(self):
        errors=[]
        for number in reversed(self._installed):
            try:
                if signal.getsignal(number) is not self._handler:
                    errors.append("I observed a changed cancellation handler: "+str(number))
                signal.signal(number,self._previous[number])
            except BaseException as error:errors.append(repr(error))
        self._installed=[]
        return errors

    @property
    def final_manifest(self):
        return copy.deepcopy(self._manifest)

    @property
    def final_manifest_storage(self):
        return copy.deepcopy(self._manifest_storage)

    def finalized_exit_window(self,label,observations,*,child_pid):
        """I bind source/data to final custody, without granting native acceptance.

        I deliberately refuse unterminated output on either stream, as my bound
        phase parser requires. I never retry that refused observation.
        """
        io.require(self._owner_closed is True,'I require finalized owner custody before a window')
        manifest=self.final_manifest
        io.check_owner_manifest(self,manifest,require_published=True)
        labels=[row.get('label') for row in manifest['processes']]
        io.require(len(labels)==len(self.children) and len(set(labels))==len(labels) and
                   set(labels)==set(self.children),'I refuse different finalized process ownership')
        io.require(label in self.children,'I refuse an unknown watched owner')
        snapshots={}
        for process in manifest['processes']:
            name=process['label'];cached=self.children[name]
            io.require(process.get('capture_complete') is True and process.get('setup_error') is None and
                       process.get('io_errors')==[] and process.get('callback_errors')==[] and
                       process.get('forced_actions')==[], 'I refuse incomplete finalized process custody')
            for key in ('pid','argv','cwd','spawn_start_ns','spawn_returned_ns','terminal_ns','returncode',
                        'channels','forced_actions','callback_errors','io_errors','setup_error'):
                io.require(process.get(key)==cached[key],'I refuse rewritten cached process custody')
            io.require(process.get('exit_observation')==self.exit_evidence(cached),
                       'I refuse rewritten cached exit custody')
            if cached['exit_notice_required']:
                evidence=process['exit_observation']
                io.require(evidence['queue_closed'] is True and not evidence['exit_refusals'] and
                           evidence['forced_cleanup'] is False,'I refuse failed finalized exit custody')
            for channel in ('stdout','stderr'):
                state=process['channels'][channel];file=process['files'][channel]
                path=self.directory/(name+'.'+channel)
                count=io.integer(file.get('bytes'),'finalized stream length')
                io.require(state.get('end')=='eof' and state.get('retention_valid') is True and
                           count==state.get('total_bytes')==state.get('retained_bytes') and
                           file.get('path')==str(path),'I refuse inconsistent finalized stream custody')
                # I hash and parse the same immutable bytes, never two reads.
                with path.open('rb') as stream:raw=stream.read(count+1)
                io.require(len(raw)==count and hashlib.sha256(raw).hexdigest()==file.get('sha256'),
                           'I refuse changed finalized stream bytes')
                if name==label:snapshots[channel]=raw
        phase=io.capture.exit_window.phase
        streams={channel:phase.PhaseStream(channel) for channel in ('stdout','stderr')}
        for channel,stream in streams.items():stream.feed(snapshots[channel])
        io.require(streams['stdout'].finish()==[],'I refuse phase markers outside my captured stderr')
        rows=streams['stderr'].finish()
        window=self.build_exit_window(label,rows,observations,child_pid=child_pid)
        storage=self.final_manifest_storage
        return dict(kind='finalized_exit_window_custody_data_only',window=window,phase_rows=rows,
            owner_manifest_storage=storage,owner_manifest_checked=True,published_manifest_checked=True,
            raw_stream_custody_checked=True,native_identity_checked=False,native_notice_source_not_checked=True,
            full_artifact_readback_not_checked=True,raw_stack_checked=False,descriptive_raw_report_valid=False,
            **{name:False for name in phase.FALSE_CLAIMS})

    @property
    def forensic_history(self):
        return copy.deepcopy(self._forensic_history)

    def _owner_evidence(self,restoration_errors):
        return dict(cancellation_signals_deferred=True,
            interrupted=self._pending_signal is not None,first_signal=self._pending_signal,
            first_signal_monotonic_ns=self._pending_stamp,signal_clock_failure=self._signal_clock_failure,
            signal_count=self._pending_count,handler_restoration_errors=restoration_errors,
            initial_dispositions=copy.deepcopy(self._initial_dispositions),initial_mask=list(self._initial_mask),
            finalization_complete=False,
            native_ownership_controls_not_checked=True)

    def _forensic(self,error):
        """I snapshot cached ownership without polling, reaping or trusting file stability."""
        rows=[]
        for label,row in self.children.items():
            record={key:copy.deepcopy(row.get(key)) for key in ('label','pid','argv','cwd','spawn_start_ns',
                'spawn_returned_ns','terminal_ns','returncode','setup_error','channels','forced_actions',
                'callback_errors','io_errors')}
            record['files']={}
            record['exit_observation']=self.exit_evidence(row)
            for channel in row['outputs']:
                path=self.directory/(label+'.'+channel)
                file=dict(path=str(path),errors=[],whole_file_hash_not_claimed=True)
                try:
                    stat=path.stat()
                    file.update(stat_size=stat.st_size,stat_device=stat.st_dev,stat_inode=stat.st_ino)
                except BaseException as failure:file['errors'].append(dict(operation='stat',error=repr(failure)))
                try:
                    with path.open('rb') as stream:prefix=stream.read(65536)
                    file.update(prefix_bytes=len(prefix),prefix_sha256=hashlib.sha256(prefix).hexdigest())
                except BaseException as failure:file['errors'].append(dict(operation='prefix-read',error=repr(failure)))
                record['files'][channel]=file
            rows.append(record)
        manifest=dict(kind='owned_process_capture_forensic_only',clock='CLOCK_MONOTONIC',error=str(error),
            terminal_capture_not_proved=True,processes=rows,acceptance=False,descriptive_raw_report_valid=False,
            controller_owner=self._owner_evidence([]))
        self._forensic_history.append(copy.deepcopy(manifest))
        self._manifest=copy.deepcopy(manifest)
        return manifest

    def capture_forensics(self,reason,*,manifest_path=None):
        """I preserve live/failed-cleanup state without closing or abandoning ownership."""
        self._open()
        manifest=self._forensic(reason)
        if manifest_path is not None:self._publish(manifest_path)
        return copy.deepcopy(manifest)

    def publish_forensics(self,reason,*,manifest_path):
        """I publish failure evidence even after a failed final publication."""
        previous=copy.deepcopy(self._manifest.get('controller_owner')) if self._owner_closed and self._manifest else None
        manifest=self._forensic(reason)
        if previous is not None:
            previous['finalization_complete']=False
            manifest['controller_owner']=previous
            self._manifest=copy.deepcopy(manifest)
        self._publish(manifest_path)
        return copy.deepcopy(manifest)

    def close_terminal_forensics(self,reason,*,manifest_path):
        """I restore a failed owner only after cached reaping and closed pipes.

        I invent no missing reap timestamp. This remains forensic-only and can
        never satisfy finalization_complete or a qualifying capture window.
        """
        self._open()
        for row in self.children.values():
            process=row['process']
            io.require(process is None or process.returncode is not None,
                       'I retain a still-live owner instead of forensic close')
            io.require((process is None or all(state['end'] is not None for state in row['channels'].values())) and
                       all(stream.closed for stream in row['outputs'].values()),
                       'I retain open capture channels instead of forensic close')
        errors=[]
        for row in self.children.values():
            process=row['process']
            if process is not None and process.stdin is not None:
                try:process.stdin.close()
                except BaseException as error:errors.append(repr(error))
            notice=row['exit_notice']
            if notice is not None:
                try:notice.close()
                except BaseException as error:errors.append(repr(error))
        try:self.selector.close()
        except BaseException as error:errors.append(repr(error))
        manifest=self._forensic(reason)
        manifest['forensic_close_errors']=errors
        self._owner_closed=True
        manifest['controller_owner']=self._owner_evidence(self._restore())
        self._manifest=copy.deepcopy(manifest)
        self._publish(manifest_path)
        return copy.deepcopy(manifest)

    def _publish(self,path):
        self._manifest_storage={}
        publication.publish(self._manifest,path,self._manifest_storage)

    def close(self,*,allow_incomplete=False,manifest_path=None):
        self._open()
        if type(allow_incomplete) is not bool:
            raise ValueError("I require an explicit incomplete-capture policy.")
        if not all(self.done(label) for label in self.children):
            self._forensic('I refused finalization with an owned live process or pipe.')
            raise RuntimeError("I refuse finalization with an owned live process or pipe.")
        try:
            manifest=super().close(allow_incomplete=True)
        except BaseException as error:
            # All owners were terminal before entry. Pump may have closed its
            # selector/handles already; this failure is irrecoverable for capture,
            # but never a reason to discard the raw files or cached ownership.
            manifest=self._forensic(repr(error))
            self._owner_closed=True
            manifest['controller_owner']=self._owner_evidence(self._restore())
            self._manifest=copy.deepcopy(manifest)
            if manifest_path is not None:
                try:self._publish(manifest_path)
                except BaseException as storage_error:
                    error.controller_manifest_storage_error=repr(storage_error)
            raise
        # Ordinary cancellation remains deferred until this preliminary record
        # exists. An interrupt after restoring handlers must not erase capture.
        self._manifest=copy.deepcopy(manifest)
        self._manifest['controller_owner']=self._owner_evidence(['I have not completed handler restoration.'])
        self._owner_closed=True
        restoration_errors=self._restore()
        manifest['controller_owner']=self._owner_evidence(restoration_errors)
        for row in manifest['processes']:
            for channel,file in row['files'].items():
                if file['bytes']!=row['channels'][channel]['retained_bytes']:
                    row['capture_complete']=False
                    row['io_errors'].append(dict(operation='file-length-custody',channel=channel,
                        error='I observed a retained file length differing from captured bytes.'))
            query=self.children[row['label']].get('query_packet')
            if query is not None:
                row['query_packet']=copy.deepcopy(query)
                file=row['files']['stdout']
                if (file['bytes'],file['sha256'])!=(query['bytes'],query['sha256']):
                    row['capture_complete']=False
                    row['io_errors'].append(dict(operation='query-custody',error='I observed changed raw query bytes.'))
        manifest['controller_owner']['finalization_complete']=True
        self._manifest=copy.deepcopy(manifest)
        if manifest_path is not None:
            self._publish(manifest_path)
        if not allow_incomplete:
            if self._pending_signal is not None:
                raise ControllerInterrupted(self._pending_signal,manifest=self.final_manifest)
            if restoration_errors or any(not row['capture_complete'] or row['callback_errors'] for row in manifest['processes']):
                raise io.capture.CaptureIncompleteError(self.final_manifest)
        return copy.deepcopy(manifest)


io._OWNER_TYPE=OwnedPump
