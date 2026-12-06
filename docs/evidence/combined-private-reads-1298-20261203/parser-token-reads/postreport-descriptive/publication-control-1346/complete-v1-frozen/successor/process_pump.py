"""I capture owned children; even a clean capture grants no acceptance.

I retain a leader's PID until both pipes reach clean EOF or the owner explicitly
decides group cleanup. I never use Popen.poll in kill_owned: it could reap the
leader before descendant-held pipes are closed. SIGCHLD must remain default;
this standalone controller is the only reaper of its Popen objects.

For my watched original parent I also require an independent exit notice and
successful finalizers before ordinary reap. I preserve pre-dispatch history;
my qualified slice can conservatively refuse if its first notice's actual
predecessor is outside that slice. My builder supplies data, not final custody:
the full controller must bind the same finalized OwnedPump manifest.

Files use unbuffered contiguous-prefix writes. I promise no power-loss durability
inside a timing window. Final artifact custody is the controller's obligation.
In-memory prefixes are bounded; callback-owned memory is outside this class.
"""
import copy
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time

# I expose syscall seams for side-effect-free ownership/failure controls.
read_pipe, set_nonblocking = os.read, os.set_blocking
get_process_group, signal_group, signal_pid = os.getpgid, os.killpg, os.kill


def sibling(name,filename):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(filename))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


notice_module=sibling('pump_native_exit_notice','exit_notice.py')
exit_window=sibling('pump_exit_window','exit_window.py')
make_exit_notice=notice_module.ExitNotice


def now_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class SpawnSetupError(RuntimeError):
    def __init__(self, label, row):
        super().__init__("I retain ownership after child setup failed: " + label)
        self.label, self.row = label, row


class CaptureIncompleteError(RuntimeError):
    def __init__(self, manifest):
        super().__init__("I refuse incomplete or erroneous capture as a clean result.")
        self.manifest = manifest


class ExitCaptureRefusal(RuntimeError):
    def __init__(self,label,row):
        super().__init__('I refuse my watched capture: '+label)
        self.label,self.row=label,row


class Pump:
    def __init__(self, directory, memory_limit=4*1024*1024):
        if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
            raise RuntimeError("I require default SIGCHLD and exclusive child reaping.")
        # I clear any inherited SA_NOCLDWAIT flags, not just Python's cached
        # disposition. This controller owns the child-reaping policy.
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        if type(memory_limit) is not int or memory_limit <= 0:
            raise ValueError("I require a positive in-memory prefix limit.")
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=False)
        self.selector = selectors.DefaultSelector()
        self.children, self.ticks, self.memory_limit = {}, [], memory_limit

    @staticmethod
    def _error(row, channel, operation, error):
        row["io_errors"].append(dict(channel=channel, operation=operation,
                                      error=repr(error), monotonic_ns=now_ns()))

    def spawn(self, label, argv, *, cwd, env, stdin_pipe=False,
              callbacks=None, end_callbacks=None, start_new_session=True, observe_exit=False,retention_limits=None,reap_after_finalizers=False):
        if not (type(label) is str and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", label)
                and label not in self.children):
            raise ValueError("I refuse an unsafe or repeated child label.")
        if not (type(argv) in (list, tuple) and argv and
                all(type(arg) is str and arg and "\0" not in arg for arg in argv)):
            raise ValueError("I require an explicit nonempty argv without a shell.")
        if any(type(value) is not bool for value in (stdin_pipe,start_new_session,observe_exit,reap_after_finalizers)):
            raise ValueError("I require explicit boolean ownership options.")
        if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
            raise RuntimeError("I refuse changed SIGCHLD ownership.")
        if retention_limits is not None and type(retention_limits) is not dict:
            raise ValueError('I refuse invalid capture retention limits.')
        limits={} if retention_limits is None else dict(retention_limits)
        if (set(limits)-{'stdout','stderr'} or
                any(type(value) is not int or value<=0 for value in limits.values())):
            raise ValueError('I refuse invalid capture retention limits.')
        row = dict(label=label, process=None, pid=None, argv=list(argv), cwd=str(cwd),
            spawn_start_ns=now_ns(), spawn_returned_ns=None, owned_session=start_new_session,
            terminal_ns=None, returncode=None, setup_error=None, cleanup_decided=False,
            callbacks=dict(callbacks or {}), end_callbacks=dict(end_callbacks or {}),
            callback_errors=[], callback_brackets=[], io_errors=[], forced_actions=[],
            buffers={"stdout":bytearray(),"stderr":bytearray()}, outputs={}, channels={},
            stdout_eof_ns=None, stderr_eof_ns=None)
        row.update(exit_notice_required=observe_exit,exit_notice=None,exit_refusals=[],
                   exit_iterations=[],exit_wait_policy=[],forced_cleanup=False,
                   exit_coverage_start_ns=None,exit_coverage_index=None,
                   reap_after_finalizers=reap_after_finalizers)
        # I reserve the label and row before files, launch or registration.
        self.children[label] = row
        try:
            for channel in ("stdout", "stderr"):
                row["channels"][channel] = dict(registered=False, nonblocking=False, end=None,
                    end_ns=None, retention_valid=True, retained_bytes=0, total_bytes=0, memory_truncated=False,
                    first_read_zero_ns=None,eof_processing_complete_ns=None,
                    retention_limit=limits.get(channel),limit_exceeded=False)
                row["outputs"][channel] = (self.directory/(label+"."+channel)).open("xb", buffering=0)
            row["process"] = subprocess.Popen(argv, cwd=cwd, env=env, close_fds=True,
                start_new_session=start_new_session, stdin=subprocess.PIPE if stdin_pipe else None,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            row["pid"] = row["process"].pid
            row["spawn_returned_ns"] = now_ns()
            if observe_exit:
                # I store both owners before a registration syscall or tick.
                row['exit_notice']=make_exit_notice(row['process'])
                row['exit_notice'].register()
            for channel in ("stdout", "stderr"):
                stream = getattr(row["process"], channel)
                set_nonblocking(stream.fileno(), False)
                row["channels"][channel]["nonblocking"] = True
                self.selector.register(stream, selectors.EVENT_READ, (label, channel))
                row["channels"][channel]["registered"] = True
        except BaseException as error:
            row["setup_error"] = repr(error)
            if row["process"] is None:
                for output in row["outputs"].values():
                    try: output.close()
                    except OSError as close_error: self._error(row, None, "launch-output-close", close_error)
            # A successfully nonblocking but unregistered pipe is drained by
            # tick's fallback. A blocking pipe is never read speculatively.
            raise SpawnSetupError(label, row) from error
        return row

    def _callback(self, row, channel, chunk, eof=False):
        callbacks = row["end_callbacks"] if eof else row["callbacks"]
        callback = callbacks.get(channel)
        if callback is None:
            return
        before = now_ns()
        try:
            callback() if eof else callback(chunk)
        except BaseException as error:
            row["callback_errors"].append(dict(channel=channel, eof=eof, error=repr(error)))
            row["callbacks"].pop(channel, None)
            if not isinstance(error,Exception):raise
        finally:
            row["callback_brackets"].append(dict(channel=channel, eof=eof, before_ns=before, after_ns=now_ns()))
            if eof: row["end_callbacks"].pop(channel, None)

    def _close_channel(self, row, channel, end):
        state = row["channels"][channel]
        if state["end"] is not None:
            return
        stream = getattr(row["process"], channel)
        try: self.selector.unregister(stream)
        except KeyError: pass
        except (OSError, ValueError) as error: self._error(row, channel, "unregister", error)
        state["registered"] = False
        try: stream.close()
        except OSError as error: self._error(row, channel, "stream-close", error)
        try: row["outputs"][channel].close()
        except OSError as error:
            state["retention_valid"] = False
            self._error(row, channel, "output-close", error)
        state["end"], state["end_ns"] = end, now_ns()
        if end == "eof":
            row[channel+"_eof_ns"] = state["end_ns"]
            self._callback(row, channel, None, eof=True)
            if (state['first_read_zero_ns'] is not None and state['retention_valid'] and
                    state['retained_bytes']==state['total_bytes'] and
                    not any(error.get('channel')==channel for error in row['io_errors']+row['callback_errors'])):
                state['eof_processing_complete_ns']=now_ns()

    def _drain(self, row, channel):
        state = row["channels"][channel]
        if state["end"] is not None or not state["nonblocking"]:
            return
        stream = getattr(row["process"], channel)
        try: chunk = read_pipe(stream.fileno(), 65536)
        except (BlockingIOError, InterruptedError): return
        except OSError as error:
            self._error(row, channel, "read", error)
            self._close_channel(row, channel, "read_failed")
            return
        if not chunk:
            state['first_read_zero_ns']=now_ns()
            self._close_channel(row, channel, "eof")
            return
        state["total_bytes"] += len(chunk)
        limit=state['retention_limit']
        memory_limit=self.memory_limit if limit is None else min(limit,self.memory_limit)
        room = memory_limit-len(row["buffers"][channel])
        row["buffers"][channel].extend(chunk[:room])
        state["memory_truncated"] |= len(chunk)>room
        retained_chunk=chunk if limit is None else chunk[:max(0,limit-state['retained_bytes'])]
        if state["retention_valid"]:
            try:
                wrote = row["outputs"][channel].write(retained_chunk) if retained_chunk else 0
                if type(wrote) is not int or not 0 <= wrote <= len(retained_chunk):
                    raise OSError("I received an invalid retention write count.")
                state["retained_bytes"] += wrote
                if wrote != len(retained_chunk): raise OSError("I could not retain the full output chunk.")
            except OSError as error:
                state["retention_valid"] = False
                try: state["retained_bytes"] = os.fstat(row["outputs"][channel].fileno()).st_size
                except OSError: pass
                self._error(row, channel, "retain", error)
        if limit is not None and state['total_bytes']>limit and not state['limit_exceeded']:
            state['limit_exceeded']=True;state['retention_valid']=False
            self._error(row,channel,'retention-limit',RuntimeError('I refuse capture bytes beyond the retained prefix limit.'))
        # I never write later chunks after a retention failure: disk remains
        # a contiguous prefix. Drain/callback processing still continues.
        self._callback(row, channel, chunk)

    def _observe_exit(self, row):
        process = row["process"]
        if process is None or row["terminal_ns"] is not None:
            return
        states = row["channels"].values()
        closed = all(state["end"] is not None for state in states)
        clean_eof = all(state["end"] == "eof" for state in row["channels"].values())
        if row['reap_after_finalizers'] and not row['cleanup_decided']:
            if (row['forced_cleanup'] or row['exit_refusals'] or
                    not all(s['eof_processing_complete_ns'] is not None for s in row['channels'].values())):
                return
        if row['exit_notice_required'] and not row['cleanup_decided']:
            notice=row['exit_notice']
            if (notice is None or notice.refused or notice.notice_ns is None or row['exit_refusals'] or
                    not all(s['eof_processing_complete_ns'] is not None for s in row['channels'].values())):
                return
        if closed and (clean_eof or row["cleanup_decided"]):
            code = process.poll()
            if code is not None:
                # This is an observation upper bound, never an exit instant.
                row["terminal_ns"], row["returncode"] = now_ns(), code
                if row['exit_notice_required'] and row['terminal_ns']>row['spawn_start_ns']+300_000_000_000:
                    return self._refuse_exit(row,'I observed reap beyond my original300second bound.')

    def _refuse_exit(self,row,message):
        first=not row['exit_refusals']
        if not any(error['message']==message for error in row['exit_refusals']):
            record=dict(message=message,monotonic_ns=None)
            row['exit_refusals'].append(record)
            try:record['monotonic_ns']=now_ns()
            except BaseException as error:
                record['clock_error']=repr(error)
                raise
        return ExitCaptureRefusal(row['label'],row) if first else None

    def _retain_exit_exception(self,row,message):
        """I retain refusal without replacing an exception already in flight."""
        first=not row['exit_refusals']
        try:self._refuse_exit(row,message)
        except BaseException as retention_error:
            # I also cover a retention interruption before _refuse_exit appended.
            # Arbitrary repeated asynchronous exceptions remain outside my owner
            # contract. Ordinary owner cancellation is deferred, not raised here.
            if not row['exit_refusals']:
                row['exit_refusals'].append(dict(message=message,monotonic_ns=None,
                    retention_error=repr(retention_error)))
            # If an earlier refusal exists, this later message can be lost.
            # I preserve irreversible refusal and the primary exception.
        return ExitCaptureRefusal(row['label'],row) if first else None

    def _exit_budget(self,row,moment):
        if row['forced_cleanup'] or row['exit_refusals'] or row['terminal_ns'] is not None:return None
        notice=row['exit_notice']
        try:
            if row['setup_error'] or row['io_errors'] or row['callback_errors']:
                raise RuntimeError('I refuse watched setup, I/O or callback failures.')
            absolute=row['spawn_start_ns']+300_000_000_000
            deadline=absolute if notice is None or notice.notice_ns is None else min(absolute,notice.notice_ns+2_000_000_000)
            for state in row['channels'].values():
                for key in ('first_read_zero_ns','eof_processing_complete_ns'):
                    if state[key] is not None and state[key]>deadline:
                        raise RuntimeError('I refuse actual EOF or processing beyond my capture deadline.')
            exit_window.require_active_budget(moment,row['spawn_start_ns'],
                None if notice is None else notice.notice_ns,
                stdout_complete=row['channels']['stdout']['eof_processing_complete_ns'] is not None,
                stderr_complete=row['channels']['stderr']['eof_processing_complete_ns'] is not None)
        except (RuntimeError,exit_window.Refusal) as error:return self._refuse_exit(row,str(error))
        return None

    def arm_exit_coverage(self,label,dispatch_ns):
        """I retain earlier records but qualify coverage from the actual phase."""
        row=self.children[label]
        if (not row['exit_notice_required'] or row['exit_coverage_start_ns'] is not None or
                type(dispatch_ns) is not int or dispatch_ns<row['spawn_start_ns']):
            raise ValueError('I refuse repeated or invalid dispatch coverage admission.')
        row['exit_coverage_start_ns']=dispatch_ns
        entries=row['exit_iterations']
        index=next((i for i,entry in enumerate(entries) if entry['end_ns']>=dispatch_ns),len(entries))
        if index==len(entries) or entries[index]['start_ns']>dispatch_ns:index=max(0,index-1)
        row['exit_coverage_index']=index
        entries=row['exit_iterations'][row['exit_coverage_index']:]
        for index,entry in enumerate(entries):
            previous=entries[index-1] if index else None
            if self._long_exit_iteration(entry,previous):
                self._refuse_exit(row,'I refuse a retained dispatch coverage gap beyond10ms.')
                raise ExitCaptureRefusal(label,row)

    @staticmethod
    def _long_exit_iteration(entry,previous):
        poll=entry['poll']
        return (poll is None or type(poll.get('after_ns')) is not int or
            entry['end_ns']-entry['start_ns']>10_000_000 or
            (previous is not None and (previous['poll'] is None or
             type(previous['poll'].get('after_ns')) is not int or
             entry['start_ns']-previous['end_ns']>10_000_000 or
             poll['after_ns']-previous['poll']['after_ns']>10_000_000)))

    @staticmethod
    def exit_evidence(row):
        notice=row['exit_notice']
        result={key:copy.deepcopy(row[key]) for key in ('exit_notice_required','exit_refusals',
            'exit_iterations','exit_wait_policy','forced_cleanup','exit_coverage_start_ns','exit_coverage_index')}
        result.update(exit_origin_kind='unavailable',exit_notice_ns=None,registration=None,
                      last_prior_poll_ns=None,polls=[],errors=[],queue_closed=None,
                      wait_policy_kind='controller_requested_timeout_attestation')
        if notice is not None:
            result.update(exit_origin_kind='owned_parent_native_exit_notice' if notice.notice_ns is not None else 'unavailable',
                exit_notice_ns=notice.notice_ns,last_prior_poll_ns=notice.last_prior_poll_ns,
                registration=copy.deepcopy(notice.registration),polls=copy.deepcopy(notice.polls),
                errors=copy.deepcopy(notice.errors),queue_closed=notice.closed)
        return result

    def build_exit_window(self,label,phase_rows,observations,*,child_pid):
        """I derive capture facts from ownership; external input supplies helper brackets only."""
        row=self.children[label]
        names='pre_start_ns pre_end_ns sample_start_ns sample_end_ns post_start_ns post_end_ns'
        exit_window.shape(observations,names,'helper observation')
        if not row['exit_notice_required'] or not self.capture_complete(label):
            raise ExitCaptureRefusal(label,row)
        phases=exit_window.phase.phase_chain(phase_rows,row['pid'],child_pid)
        if row['exit_coverage_start_ns']!=exit_window.phase.stamp(phases['dispatch-start']):
            raise ValueError('I refuse coverage differing from my actual dispatch phase.')
        policies=row['exit_wait_policy'];iterations=row['exit_iterations']
        if len(policies)!=len(iterations):
            raise ValueError('I refuse incomplete controller wait-policy attestation.')
        for policy in policies[row['exit_coverage_index']:]:
            if (type(policy) is not dict or set(policy)!={'selector_timeout_seconds','notice_poll_timeout_seconds'} or
                    type(policy['selector_timeout_seconds']) not in (int,float) or
                    not 0<=policy['selector_timeout_seconds']<=.002 or
                    type(policy['notice_poll_timeout_seconds']) not in (int,float) or
                    policy['notice_poll_timeout_seconds']!=0):
                raise ValueError('I refuse unsafe controller wait-policy attestation.')
        notice=row['exit_notice']
        window=dict(schema_version=2,clock='CLOCK_MONOTONIC',parent_pid=row['pid'],
            child_pid=child_pid,command_start_ns=row['spawn_start_ns'],
            command_spawn_returned_ns=row['spawn_returned_ns'],**copy.deepcopy(observations),
            exit_origin_kind='owned_parent_native_exit_notice',exit_notice_ns=notice.notice_ns,
            registration=copy.deepcopy(notice.registration),
            iterations=copy.deepcopy(row['exit_iterations'][row['exit_coverage_index']:]),pipes={},
            reap_observation_ns=row['terminal_ns'],last_prior_poll_ns=notice.last_prior_poll_ns,
            capture_complete=True,forced_cleanup=False)
        for channel,state in row['channels'].items():
            window['pipes'][channel]=dict(kind='anonymous_pipe',eof=state['end']=='eof',
                first_read_zero_ns=state['first_read_zero_ns'],
                eof_processing_complete_ns=state['eof_processing_complete_ns'],
                total_bytes=state['total_bytes'],retained_bytes=state['retained_bytes'],
                callback_ok=not any(error['channel']==channel for error in row['callback_errors']),
                retention_ok=state['retention_valid'])
        exit_window.validate_window(phase_rows,window)
        return window

    def tick(self, timeout=0.002):
        try:return self._tick(timeout)
        except BaseException as error:
            # I preserve failure even when a caller later resumes draining.
            # I never convert cancellation or another exception into success.
            # Invalid timeout arguments also deliberately refuse active capture.
            # I deliberately refuse every active watched row for a failed tick;
            # my full controller watches only its original compiler parent.
            for row in self.children.values():
                if (row['exit_notice_required'] or row['reap_after_finalizers']) and row['process'] is not None and row['terminal_ns'] is None:
                    self._retain_exit_exception(row,'I retain a failed capture tick: '+repr(error))
            raise

    def _tick(self, timeout):
        if not (type(timeout) in (int,float) and 0 <= timeout <= 0.002):
            raise ValueError("I refuse a drain poll beyond two milliseconds.")
        start=now_ns();self.ticks.append(start);pending=None;watched=[];initial_refused={}
        for row in self.children.values():
            if row['exit_notice_required'] and row['process'] is not None and row['terminal_ns'] is None:
                watched.append((row,None))
                initial_refused[row['label']]=bool(row['exit_refusals'])
                error=self._exit_budget(row,start)
                pending=pending or error
                if error:timeout=0
                elif not row['exit_refusals'] and not row['forced_cleanup']:
                    notice=row['exit_notice']
                    deadline=exit_window.capture_deadline(row['spawn_start_ns'],None if notice is None else notice.notice_ns)
                    complete=all(s['eof_processing_complete_ns'] is not None for s in row['channels'].values())
                    # Completed pipes await reap under the absolute bound.
                    if complete:deadline=row['spawn_start_ns']+300_000_000_000
                    timeout=min(timeout,max(0,(deadline-start)/1_000_000_000))
        ready = {(key.data[0],key.data[1]) for key,_ in self.selector.select(timeout)}
        for label,row in self.children.items():
            if row["process"] is None: continue
            for channel,state in row["channels"].items():
                if (label,channel) in ready or (state["nonblocking"] and not state["registered"]):
                    self._drain(row,channel)
        for index,(row,_) in enumerate(watched):
            notice=row['exit_notice'];poll=None
            if notice is not None and not notice.refused and not row['forced_cleanup']:
                count=len(notice.polls)
                try:poll=notice.poll()
                except BaseException as error:
                    if len(notice.polls)>count:poll=notice.polls[-1]
                    refusal=self._retain_exit_exception(row,repr(error));pending=pending or refusal
                    if not isinstance(error,Exception):raise
            watched[index]=(row,poll)
            error=self._exit_budget(row,now_ns());pending=pending or error
        for row in self.children.values():
            error=self._observe_exit(row);pending=pending or error
        end=now_ns();self.ticks.append(end)
        for row,poll in watched:
            iteration=dict(start_ns=start,end_ns=end,poll=poll)
            previous=row['exit_iterations'][-1] if row['exit_iterations'] else None
            row['exit_iterations'].append(iteration)
            row['exit_wait_policy'].append(dict(selector_timeout_seconds=timeout,notice_poll_timeout_seconds=0))
            if poll is None:
                error=self._refuse_exit(row,'I lack an eligible native poll for my drain iteration.')
                pending=pending or error
            elif row['exit_coverage_start_ns'] is not None and self._long_exit_iteration(iteration,
                    previous if len(row['exit_iterations'])-1>row['exit_coverage_index'] else None):
                error=self._refuse_exit(row,'I refuse a drain iteration, gap or poll spacing beyond10ms.')
                pending=pending or error
            if row['exit_refusals'] and not initial_refused[row['label']]:
                pending=pending or ExitCaptureRefusal(row['label'],row)
        if pending is not None:raise pending

    def done(self,label):
        row=self.children[label]
        if row["process"] is None: return row["setup_error"] is not None
        return row["terminal_ns"] is not None and all(s["end"] is not None for s in row["channels"].values())

    def capture_complete(self,label):
        row=self.children[label]
        if row['reap_after_finalizers'] and (row['forced_cleanup'] or row['exit_refusals'] or
                row['terminal_ns'] is None or not all(s['eof_processing_complete_ns'] is not None
                    for s in row['channels'].values())):
            return False
        if row['exit_notice_required']:
            notice=row['exit_notice']
            if (row['forced_cleanup'] or row['exit_refusals'] or notice is None or notice.refused or
                    notice.notice_ns is None or row['terminal_ns'] is None or
                    not all(s['eof_processing_complete_ns'] is not None for s in row['channels'].values())):
                return False
        return row["setup_error"] is None and not row["io_errors"] and all(
            s["end"]=="eof" and s["retention_valid"] and s["total_bytes"]==s["retained_bytes"]
            for s in row["channels"].values())

    def wait_until(self,label,deadline_ns):
        if type(deadline_ns) is not int: raise ValueError("I require a CLOCK_MONOTONIC deadline.")
        while not self.done(label):
            left=deadline_ns-now_ns()
            if left<=0: return False
            self.tick(min(.002,left/1_000_000_000))
        return True

    def kill_owned(self,label,reason,*,process_group=False):
        row=self.children[label];process=row["process"]
        if process is None or process.returncode is not None: return False
        if (row['exit_notice_required'] or row['reap_after_finalizers']) and process_group is not True:
            raise ValueError('I require explicit owned-group cleanup for my watched parent or sampler.')
        if signal.getsignal(signal.SIGCHLD)!=signal.SIG_DFL:
            raise RuntimeError("I refuse changed child-reaping ownership.")
        action=dict(reason=str(reason),group=process_group,monotonic_ns=now_ns(),call_completed=False)
        row["forced_actions"].append(action)
        row['forced_cleanup']=True
        if row['exit_notice_required']:
            self._refuse_exit(row,'I refuse forced capture cleanup as a qualifying observation.')
        try:
            if process_group:
                if not row["owned_session"]: raise RuntimeError("I refuse an unowned process group.")
                try: group=get_process_group(process.pid)
                except ProcessLookupError as error:
                    if error.errno!=errno.ESRCH: raise
                    # An unreaped PID cannot be reused to create a new group.
                    # start_new_session made this reserved PID its original pgid.
                    group=process.pid
                    action["reserved_leader_lookup_absent"]=True
                if group!=process.pid: raise RuntimeError("I refuse a changed owned process group.")
                try: signal_group(process.pid,signal.SIGKILL)
                except ProcessLookupError as error:
                    if error.errno!=errno.ESRCH: raise
                    action["reserved_group_absent"]=True
                row["cleanup_decided"]=True
            else:
                signal_pid(process.pid,signal.SIGKILL)
            action["call_completed"]=True
        except BaseException as error:
            action["error"]=repr(error);raise
        return True

    def abandon_capture(self,label,reason):
        """I explicitly end failed capture after a group-cleanup decision."""
        row=self.children[label]
        if row["process"] is None: return
        if not row["cleanup_decided"]:
            raise RuntimeError("I require an explicit group-cleanup decision before abandoning capture.")
        self._error(row,None,"capture-abandoned",RuntimeError(str(reason)))
        for channel in row["channels"]: self._close_channel(row,channel,"capture_abandoned")
        self._observe_exit(row)

    def close(self,*,allow_incomplete=False,manifest_path=None):
        if not all(self.done(label) for label in self.children):
            raise RuntimeError("I refuse to abandon an owned process or undrained pipe.")
        for row in self.children.values():
            process=row["process"]
            if process is not None:
                for channel in ("stdout","stderr"):
                    stream=getattr(process,channel)
                    if not stream.closed:
                        try: stream.close()
                        except OSError as error: self._error(row,channel,"final-stream-close",error)
            for channel,output in row["outputs"].items():
                if not output.closed:
                    try: output.close()
                    except OSError as error: self._error(row,channel,"final-output-close",error)
            if process is not None and process.stdin is not None:
                try: process.stdin.close()
                except OSError as error: self._error(row,None,"stdin-close",error)
            notice=row['exit_notice']
            if notice is not None:
                try:notice.close()
                except BaseException as error:
                    self._retain_exit_exception(row,repr(error))
                    if not isinstance(error,Exception):raise
        self.selector.close()
        rows=[]
        for label,row in self.children.items():
            result={k:copy.deepcopy(row[k]) for k in ("label","pid","argv","cwd","spawn_start_ns",
                "spawn_returned_ns","terminal_ns","returncode","setup_error","channels","forced_actions",
                "callback_errors","callback_brackets","io_errors")}
            result["capture_complete"]=self.capture_complete(label)
            result['exit_observation']=self.exit_evidence(row)
            result["files"]={}
            for channel in row["outputs"]:
                path=self.directory/(label+"."+channel)
                with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
                result["files"][channel]=dict(path=str(path),bytes=path.stat().st_size,sha256=digest)
            rows.append(result)
        manifest=dict(kind="owned_process_capture_only",clock="CLOCK_MONOTONIC",processes=rows,
                      ticks=list(self.ticks),memory_prefix_limit=self.memory_limit,
                      callback_memory_bounded_by_pump=False,descriptive_only=True,acceptance=False)
        if manifest_path is not None:
            with Path(manifest_path).open('x') as output: output.write(json.dumps(manifest,indent=2)+'\n')
        if not allow_incomplete and any(not row["capture_complete"] or row["callback_errors"] for row in rows):
            raise CaptureIncompleteError(manifest)
        return manifest
