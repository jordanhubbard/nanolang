"""I capture one original command; full native admission/review must precede use.

I have no CLI or workflow. My returned packet remains data-only until independent
provider/tool/SDK/native controls and artifact readback qualify the whole observer.
I use my canonical owner's io module and launch no shell or wrapper.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

BASE=Path(__file__).resolve().parent


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,BASE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


ownership=load('product_capture_ownership','controller_owner.py')
io=ownership.io
capture=io.capture
phase=capture.exit_window.phase
identity=io.identity
reports=load('product_capture_report','sample_report.py')
files=load('product_observer_files','observer_file.py')
status=load('product_sample_status','sample_status.py')
sampler_policy=load('product_sampler_policy','sampler_policy.py')
exit_binding=load('product_exit_binding','verify-exit-origin-binding.py')
make_owner=ownership.OwnedPump
read_report=reports.read_product_report
pause=time.sleep
cleanup_clock=lambda:time.clock_gettime_ns(time.CLOCK_MONOTONIC)
SAMPLE_TOOL=Path('/usr/bin/sample')
NS=1_000_000_000
MAX_PHASE_BYTES=8*1024*1024
LABEL='compiler'


class ProductCaptureRefusal(RuntimeError):
    def __init__(self,packet):
        super().__init__('I refuse this original-command observation.')
        self.packet=packet


class Phases:
    def __init__(self,pump):
        self.pump=pump
        self.streams={name:phase.PhaseStream(name) for name in ('stdout','stderr')}
        self.seen=0;self.child_pid=None;self.dispatch_ns=None;self.report_ns=None;self.prefix_ns=None

    def feed(self,channel,raw):
        stream=self.streams[channel]
        phase.require(len(stream.raw)+len(raw)<=MAX_PHASE_BYTES,'I refuse excessive product phase-stream bytes')
        stream.feed(raw)
        if channel!='stderr':return
        for row in stream.rows[self.seen:]:
            index=self.seen;self.seen+=1
            if index>=3:continue  # My complete final phase checker validates the rest.
            phase.require(row.get('phase')==('dispatch-start','report-start','report-returned')[index],
                          'I refuse a missing live phase predecessor')
            phase.require(row.get('clock_ok') is True,'I refuse a failed live phase clock')
            child=phase.integer(row.get('pid'),'live child PID',1)
            moment=phase.stamp(row);value=phase.integer(row.get('value'),'live phase value')
            phase.require(moment<=capture.now_ns(),'I refuse a future live phase stamp')
            phase.require(self.prefix_ns is None or moment>=self.prefix_ns,'I refuse reversed live phase clocks')
            self.prefix_ns=moment
            if index==0:
                phase.require(child not in (self.pump.children[LABEL]['pid'],os.getpid()) and value==10,
                              'I refuse a foreign child or changed original shadow deadline')
                self.child_pid=child;self.dispatch_ns=moment
                self.pump.arm_exit_coverage(LABEL,moment)
            else:
                phase.require(child==self.child_pid and moment>=self.dispatch_ns,'I refuse changed live child identity')
            if index==2:
                phase.require(value==1,'I refuse an unsuccessful report return')
                self.report_ns=moment

    def finish(self,channel):self.streams[channel].finish()

    def require_open(self):
        phase.require(self.report_ns is not None and len(self.streams['stderr'].rows)==3,
                      'I refuse a child already beyond my post-report window')


def image_before(path,expected):
    resolved=os.fsencode(path.resolve(strict=True));realpath_ns=capture.now_ns()
    phase.require(path==path.resolve(strict=True),'I refuse a symlinked original image')
    raw,metadata=files.snapshot(path,len(expected),executable=True);digest=metadata['sha256'];sha_ns=capture.now_ns()
    phase.require(type(expected) is bytes and raw==expected,'I refuse changed original image bytes')
    return dict(clock='CLOCK_MONOTONIC',realpath_before_hex=resolved.hex(),realpath_before_ns=realpath_ns,
                sha256_before=digest,sha256_before_ns=sha_ns),metadata


def image_after(path,guard,row,before):
    guard.update(realpath_after_hex=os.fsencode(path.resolve(strict=True)).hex(),
                 realpath_after_ns=capture.now_ns())
    _,after=files.snapshot(path,before['size'],executable=True)
    guard.update(sha256_after=after['sha256'],sha256_after_ns=capture.now_ns(),
                 original_launch_ns=row['spawn_start_ns'],original_terminal_ns=row['terminal_ns'])
    phase.require(after==before and guard['realpath_before_hex']==guard['realpath_after_hex'] and
                  guard['sha256_before']==guard['sha256_after'],'I refuse changed original image custody')
    return after


def healthy_product(pump):
    row=io.healthy(pump,LABEL,empty_stderr=False)
    phase.require(not row['exit_refusals'] and not row['forced_cleanup'],'I refuse an already-refused original capture')
    return row


def wait_for_report(pump,state,deadline):
    while state.report_ns is None:
        healthy_product(pump)
        phase.require(not pump.done(LABEL),'I refuse an original command without a report-return marker')
        phase.require(capture.now_ns()<deadline,'I refuse an original command beyond300seconds')
        pump.tick(.002)
    state.require_open()


def collect(pump,state,label,helper,image,root,env,deadline):
    healthy_product(pump)
    state.require_open()
    raw,context=io.collect_query(pump,label,helper,parent_pid=pump.children[LABEL]['pid'],
        child_pid=state.child_pid,executable=image,cwd=root,env=env,deadline_ns=deadline,
        watched=[LABEL],allow_stderr=[LABEL])
    identity.validate_query(identity.parse_query(raw),**context)
    state.require_open()
    return raw,context


def finish_owned(pump,parent,packet):
    """I attempt every cleanup and publish failure state even after drain failure."""
    interrupted=[];cleanup_deadlines={}
    packet['cleanup_deadlines_ns']=cleanup_deadlines
    def record(stage,error,label=None):
        key=stage+'_errors';packet[stage+'_error_count']=packet.get(stage+'_error_count',0)+1
        if len(packet.setdefault(key,[]))<16:packet[key].append(dict(label=label,error=repr(error)))
        if not isinstance(error,Exception):interrupted.append(error)
    def publish(reason):
        try:return pump.publish_forensics(reason,manifest_path=Path(packet['forensic_path']))
        except BaseException as error:
            record('publication',error)
            # I keep cached custody and the primary exception even if storage
            # itself fails. The future main must treat an unclosed owner as
            # fatal and retain ownership until its explicit shutdown boundary.
            packet['forensic_publication_failed']=True
            return pump.final_manifest or {}
    def now():
        try:return capture.now_ns()
        except BaseException as error:
            record('clock',error);return cleanup_clock()
    def done(label):
        try:return pump.done(label)
        except BaseException as error:
            record('cleanup',error,label);return False
    def cleanup(label):
        deadline=cleanup_deadlines.get(label)
        try:
            if done(label):return
            if deadline is None:
                deadline=now()+5*NS;cleanup_deadlines[label]=deadline
            if not pump.children[label]['cleanup_decided']:
                pump.cleanup_owned(label,'I finish refused observer ownership.',deadline)
            if done(label):return
        except BaseException as error:record('cleanup',error,label)
        # I keep the same cleanup deadline after the first failure. A reserved
        # leader can be dead without the kernel having delivered its wait status.
        # Group cleanup permits reap; it never makes this capture qualifying.
        try:
            row=pump.children[label]
            if deadline is None:
                deadline=cleanup_clock()+5*NS;cleanup_deadlines[label]=deadline
            if not row['cleanup_decided']:pump.kill_owned(label,'I recover failed observer cleanup.',process_group=True)
            if row['cleanup_decided']:
                with pump.failure_drain():
                    while not done(label):
                        left=deadline-cleanup_clock()
                        if left<=0:break
                        try:pump.tick(min(.002,left/NS))
                        except BaseException as error:
                            record('cleanup',error,label)
                            pause(min(.002,max(0,(deadline-cleanup_clock())/NS)))
                if not done(label):pump.abandon_capture(label,'I retain failed observer cleanup.')
        except BaseException as fallback:record('cleanup',fallback,label)

    try:
        # A stopped sampler must not remain attached while I wait for the
        # original parent. No new helper is launched during this teardown.
        for label in list(pump.children):
            if label!=LABEL:cleanup(label)
        if parent is not None and not done(LABEL):
            origin=phase.integer(parent['spawn_start_ns'],'original command start')
            if parent['spawn_returned_ns'] is None:packet['spawn_return_clock_missing']=True
            deadline=origin+300*NS
            with pump.failure_drain():
                while not done(LABEL):
                    try:
                        if now()>=deadline:break
                        notice=parent['exit_notice']
                        if notice is not None and notice.notice_ns is not None and parent['exit_refusals']:break
                        pump.tick(.002)
                    except BaseException as error:
                        record('drain',error)
                        # A transient clock error may recover. The same POSIX
                        # CLOCK_MONOTONIC fallback only governs refused cleanup.
                        try:
                            left=deadline-now()
                            if left<=0:break
                            pause(min(.002,left/NS))
                        except BaseException as waiting:
                            record('drain',waiting);break
    except BaseException as error:record('drain',error)
    finally:
        for label in list(pump.children):cleanup(label)
    try:
        if all(done(label) for label in pump.children):
            manifest=pump.close(allow_incomplete=True,manifest_path=Path(packet['manifest_path']))
        else:
            try:manifest=pump.close_terminal_forensics('I lack terminal capture clocks.',manifest_path=Path(packet['manifest_path']))
            except BaseException as error:
                record('cleanup',error)
                manifest=publish('I retain unfinished observer ownership.')
    except BaseException as error:
        record('finalization',error)
        manifest=publish('I retain failed observer finalization.')
    packet['owner_remains_unclosed']=not pump._owner_closed
    if packet['owner_remains_unclosed']:packet['full_entry_point_must_not_continue']=True
    if interrupted:
        interrupted[0].product_capture_manifest=copy.deepcopy(manifest)
        raise interrupted[0]
    return manifest


def tool_snapshot(path):
    path=Path(path)
    phase.require(path.is_absolute() and path==path.resolve(strict=True),'I refuse an indirect observer executable')
    _,metadata=files.snapshot(path,256*1024*1024,executable=True)
    return metadata


def start_sample(pump,*,label,target_pid,report,root,environment,deadline_ns,watched,allow_stderr):
    """I share my exact pre-validation launch with positive and negative controls."""
    argv=status.argv_for(target_pid,str(report.path))
    for name in watched:io.healthy(pump,name,empty_stderr=name not in allow_stderr)
    report.require_absent()
    start=capture.now_ns()
    # Spawn is inside my caller's refusal guard, including the owner's
    # post-store cancellation check. I cannot lose a successfully stored child.
    row=pump.spawn(label,argv,cwd=root,env=environment,reap_after_finalizers=True,
        retention_limits=dict(stdout=status.LIMIT,stderr=status.LIMIT))
    deadline=min(start+phase.SAMPLE_NS,deadline_ns)
    return row,start,deadline


def collect_sample(pump,*,label,target_pid,report,root,environment,deadline_ns,watched,allow_stderr):
    """I share this exact collector with the future same-job native control."""
    row,start,deadline=start_sample(pump,label=label,target_pid=target_pid,report=report,root=root,
        environment=environment,deadline_ns=deadline_ns,watched=watched,allow_stderr=allow_stderr)
    try:
        io.wait_for(pump,lambda:pump.done(label),deadline,watched=[*watched,label],
                    allow_stderr=[*allow_stderr,label])
        phase.require(pump.capture_complete(label),'I refuse incomplete sampler capture')
        record=status.record_from_row(row,sample_start_ns=start)
        # I pin its descriptor/metadata now, but defer the potentially large
        # report read/hash until the original parent's 10ms capture has ended.
        report.open_after_sampler()
        return record,row
    except BaseException:
        # I record refusal before any explicit cleanup can make it terminal.
        pump._retain_exit_exception(row,'I refuse failed sampler collection or status validation.')
        raise


def capture_product(*,root,output,expected_image,query_executable,environment):
    """I need admitted provider/tools/same-job native controls from the future main.

    I expose no CLI or workflow. These source/data operations do not perform
    provider restoration or native-control admission, and cannot accept a run.
    """
    root=Path(root).resolve(strict=True);output=Path(output).resolve(strict=True)
    phase.require(type(environment) is dict and all(type(k) is str and type(v) is str for k,v in environment.items()) and
        not any(name.startswith('NANO_SHADOW_') for name in environment),'I refuse inherited original-shadow overrides')
    phase.require(type(expected_image) is bytes and expected_image,'I refuse missing admitted image bytes')
    reports._contract();exit_binding.verify();status.verify_binding()
    reports.macho.image_metadata(expected_image)
    image=root/'bin/nanoc_c';disk,image_identity=image_before(image,expected_image)
    helper=Path(query_executable);query_identity=tool_snapshot(helper);sample_identity=tool_snapshot(SAMPLE_TOOL)
    obj=root/'obj'
    phase.require(not obj.is_symlink() and (not obj.exists() or obj.is_dir()),'I refuse an indirect or non-directory product obj root')
    cache=obj/'module_cache'
    phase.require(not cache.is_symlink() and (not cache.exists() or (cache.is_dir() and not any(cache.iterdir()))),
                  'I refuse an unadmitted nonempty product cache')
    observer=output/'observer';product=output/'product'
    status.argv_for(1,str(observer/'sample.txt'))  # I refuse impossible status paths before any attempt.
    phase.require(not os.path.lexists(observer) and not os.path.lexists(product),'I refuse reused observer or product output')
    observer.mkdir(mode=0o700);product.mkdir(mode=0o700);(product/'tmp').mkdir(mode=0o700)
    cache.mkdir(parents=True,exist_ok=True)
    report=files.ReportFile(observer/'sample.txt',reports.MAX_REPORT);report.require_absent()
    manifest_path=observer/'capture-manifest.json';forensic_path=observer/'capture-forensics.json';packet_path=observer/'product-packet.json'
    phase.require(not os.path.lexists(manifest_path) and not os.path.lexists(forensic_path) and not os.path.lexists(packet_path),'I refuse existing capture manifests or packets')
    env=dict(environment,NANO_SHADOW_PHASE_TRACE='1',NANO_BUILD_CACHE=str(cache),TMPDIR=str(product/'tmp'))
    helper_env={name:environment[name] for name in ('PATH','SDKROOT','DEVELOPER_DIR','SYSTEMROOT','LANG','LC_ALL') if name in environment}
    # I retain only a digest of the complete inherited environment, never secret
    # values. The future main separately admits tool/SDK/helper dependencies.
    env_sha=hashlib.sha256(json.dumps(env,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
    packet=dict(kind='single_original_product_capture_data_only',classification='observation_refused',
        manifest_path=str(manifest_path),forensic_path=str(forensic_path),packet_path=str(packet_path),packet_authority='caller_and_clean_publication_readback_required',command_seconds=300,shadow_seconds=10,
        attempt_count=0,sample_attempt_count=0,sample_report_path=str(report.path),disk_guard=disk,
        preflight=dict(report_design_checked=True,exit_design_checked=True,status_design_checked=True,
            image_metadata_checked=True,empty_cache_checked=True,query_tool=query_identity,sample_tool=sample_identity),
        provider_and_same_job_native_admission_not_checked=True,full_environment_sha256=env_sha,
        descriptive_raw_report_valid=False,**{name:False for name in phase.FALSE_CLAIMS})
    state=None;parent=None;primary=None;report_data=None;window=None;observations=None;sample_record=None;sample_row=None
    # Attempt counters mean authorization consumed, even if deferred cancellation
    # prevents Popen. I never retry after authorizing either one-shot operation.
    packet['attempt_count_semantics']='authorization_consumed_before_spawn'
    pump=make_owner(observer/'capture')
    try:
        phase.require(type(pump) is ownership.OwnedPump,'I require my concrete standalone owner')
        state=Phases(pump)
        argv=[str(image),str(root/'tests/selfhost_shadow_emitter.nano'),'-o',str(product/'emitter')]
        packet.update(argv=argv,cwd=str(root),environment={name:env.get(name) for name in
            ('CC','PATH','SDKROOT','DEVELOPER_DIR','NANO_SHADOW_PHASE_TRACE','NANO_BUILD_CACHE','TMPDIR')})
        packet['attempt_count']=1
        parent=pump.spawn(LABEL,argv,cwd=root,env=env,observe_exit=True,
            retention_limits=dict(stdout=MAX_PHASE_BYTES,stderr=MAX_PHASE_BYTES),
            callbacks={name:(lambda raw,name=name:state.feed(name,raw)) for name in state.streams},
            end_callbacks={name:(lambda name=name:state.finish(name)) for name in state.streams})
        packet['parent_pid']=parent['pid']
        wait_for_report(pump,state,parent['spawn_start_ns']+300*NS)
        live_cutoff=phase.live_admission(state.dispatch_ns,state.report_ns,capture.now_ns())
        pre,pre_context=collect(pump,state,'pre-query',helper,image,root,helper_env,state.report_ns+phase.REACTION_NS)
        phase.live_admission(state.dispatch_ns,state.report_ns,capture.now_ns());healthy_product(pump);state.require_open()
        packet['sample_attempt_count']=1
        sample_record,sample_row=collect_sample(pump,label='sample',target_pid=state.child_pid,report=report,root=root,
            environment=helper_env,deadline_ns=min(state.report_ns+phase.ADMISSION_NS-phase.POST_NS,live_cutoff-phase.POST_NS-1),
            watched=[LABEL],allow_stderr=[LABEL])
        retained_sample_policy=sampler_policy.capture(sample_row)
        packet.update(sampler_status=sample_record,sample_argv=sample_record['argv'],
            sampler_row_policy=retained_sample_policy)
        phase.require(pump.children['sample'] is sample_row and
            retained_sample_policy['pid']==sample_record['sampler_pid'] and
            retained_sample_policy['label']==sample_record['label'],
            'I refuse changed product sampler row identity')
        sample_start=sample_record['sample_start_ns'];sample_end=sample_record['sampler_reap_observation_ns']
        state.require_open()
        post,post_context=collect(pump,state,'post-query',helper,image,root,helper_env,
            min(sample_end+phase.POST_NS,state.report_ns+phase.ADMISSION_NS,live_cutoff-1))
        identity.validate_pair(identity.parse_query(pre),identity.parse_query(post),pre_context=pre_context,
            post_context=post_context,sample_start_ns=sample_start,sample_end_ns=sample_end)
        observations=dict(pre_start_ns=pre_context['outer_start_ns'],pre_end_ns=pre_context['outer_end_ns'],
            sample_start_ns=sample_start,sample_end_ns=sample_end,post_start_ns=post_context['outer_start_ns'],
            post_end_ns=post_context['outer_end_ns'])
        packet.update(child_pid=state.child_pid,pre_context=pre_context,post_context=post_context,observations=observations)
        phase.require(pump.wait_until(LABEL,parent['spawn_start_ns']+300*NS),'I refuse incomplete original command capture')
        image_after(image,disk,parent,image_identity);packet['disk_guard']=disk
        phase.require(tool_snapshot(helper)==query_identity and tool_snapshot(SAMPLE_TOOL)==sample_identity,
                      'I refuse changed observer tool custody')
        raw=report.read()
        report_data=read_report(raw,expected_image,pre_packet=pre,post_packet=post,
            pre_context=pre_context,post_context=post_context,sample_start_ns=sample_start,
            sample_end_ns=sample_end,disk_guard=disk)
    except BaseException as error:
        primary=error;packet['error']=repr(error)
    try:
        parent=pump.children.get(LABEL,parent)
        manifest=finish_owned(pump,parent,packet)
        packet['owner_finalization']=manifest.get('controller_owner')
        if primary is None:
            phase.require(not any(packet.get(name+'_error_count',0) for name in ('clock','cleanup','drain','finalization','publication')),
                          'I refuse recorded teardown or finalization errors')
            report.verify_after_finalization()
            phase.require(pump.children['sample'] is sample_row and
                packet['sampler_row_policy']['pid']==sample_record['sampler_pid'] and
                packet['sampler_row_policy']['label']==sample_record['label'],
                'I refuse changed finalized product sampler row identity')
            sampler_policy.verify_unchanged(packet['sampler_row_policy'],sample_row)
            window=pump.finalized_exit_window(LABEL,observations,child_pid=state.child_pid)
            status.validate(sample_record,window=window['window'])
            # I rebind the status bytes/counts to this same finalized owner.
            retained=next(row for row in manifest['processes'] if row['label']=='sample')
            for name,pipe in sample_record['pipes'].items():
                phase.require(retained['files'][name]['sha256']==pipe['sha256'] and
                              retained['files'][name]['bytes']==pipe['retained_bytes'],
                              'I refuse changed finalized sampler status custody')
            packet.update(classification='product_capture_data_valid',finalized_window=window,report_data=report_data)
    except BaseException as error:
        packet['finalization_error']=repr(error)
        if primary is None or not isinstance(error,Exception):primary=error
        packet['forensic_manifest']=pump.final_manifest
    finally:
        try:report.close()
        except BaseException as error:
            packet['report_close_error']=repr(error)
            if primary is None or not isinstance(error,Exception):primary=error
        packet['report_custody']=report.evidence()
    # close(allow_incomplete=True) deliberately returns even after a deferred
    # stop. I preserve that cancellation over an earlier ordinary refusal.
    if pump._pending_signal is not None:
        primary=ownership.ControllerInterrupted(pump._pending_signal,manifest=pump.final_manifest)
        packet['deferred_cancellation']=dict(signal=pump._pending_signal,prior_error=packet.get('error'))
    if parent is not None:
        packet.update(parent_returncode=parent['returncode'],parent_reap_observation_ns=parent['terminal_ns'],
            parent_forced_cleanup=parent['forced_cleanup'])
    if not pump._owner_closed:
        primary=ownership.UnclosedOwnership(pump,primary)
        packet['owner_remains_unclosed']=True;packet['full_entry_point_must_not_continue']=True
    if primary is not None:packet['classification']='observation_refused'
    storage={}
    try:
        ownership.publication.publish(packet,packet_path,storage,limit=64*1024*1024)
        ownership.publication.readback(packet,packet_path,storage,limit=64*1024*1024)
    except BaseException as error:
        packet['classification']='observation_refused';packet['packet_publication_error']=repr(error)
        packet['packet_file_authoritative']=False
        if primary is None or (not isinstance(error,Exception) and isinstance(primary,Exception)):primary=error
        if primary is not error:primary.packet_publication_secondary_error=repr(error)
    # My owner has restored default signals once closed. A new process-ending
    # signal can interrupt publication. The standalone main must refuse a
    # missing/partial packet; it cannot infer completion from the manifest.
    if primary is not None:
        primary.product_packet_storage=copy.deepcopy(storage)
        primary.product_capture_manifest=pump.final_manifest
        if not isinstance(primary,Exception):
            primary.product_capture_packet=copy.deepcopy(packet)
            if isinstance(primary,ownership.UnclosedOwnership):raise primary from primary.primary
            raise primary
        refused=ProductCaptureRefusal(packet);refused.product_packet_storage=copy.deepcopy(storage)
        refused.product_capture_manifest=pump.final_manifest
        raise refused from primary
    return packet
