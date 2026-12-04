"""I check finalized owner custody over real pipes and modeled processes/queues."""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

BASE=Path(__file__).resolve().parent


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,BASE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


w=load('finalized_window_pipe_models','check_watched_pump.py')
owner=load('finalized_window_actual_owner','controller_owner.py')
results=[]


def equal(actual,expected):
    if actual!=expected:raise RuntimeError((actual,expected))


def check(name,action,message=None):
    try:action()
    except (ValueError,RuntimeError) as error:
        if message is None or message not in str(error):raise
    else:
        if message is not None:raise RuntimeError('I missed custody refusal: '+name)
    results.append(dict(name=name,passed=True))


@contextlib.contextmanager
def captured(*,stdout_phase=False,bad_phase=False,late_custody=False,publish=True,auxiliary=None):
    previous=w.p;w.p=owner.io.capture
    try:
        with w.model(pump_type=owner.OwnedPump) as m:
            row=w.spawn(m);child=60000;rows,legacy=w.phases.fixture()
            if auxiliary is not None:
                helper=m.pump.spawn('helper',['not-executed'],cwd=m.root,env={})
                helper['process'].write('stdout',b'helper\n')
                if auxiliary=='forced':m.pump.kill_owned('helper','modeled auxiliary cleanup')
                else:helper['process'].finish()
                if auxiliary=='io':helper['io_errors'].append(dict(channel='stdout',operation='modeled',error='injected'))
            for phase in rows:phase['pid']=row['pid'] if phase['phase']=='supervisor-status' else child
            rows[-1].update(child_pid=child,wait_result=child)
            body=b''.join(json.dumps({k:v for k,v in phase.items() if k!='_stream'},
                                    separators=(',',':')).encode()+b'\n' for phase in rows)
            if bad_phase:body=b'glued '+body
            m.clock.value=100*w.NS;m.pump.arm_exit_coverage('parent',100*w.NS)
            for moment in range(100*w.NS,110_020_000_001,5_000_000):
                m.clock.value=moment
                if moment==110_005_000_000:
                    row['process'].write('stderr',body)
                    row['process'].write('stdout',body if stdout_phase else b'ok\n')
                    row['process'].finish(1)
                if moment==110_010_000_000:w.emit(m,row)
                m.pump.tick(0)
                if m.pump.done('parent'):break
            observations={key:legacy[key] for key in ('pre_start_ns','pre_end_ns','sample_start_ns',
                'sample_end_ns','post_start_ns','post_end_ns')}
            check('owner binding requires close before window',lambda:m.pump.finalized_exit_window(
                'parent',observations,child_pid=child),'finalized owner custody before a window')
            if late_custody:
                with (m.pump.directory/'parent.stdout').open('ab') as stream:stream.write(b'late')
            path=Path(m.root)/'manifest.json'
            manifest=m.pump.close(allow_incomplete=late_custody or auxiliary=='io',manifest_path=path if publish else None)
            m.finalized=True
            yield m,row,child,observations,manifest,path
    finally:w.p=previous


def main():
    with captured() as (m,row,child,observations,manifest,path):
        def bind():return m.pump.finalized_exit_window('parent',observations,child_pid=child)
        result=bind()
        equal(result['kind'],'finalized_exit_window_custody_data_only')
        equal(result['phase_rows'][-1]['pid'],row['pid'])
        equal(result['window']['parent_pid'],row['pid'])
        equal(result['owner_manifest_storage']['sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
        for field in ('native_identity_checked','descriptive_raw_report_valid','original_gate_passed',
                      'adopted','release_accepted'):equal(result[field],False)
        equal(result['owner_manifest_checked'],True);equal(result['raw_stream_custody_checked'],True)
        check('window derives phases and custody from the same published owner',bind)
        original=path.read_bytes();path.write_bytes(original+b' ')
        check('published manifest append refuses',bind,'changed published owner custody')
        path.write_bytes(original)
        parked=path.with_name('manifest-parked.json');copy_path=path.with_name('manifest-copy.json')
        path.rename(parked);copy_path.write_bytes(original);path.symlink_to(copy_path)
        check('published manifest symlink refuses',bind,'nonregular or unavailable published owner custody')
        path.unlink();parked.rename(path)
        path.rename(parked);os.mkfifo(path)
        check('published manifest FIFO refuses without waiting for a writer',bind,'different published owner file identity')
        path.unlink();parked.rename(path)
        path.rename(parked);path.write_bytes(original)
        check('same published bytes at a different inode refuse',bind,'different published owner file identity')
        path.unlink();parked.rename(path)
        for field,value,message in [('published',False,'unpublished owner custody'),
            ('sha256','0'*64,'inconsistent published owner custody'),
            ('bytes',True,'inconsistent published owner custody'),
            ('error','injected failure','failed owner custody'),
            ('temporary_cleanup_error','injected failure','failed owner custody')]:
            with patch.dict(m.pump._manifest_storage,{field:value}):
                check('owner storage '+field+' refuses',bind,message)
        for field,value in [('interrupted',True),('signal_clock_failure',True),
                            ('finalization_complete',False),('handler_restoration_errors',['injected'])]:
            with patch.dict(m.pump._manifest['controller_owner'],{field:value}):
                check('owner finalization '+field+' refuses',bind,'failed owner custody')
        for channel in ('stdout','stderr'):
            stream=m.pump.directory/('parent.'+channel);raw=stream.read_bytes()
            stream.write_bytes(b'X'+raw[1:])
            check(channel+' same-size byte replacement refuses',bind,'changed finalized stream bytes')
            stream.write_bytes(raw+b'X')
            check(channel+' appended bytes refuse',bind,'changed finalized stream bytes')
            stream.write_bytes(raw)
        with patch.dict(row,spawn_start_ns=row['spawn_start_ns']+1):
            check('cached launch stamp rewrite refuses',bind,'rewritten cached process custody')
        with patch.object(row['exit_notice'],'notice_ns',row['exit_notice'].notice_ns+1):
            check('cached native notice rewrite refuses',bind,'rewritten cached exit custody')
        with patch.object(row['exit_notice'],'closed',False):
            check('cached queue close rewrite refuses',bind,'rewritten cached exit custody')
        with patch.dict(m.pump._manifest['processes'][0],capture_complete=False):
            # The immutable published payload also prevents rebinding even if
            # the cached manifest object is changed after close.
            check('in-memory finalized manifest rewrite refuses',bind,'inconsistent published owner custody')
        check('wrong independently supplied child PID refuses',lambda:m.pump.finalized_exit_window(
            'parent',observations,child_pid=child+1),'foreign child phase')
        check('unknown watched label refuses',lambda:m.pump.finalized_exit_window(
            'missing',observations,child_pid=child),'unknown watched owner')
        with patch.dict(m.pump.children,extra={}):
            check('manifest and live owner label-set mismatch refuses',bind,'different finalized process ownership')
        class PretendedOwner:
            @property
            def final_manifest(self):return manifest
        check('duck-typed owner cannot claim actual final custody',lambda:owner.io.check_owner_manifest(
            PretendedOwner(),manifest,require_published=True),'foreign standalone owner')
        check('custody remains valid after restoring modeled tamper',bind)
    with captured(publish=False) as (m,row,child,observations,manifest,path):
        check('unpublished complete owner is insufficient',lambda:m.pump.finalized_exit_window(
            'parent',observations,child_pid=child),'unpublished owner custody')
    with captured(stdout_phase=True) as (m,row,child,observations,manifest,path):
        check('real captured stdout phase markers refuse',lambda:m.pump.finalized_exit_window(
            'parent',observations,child_pid=child),'phase on stdout')
    with captured(bad_phase=True) as (m,row,child,observations,manifest,path):
        check('actual glued stderr marker refuses despite valid file custody',lambda:m.pump.finalized_exit_window(
            'parent',observations,child_pid=child),'malformed or glued phase text')
    with captured(late_custody=True) as (m,row,child,observations,manifest,path):
        equal(manifest['processes'][0]['capture_complete'],False)
        check('late file-length failure cannot be repaired by a pre-close window',lambda:m.pump.finalized_exit_window(
            'parent',observations,child_pid=child),'incomplete finalized process custody')
    for auxiliary in ('clean','forced','io','changed'):
        with captured(auxiliary=auxiliary) as (m,row,child,observations,manifest,path):
            if auxiliary=='changed':(m.pump.directory/'helper.stdout').write_bytes(b'BROKEN\n')
            check('whole-owner auxiliary '+auxiliary,lambda:m.pump.finalized_exit_window(
                'parent',observations,child_pid=child),None if auxiliary=='clean' else
                'changed finalized stream bytes' if auxiliary=='changed' else 'incomplete finalized process custody')
    print(json.dumps(dict(kind='finalized_exit_window_real_pipe_modeled_owner_controls',passed=len(results),
        native_execution=False,descriptive_raw_report_valid=False,controls=results),indent=2))


if __name__=='__main__':main()
