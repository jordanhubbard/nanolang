"""I replay status records and real pipes with modeled Popen/signals; I run no native helper."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

BASE=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

s=load('status_data','sample_status.py')
t=load('pump_data_controls','check_process_pump.py');p=t.p
results=[]


def check(name,fn,error=False):
    try:fn()
    except (s.StatusRefusal,ValueError,RuntimeError):
        if not error:raise
    else:
        if error:raise RuntimeError('I missed refusal: '+name)
    results.append(dict(name=name,passed=True))


def equal(a,b):
    if a!=b:raise RuntimeError(repr(a)+' != '+repr(b))


def fixture(path='/observer/sample[1].txt'):
    argv=s.argv_for(123,path);raw=s.expected_stderr(argv)
    def pipe(body):return dict(eof=True,first_read_zero_ns=120,eof_processing_complete_ns=130,
        total_bytes=len(body),retained_bytes=len(body),raw_hex=body.hex(),sha256=s.sha(body))
    return dict(kind='owned_sampler_status_v1',clock='CLOCK_MONOTONIC',label='sample',sampler_pid=456,target_pid=123,
        argv=argv,sample_start_ns=100,sampler_reap_observation_ns=200,normal_exit=True,returncode=0,
        forced_cleanup=False,pipes=dict(stdout=pipe(b''),stderr=pipe(raw)),expected_stderr_sha256=s.sha(raw))


def altered(raw):
    row=fixture();r=row['pipes']['stderr'];r.update(total_bytes=len(raw),retained_bytes=len(raw),raw_hex=raw.hex(),sha256=s.sha(raw));return row


def main():
    check('actual reviewed design bytes and invocation bind',s.verify_binding)
    good=fixture();check('strict singular whole-byte record accepts as data',lambda:s.validate(good))
    window=dict(sample_start_ns=100,sample_end_ns=200,post_start_ns=200,reap_observation_ns=300)
    check('separate original-parent reap and sampler end',lambda:s.validate(good,window=window))
    raw=bytes.fromhex(good['pipes']['stderr']['raw_hex'])
    for name,body in {
        'plural':raw.replace(b'1 second ',b'1 seconds '),'wrong interval':raw.replace(b'10 milliseconds',b'11 milliseconds'),
        'wrong duration':raw.replace(b'1 second',b'8 seconds'),'wrong first PID':raw.replace(b'process 123 for',b'process 1234 for'),
        'wrong third PID':raw.replace(b'process 123 written',b'process 12 written'),
        'suffixed path':raw.replace(b'.txt\n',b'.txt.more\n'),'regex-special path literal':raw.replace(b'sample[1]',b'sample1'),
        'CRLF':raw.replace(b'\n',b'\r\n'),'no final LF':raw[:-1],'partial':raw[:50],
        'prefix':b'warning\n'+raw,'suffix':raw+b'warning\n','missing line':b'\n'.join(raw.split(b'\n')[1:]),
        'reordered':b'\n'.join(reversed(raw.rstrip(b'\n').split(b'\n')))+b'\n','empty':b'',
        '8192 nonmatch':b'x'*8192,'8193 overflow':b'x'*8193}.items():
        check(name+' refuses',lambda body=body:s.validate(altered(body)),True)
    for key,value in [('sampler_pid',123),('target_pid',True),('returncode',True),('returncode',1),('returncode',-9),
        ('normal_exit',False),('forced_cleanup',True),('sample_start_ns',True),('clock','CLOCK_REALTIME'),
        ('kind','other'),('expected_stderr_sha256','0'*64),('label','../sample')]:
        row=copy.deepcopy(good);row[key]=value
        check('record '+key+'='+repr(value)+' refuses',lambda row=row:s.validate(row),True)
    for field in sorted(s.FIELDS):
        row=copy.deepcopy(good);del row[field]
        check('missing record '+field,lambda row=row:s.validate(row),True)
    row=copy.deepcopy(good);row['extra']=0;check('extra record field',lambda:s.validate(row),True)
    for field in sorted(s.PIPE_FIELDS):
        row=copy.deepcopy(good);del row['pipes']['stderr'][field]
        check('missing pipe '+field,lambda row=row:s.validate(row),True)
    for key,value in [('eof',False),('first_read_zero_ns',100),('first_read_zero_ns',99),('first_read_zero_ns',True),
        ('eof_processing_complete_ns',119),('eof_processing_complete_ns',201),('retained_bytes',True),
        ('retained_bytes',1),('total_bytes',8193),('sha256','0'*64),('raw_hex',raw.hex().upper())]:
        row=copy.deepcopy(good);row['pipes']['stderr'][key]=value
        check('pipe '+key+'='+repr(value)[:40],lambda row=row:s.validate(row),True)
    row=copy.deepcopy(good);r=row['pipes']['stdout'];r.update(total_bytes=1,retained_bytes=1,raw_hex='78',sha256=s.sha(b'x'))
    check('any stdout refuses',lambda:s.validate(row),True)
    row=copy.deepcopy(good);row['sampler_reap_observation_ns']=100+s.SAMPLE_NS
    check('inclusive1800ms end accepts',lambda:s.validate(row))
    row=copy.deepcopy(row);row['sampler_reap_observation_ns']+=1
    check('1800ms plus1ns refuses',lambda:s.validate(row),True)
    for field,value in [('sample_start_ns',101),('sample_end_ns',201),('post_start_ns',199),('reap_observation_ns',200),
                        ('sample_end_ns',True)]:
        w=dict(window);w[field]=value
        check('window '+field+' mismatch',lambda w=w:s.validate(good,window=w),True)
    for path in ('relative','/bad\npath','/bad\rpath','/bad\0path','/'+'x'*8192):
        check('invalid report path '+repr(path)[:40],lambda path=path:s.argv_for(123,path),True)
    for pid in (True,0,-1,'123'):
        check('invalid target '+repr(pid),lambda pid=pid:s.argv_for(pid,'/sample'),True)
    for target in ('0123','+123','123x'):
        argv=list(good['argv']);argv[1]=target
        check('noncanonical argv PID '+target,lambda argv=argv:s.expected_stderr(argv),True)
    # Binding corruption is checked on retained copies, without changing the source contract.
    with tempfile.TemporaryDirectory(prefix='status-binding-') as root:
        dest=Path(root);binding=json.loads((BASE/'sample-status-contract-binding.json').read_bytes())
        names=['sample-status-contract-binding.json',*binding['files']]
        for name in names:(dest/name).write_bytes((BASE/name).read_bytes())
        for name in names:
            original=(dest/name).read_bytes();(dest/name).write_bytes(original+b' ')
            check('binding drift '+name,lambda:s.verify_binding(dest),True);(dest/name).write_bytes(original)
    # No real Popen or real PID signal is used; os.pipe/select/read/write are real.
    with patch.object(p.subprocess,'Popen',t.SimulatedPopen),patch.object(p,'get_process_group',lambda pid:pid),\
         patch.object(p,'signal_group',lambda pid,sig:t.SimulatedPopen.instances[pid].kill()),\
         patch.object(p,'signal_pid',lambda pid,sig:t.SimulatedPopen.instances[pid].kill()),\
         tempfile.TemporaryDirectory(prefix='status-pipes-') as root:
        root=Path(root)
        for count in (8192,8193,12289):
            pump=p.Pump(root/('limit-'+str(count)))
            row=pump.spawn('sample',['modeled'],cwd=root,env={},reap_after_finalizers=True,
                retention_limits=dict(stdout=8192,stderr=8192))
            proc=row['process'];left=count
            while left:
                chunk=b'x'*min(4096,left);proc.write('stderr',chunk);pump.tick(0);left-=len(chunk)
            proc.finish()
            for _ in range(3):pump.tick(0)
            state=row['channels']['stderr']
            check(str(count)+' keeps bounded prefix/count',lambda:equal(
                (state['total_bytes'],state['retained_bytes'],len(row['buffers']['stderr']),
                 (pump.directory/'sample.stderr').stat().st_size),(count,min(count,8192),min(count,8192),min(count,8192))))
            check(str(count)+' overflow sticky',lambda:equal(state['limit_exceeded'],count>8192))
            if count>8192:
                check(str(count)+' overflow adapter refuses retained row',lambda:s.record_from_row(row,sample_start_ns=row['spawn_start_ns']),True)
                check(str(count)+' refuses premature ordinary reap',lambda:equal((proc.poll_calls,row['terminal_ns']),(0,None)))
                pump.kill_owned('sample','modeled overflow cleanup',process_group=True);pump.tick(0)
                check(str(count)+' forced capture refuses',lambda:equal(pump.capture_complete('sample'),False))
            else:
                check('8192 successful finalizers precede ordinary reap',lambda:equal(
                    (proc.poll_calls,row['returncode'],all(v['eof_processing_complete_ns']<=row['terminal_ns'] for v in row['channels'].values())),(1,0,True)))
            pump.close(allow_incomplete=True)
        # I exercise the actual Pump-row -> exact status-record adapter.
        for size in (None,8192):
            path='/sample.txt' if size is None else '/'+'x'*(8192-len(s.expected_stderr(s.argv_for(123,'/'))))
            argv=s.argv_for(123,path);body=s.expected_stderr(argv)
            if size is not None:equal(len(body),8192)
            pump=p.Pump(root/('record-'+str(size)));row=pump.spawn('sample',argv,cwd=root,env={},
                reap_after_finalizers=True,retention_limits=dict(stdout=8192,stderr=8192))
            for offset in range(0,len(body),4096):
                row['process'].write('stderr',body[offset:offset+4096]);pump.tick(0)
            row['process'].finish();pump.tick(0)
            record=s.record_from_row(row,sample_start_ns=row['spawn_start_ns'])
            check('actual row matching status accepts '+str(size),lambda:s.validate(record))
            def clone():
                return copy.deepcopy({k:v for k,v in row.items() if k not in ('process','outputs','callbacks','end_callbacks')})
            if size is None:
                check('adapter bool start refuses',lambda:s.record_from_row(row,sample_start_ns=True),True)
                check('adapter post-spawn start refuses',lambda:s.record_from_row(row,sample_start_ns=row['spawn_start_ns']+1),True)
                for field,value in [('reap_after_finalizers',False),('setup_error','failed'),('io_errors',[{}]),
                    ('callback_errors',[{}]),('exit_refusals',[{}]),('forced_actions',[{}]),('cleanup_decided',True),
                    ('forced_cleanup',True),('returncode',-9),('spawn_returned_ns',None),('argv',[]),('argv',['sample','bad'])]:
                    bad=clone();bad[field]=value
                    check('adapter guard '+field,lambda bad=bad:s.record_from_row(bad,sample_start_ns=row['spawn_start_ns']),True)
                for field,value in [('end','capture_abandoned'),('retention_valid',False),('limit_exceeded',True),
                    ('retention_limit',None),('retention_limit',8191)]:
                    bad=clone();bad['channels']['stderr'][field]=value
                    check('adapter channel guard '+field+str(value),lambda bad=bad:s.record_from_row(bad,sample_start_ns=row['spawn_start_ns']),True)
                bad=clone();del bad['channels']['stderr']['retention_limit']
                check('adapter missing retention limit',lambda:s.record_from_row(bad,sample_start_ns=row['spawn_start_ns']),True)
                bad=clone();bad['buffers']['stderr']=bytearray()
                check('adapter shorter buffer than retained count',lambda:s.record_from_row(bad,sample_start_ns=row['spawn_start_ns']),True)
                bad=clone();del bad['channels']['stderr']
                check('adapter missing channel',lambda:s.record_from_row(bad,sample_start_ns=row['spawn_start_ns']),True)
                check('sampler nongroup kill refuses before signal',lambda:pump.kill_owned('sample','no signal'),False)
            else:
                check('8193 expected status refuses before spawn',lambda:s.argv_for(123,path+'x'),True)
            pump.close()
        # I reject a failed tick even if later bytes and EOF would be valid.
        pump=p.Pump(root/'failed-tick');row=pump.spawn('sample',s.argv_for(123,'/sample'),cwd=root,env={},
            reap_after_finalizers=True,retention_limits=dict(stdout=8192,stderr=8192))
        check('sampler live nongroup kill refuses',lambda:pump.kill_owned('sample','invalid nongroup'),True)
        with patch.object(pump.selector,'select',side_effect=OSError('modeled select failure')):
            try:pump.tick(0)
            except OSError:pass
            else:raise RuntimeError('I missed select failure')
        row['process'].write('stderr',s.expected_stderr(row['argv']));row['process'].finish();pump.tick(0)
        check('failed tick makes sampler refusal sticky',lambda:equal((bool(row['exit_refusals']),row['process'].poll_calls),(True,0)))
        check('failed tick row refuses record',lambda:s.record_from_row(row,sample_start_ns=row['spawn_start_ns']),True)
        pump.kill_owned('sample','modeled select cleanup',process_group=True);pump.tick(0);pump.close(allow_incomplete=True)
        pump=p.Pump(root/'default-policy');row=pump.spawn('ordinary',['modeled'],cwd=root,env={},
            end_callbacks={'stdout':lambda:(_ for _ in ()).throw(RuntimeError('modeled callback failure'))})
        row['process'].finish();pump.tick(0)
        check('default helper keeps original reap and unbounded disk policy',lambda:equal(
            (row['process'].poll_calls,row['reap_after_finalizers'],[c['retention_limit'] for c in row['channels'].values()]),
            (1,False,[None,None])))
        pump.close(allow_incomplete=True)
        pump=p.Pump(root/'failed-finalizer')
        def broken():raise RuntimeError('modeled finalizer failure')
        row=pump.spawn('sample',['modeled'],cwd=root,env={},reap_after_finalizers=True,end_callbacks={'stdout':broken})
        row['process'].finish()
        for _ in range(3):pump.tick(0)
        check('failed EOF finalizer withholds ordinary reap',lambda:equal(row['process'].poll_calls,0))
        pump.kill_owned('sample','modeled failed finalizer cleanup',process_group=True);pump.tick(0)
        check('cleanup reap remains refused',lambda:equal((row['returncode'],pump.capture_complete('sample')),(0,False)))
        pump.close(allow_incomplete=True)
        pump=p.Pump(root/'held-pipe');row=pump.spawn('sample',['modeled'],cwd=root,env={},reap_after_finalizers=True)
        proc=row['process'];proc.exit_status=0;proc.eof('stdout')
        for _ in range(3):pump.tick(0)
        check('one EOF with descendant-held second writer withholds poll',lambda:equal(proc.poll_calls,0))
        proc.eof('stderr');pump.tick(0)
        check('both successful finalizers permit first returning poll',lambda:equal(proc.poll_calls,1));pump.close()
    print(json.dumps(dict(kind='sampler_status_source_data_controls',count=len(results),controls=results,
        native_execution=False,native_spelling_verified=False,original_gate_passed=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
