from pathlib import Path
import os,sys,json,subprocess,time,signal,hashlib,datetime,shutil
q=Path(__file__).parent;mode=sys.argv[1];assert mode in ['normal','san'];root=q/mode/'source';w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');out=q/mode/'actual-public-target';out.mkdir();test='tests/test_eval_fresh_record_returns.c';assert not (root/test).exists();shutil.copyfile(w/test,root/test);assert (root/'src/eval.c').read_bytes()==(w/'src/eval.c').read_bytes();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
worker=json.loads((q/'neighbor-worker.json').read_text());assert worker['lease']['current'] and datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp()>time.time()+150
argv=['make','-f',str(w/'Makefile.gnu'),'-j2','CC=/usr/bin/cc','test-eval-fresh-record-returns'];env=dict(PATH='/usr/bin:/bin',HOME='/home/jkh',USER='jkh',LOGNAME='jkh',LANG='C.UTF-8',TMPDIR=str(q/mode/'tmp'))
if mode=='san':
 settings=json.loads((q/'san/profile.json').read_text());argv+=['CFLAGS='+settings['CFLAGS'],'LDFLAGS='+settings['LDFLAGS']];env['ASAN_OPTIONS']=settings['ASAN_OPTIONS']
start=time.monotonic();timeout=False
with (out/'stdout').open('wb') as stdout,(out/'stderr').open('wb') as stderr:
 child=subprocess.Popen(argv,cwd=root,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
 try:child.wait(timeout=120)
 except subprocess.TimeoutExpired:timeout=True;os.killpg(child.pid,signal.SIGKILL);child.wait()
record={'argv':argv,'exit_code':child.returncode,'timeout':timeout,'seconds':time.monotonic()-start,'test_source_sha256':sha(root/test),'public_makefile_sha256':sha(w/'Makefile.gnu'),'eval_source_sha256':sha(root/'src/eval.c'),'ASAN_OPTIONS':env.get('ASAN_OPTIONS'),'qualification':False};(out/'result.json').write_text(json.dumps(record,indent=2)+'\n');print(mode,json.dumps(record));assert child.returncode==0 and not timeout
image=root/'obj/test_eval_fresh_record_returns';data=image.read_bytes();assert data[:6]==b'\x7fELF\x02\x01' and int.from_bytes(data[18:20],'little')==183;assert (b'__asan_init' in data)==(mode=='san') and (b'__ubsan_handle_' in data)==(mode=='san');(out/'image.json').write_text(json.dumps({'sha256':sha(image),'bytes':len(data),'asan':mode=='san','ubsan':mode=='san','ELF64_ARM64':True},indent=2)+'\n')
