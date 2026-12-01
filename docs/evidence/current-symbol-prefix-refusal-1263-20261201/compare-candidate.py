from pathlib import Path
import json,hashlib,shutil,difflib,subprocess,shlex,time,os,signal,datetime
q=Path(__file__).resolve().parent;w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and time.time()+200<datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
original=(w/'src/nanoisa/nvm2c.c').read_text();old='if (key.kind == NVM2C_VK_VALUE || key.kind == NVM2C_VK_UNK) {';replacement='{ /* I isolate this checked key use from later producer widening. */';assert original.count(old)==1
shutil.copy2(q/'candidate/nvm2c.c',q/'candidate/nvm2c-two-operands.c');shutil.copy2(q/'candidate.patch',q/'candidate-two-operands.patch');candidate=original.replace(old,replacement,1);assert candidate.replace(replacement,old,1)==original;(q/'candidate/nvm2c.c').write_text(candidate);(q/'candidate-key-only.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),candidate.splitlines(True),fromfile='a/src/nanoisa/nvm2c.c',tofile='b/src/nanoisa/nvm2c.c')))
cc,flags,inputs,ldflags=json.loads((q/'make-link.json').read_text());flags=shlex.split(flags);f=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-call-record-origin-1298-20261201/fresh-normal');objects=[]
for p in shlex.split(inputs):
 if p=='obj/nanoisa/file_cli.o':objects.append(q/'file_cli.o')
 elif p=='obj/nanoisa/nvm2c.o':objects.append(q/'candidate/nvm2c.o')
 else:objects.append(f/p)
commands=[];env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(q)}
def run(label,argv,limit):
 started=time.monotonic();p=subprocess.Popen(list(map(str,argv)),cwd=w,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timeout=False
 try:out,err=p.communicate(timeout=limit)
 except subprocess.TimeoutExpired:
  timeout=True;os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate(timeout=5)
 (q/(label+'.stdout')).write_bytes(out);(q/(label+'.stderr')).write_bytes(err);row={'label':label,'argv':list(map(str,argv)),'exit_code':p.returncode,'timeout':timeout,'seconds':time.monotonic()-started,'limit':limit};commands.append(row);(q/'candidate-commands.json').write_text(json.dumps(commands,indent=2)+'\n');return p.returncode
assert run('candidate-compile',['/usr/bin/cc',*flags,'-Isrc/nanoisa','-Imodules/nanoisa','-c',q/'candidate/nvm2c.c','-o',q/'candidate/nvm2c.o'],60)==0
assert run('candidate-link',['/usr/bin/cc',*flags,'-o',q/'candidate/nvm2c',q/'nvm2c_main.o',*objects,*shlex.split(ldflags)],60)==0
output=q/'candidate-output.c';assert not output.exists();sentinel=b'/* I preserve this prior output if translation refuses. */\n';output.write_bytes(sentinel)
code=run('candidate-translation',[q/'candidate/nvm2c',q/'c-producer.nvm','-o',output],60)
assert (w/'src/nanoisa/nvm2c.c').read_text()==original
assert all(sha(w/n)==h for n,h in json.loads((q/'sources.json').read_text()).items())
assert all(sha(Path(p))==h for p,h in json.loads((q/'link-inputs-before.json').read_text()).items())
(q/'candidate-result.json').write_text(json.dumps({'source':'1a1a03fd7c414ed6cc14e01560a94170d8b3bec5','original_source_sha256':hashlib.sha256(original.encode()).hexdigest(),'candidate_source_sha256':sha(q/'candidate/nvm2c.c'),'candidate_binary_sha256':sha(q/'candidate/nvm2c'),'key_only_inverse_equal':True,'exit_code':code,'prior_output_preserved':output.read_bytes()==sentinel,'output_bytes':output.stat().st_size,'output_sha256':sha(output),'original_module_unchanged':sha(q/'c-producer.nvm')=='a094d39de11b0351b5cfe8e416abb41550e8f9e8d8520ab5c5b795c52e436ae8','original_source_link_guards_equal':True,'qualification':False,'native_output_compiled':False,'native_output_executed':False,'candidate_integrated':False,'runtime_guard_safety_established':False},indent=2)+'\n');print((q/'candidate-result.json').read_text());print((q/'candidate-translation.stderr').read_text()[-1000:])
