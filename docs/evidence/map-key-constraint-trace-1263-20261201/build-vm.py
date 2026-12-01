from pathlib import Path
import json,shlex,subprocess,time,os,signal,hashlib
q=Path(__file__).resolve().parent;r=q.parent/'current-symbol-prefix-refusal-1263-20261201';f=q.parent/'fresh-call-record-origin-1298-20261201/fresh-normal';w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');cc,flags,inputs,ldflags=json.loads((q/'vm-link.json').read_text());flags=shlex.split(flags);objects=[];missing=[];rows=[];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for item in shlex.split(inputs):
 path=f/item
 if item=='obj/nanoisa/file_cli.o':path=r/'file_cli.o'
 elif not path.is_file():
  assert item in ['obj/nanovm/vmd_protocol.o','obj/nanovm/vmd_client.o','obj/nanovm/main.o'],item
  path=q/('vm-'+Path(item).name);missing.append(('src/'+item[4:-2]+'.c',path))
 objects.append(path)
source_inputs=json.loads((r/'sources.json').read_text());assert all(sha(w/n)==h for n,h in source_inputs.items())
before={str(p):sha(p) for p in objects if p.is_file()};(q/'vm-inputs-before.json').write_text(json.dumps(before,indent=2)+'\n')
def run(label,argv):
 t=time.monotonic();p=subprocess.Popen(list(map(str,argv)),cwd=w,env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(q)},stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
 try:out,err=p.communicate(timeout=60)
 except subprocess.TimeoutExpired:
  os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate(timeout=5)
 (q/(label+'.stdout')).write_bytes(out);(q/(label+'.stderr')).write_bytes(err);rows.append({'label':label,'argv':list(map(str,argv)),'exit_code':p.returncode,'seconds':time.monotonic()-t,'limit':60});(q/'vm-build-commands.json').write_text(json.dumps(rows,indent=2)+'\n');assert p.returncode==0,(label,err.decode()[-1500:])
for source,dest in missing:run('compile-'+dest.stem,['/usr/bin/cc',*flags,'-c',source,'-o',dest])
run('link-vm',['/usr/bin/cc',*flags,'-o',q/'nano_vm',*objects,*shlex.split(ldflags)])
assert all(sha(Path(n))==h for n,h in before.items()) and all(sha(w/n)==h for n,h in source_inputs.items());(q/'vm-build-result.json').write_text(json.dumps({'source':'1a1a03fd7c414ed6cc14e01560a94170d8b3bec5','image_sha256':sha(q/'nano_vm'),'input_guard_equal':True,'retained_inputs':len(before),'new_entry_objects':len(missing),'qualification':False,'cold_build':False},indent=2)+'\n');print('Current-source incremental VM linked')
