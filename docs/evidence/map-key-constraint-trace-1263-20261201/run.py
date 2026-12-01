from pathlib import Path
import json,subprocess,hashlib,shlex,datetime,time,signal,os
q=Path(__file__).resolve().parent;r=q.parent/'current-symbol-prefix-refusal-1263-20261201';w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');f=q.parent/'fresh-call-record-origin-1298-20261201/fresh-normal';worker=json.loads((q/'worker.json').read_text());assert worker['lease']['current'] and time.time()+300<datetime.datetime.fromisoformat(worker['expires'].replace('Z','+00:00')).timestamp();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cc,flags,inputs,ldflags=json.loads((r/'make-link.json').read_text());flags=shlex.split(flags);objects=[]
for n in shlex.split(inputs):
 if n=='obj/nanoisa/nvm2c.o':objects.append(q/'nvm2c.o')
 elif n=='obj/nanoisa/nvm2c_shape.o':objects.append(q/'nvm2c_shape.o')
 elif n=='obj/nanoisa/file_cli.o':objects.append(r/'file_cli.o')
 else:objects.append(f/n)
paths={w/n for n in json.loads((r/'sources.json').read_text())};paths.update(Path(n) for n in json.loads((r/'link-inputs-before.json').read_text()));paths.update([q/'nvm2c.c',q/'nvm2c_shape.c',r/'nvm2c_main.o',r/'file_cli.o',r/'c-producer.nvm',Path('/usr/bin/cc').resolve()]);before={str(p):sha(p) for p in sorted(paths)};(q/'inputs-before.json').write_text(json.dumps(before,indent=2)+'\n');rows=[]
def run(label,argv):
 started=time.monotonic();p=subprocess.Popen(list(map(str,argv)),cwd=w,env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','LC_ALL':'C','TMPDIR':str(q)},stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timeout=False
 try:out,err=p.communicate(timeout=60)
 except subprocess.TimeoutExpired:
  timeout=True;os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate(timeout=5)
 (q/(label+'.stdout')).write_bytes(out);(q/(label+'.stderr')).write_bytes(err);row={'label':label,'argv':list(map(str,argv)),'exit_code':p.returncode,'timeout':timeout,'seconds':time.monotonic()-started,'limit':60};rows.append(row);(q/'commands.json').write_text(json.dumps(rows,indent=2)+'\n');return p.returncode
try:
 for stem in ['nvm2c','nvm2c_shape']:
  assert run('compile-'+stem,['/usr/bin/cc',*flags,'-Isrc/nanoisa','-Imodules/nanoisa','-c',q/(stem+'.c'),'-o',q/(stem+'.o')])==0
 assert run('link',['/usr/bin/cc',*flags,'-o',q/'nvm2c',r/'nvm2c_main.o',*objects,*shlex.split(ldflags)])==0
 output=q/'previous.c';assert not output.exists();output.write_text('I preserve this output.\n');prior=sha(output)
 code=run('observe',[q/'nvm2c',r/'c-producer.nvm','-o',output]);assert code==1 and sha(output)==prior
 text=(q/'observe.stderr').read_text();assert 'string to optional at nodes 791584/732546' in text and 'overflow=0' in text
 (q/'result.json').write_text(json.dumps({'source':'1a1a03fd7c414ed6cc14e01560a94170d8b3bec5','module_sha256':sha(r/'c-producer.nvm'),'image_sha256':sha(q/'nvm2c'),'expected_original_refusal':True,'prior_output_preserved':True,'qualification':False,'candidate_integrated':False,'metadata_capacity':8192,'metadata_overflow':False},indent=2)+'\n');print(text)
finally:
 after={str(p):sha(p) for p in sorted(paths)};(q/'inputs-after.json').write_text(json.dumps(after,indent=2)+'\n');(q/'guard.json').write_text(json.dumps({'equal':before==after,'count':len(before),'qualification':False},indent=2)+'\n');assert before==after
