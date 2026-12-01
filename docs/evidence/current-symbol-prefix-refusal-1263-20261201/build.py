from pathlib import Path
import hashlib,json,subprocess,gzip,shlex,time,datetime,os
w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');q=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/current-symbol-prefix-refusal-1263-20261201');f=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/fresh-call-record-origin-1298-20261201/fresh-normal');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=json.loads((q/'original-manifest.json').read_text());base='docs/evidence/darwin-current-source-20261124/diagnostics/symbol-prefix-map-storage-refusal-linux-20261126/'
record=next(x for x in m['files'] if x['path']=='failed/qualification-result.json');parts=[]
for h in record['chunks']:
 raw=gzip.decompress(subprocess.check_output(['git','show','HEAD:'+base+'objects/'+h+'.gz'],cwd=w));assert hashlib.sha256(raw).hexdigest()==h;parts.append(raw)
raw=b''.join(parts);assert len(raw)==record['bytes'] and hashlib.sha256(raw).hexdigest()==record['sha256'];(q/'original-qualification-result.json').write_bytes(raw);original=json.loads(raw);print('qualification keys',list(original),flush=True)
for row in original.get('commands',[]):
 if row.get('number')==5:print('original translation',row['argv'],flush=True)
cc,flags,inputs,ldflags=json.loads((q/'make-link.json').read_text());cc='/usr/bin/cc';flags=shlex.split(flags);link=[]
for entry in shlex.split(inputs):
 path=f/entry
 if entry=='obj/nanoisa/file_cli.o' and not path.is_file():path=q/'file_cli.o'
 else:assert path.is_file(),str(path)
 link.append(path)
# I bind retained sources and actual object bytes. This is an incremental diagnostic link, not a cold-build qualification.
source_before=json.loads((f/'source-before.json').read_text());source_after=json.loads((f/'source-after.json').read_text());assert source_before==source_after
sources={}
for name,digest in source_before.items():
 if not name.startswith(('src/','modules/nanoisa/','include/')):continue
 path=w/name
 assert path.is_file() and sha(path)==digest,name
 provider=f/name
 if provider.is_file():assert sha(provider)==digest,name
 sources[name]=digest
assert len(sources)>800
(q/'sources.json').write_text(json.dumps(sources,indent=2)+'\n');objects={str(p):sha(p) for p in link if p.is_file()};(q/'link-inputs-before.json').write_text(json.dumps(objects,indent=2)+'\n')
commands=[];env={'PATH':'/usr/bin:/bin','HOME':'/home/jkh','USER':'jkh','LOGNAME':'jkh','LC_ALL':'C','TMPDIR':str(q)}
def run(label,argv,limit):
 started=time.monotonic();r=subprocess.run(list(map(str,argv)),cwd=w,env=env,capture_output=True,timeout=limit);(q/(label+'.stdout')).write_bytes(r.stdout);(q/(label+'.stderr')).write_bytes(r.stderr);row={'label':label,'argv':list(map(str,argv)),'limit':limit,'exit_code':r.returncode,'elapsed_seconds':time.monotonic()-started};commands.append(row);return r
r=run('cli-compile',[cc,*flags,'-Isrc/nanoisa','-Imodules/nanoisa','-c','src/nanoisa/file_cli.c','-o',q/'file_cli.o'],60);assert r.returncode==0
r=run('main-compile',[cc,*flags,'-Isrc/nanoisa','-Imodules/nanoisa','-c','src/nanoisa/nvm2c_main.c','-o',q/'nvm2c_main.o'],60);assert r.returncode==0
r=run('link',[cc,*flags,'-o',q/'nvm2c',q/'nvm2c_main.o',*link,*shlex.split(ldflags)],60);assert r.returncode==0
assert all(sha(Path(p))==h for p,h in objects.items());assert all(sha(w/n)==h for n,h in sources.items())
(q/'build.json').write_text(json.dumps({'source':'1a1a03fd7c414ed6cc14e01560a94170d8b3bec5','commands':commands,'retained_object_source_map_matches':True,'incremental_diagnostic_link':True,'cold_build':False,'qualification':False,'binary_sha256':sha(q/'nvm2c')},indent=2)+'\n')
print('Built diagnostic nvm2c',sha(q/'nvm2c'),flush=True)
