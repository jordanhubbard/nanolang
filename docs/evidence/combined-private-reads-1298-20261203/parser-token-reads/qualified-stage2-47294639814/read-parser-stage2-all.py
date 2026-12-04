from pathlib import Path
import subprocess,sys,json,hashlib,time,os
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');base=repo/'docs/evidence/combined-private-reads-1298-20261203';root=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-stage2-run-47294639814');providers=root.parent/'parser-original-run-47286700403'
assert sys.flags.optimize==0
reader=base/'read-parser-stage2-packet.py';assert hashlib.sha256(reader.read_bytes()).hexdigest()=='f54c864048ae47abaaeaf87d905d2bad1631a701b430847ccd5c54a67232c48c'
proof=json.loads((base/'parser-token-reads/stage2-reader-preparation.json').read_bytes());recovered=reader.read_text()
for before,after in reversed(list(proof['literal_identity_replacements'].items())):assert recovered.count(after)==proof['replacement_counts'][before];recovered=recovered.replace(after,before)
assert recovered==(base/'read-stage2-packet.py').read_text()
roles=[('darwin','raw',144911069918,15821551808,144884986932,15820490186),('darwin','native',144911069598,15821132793,144884986932,15820490186),('linux','raw',144911070078,15821058094,144884986560,15821100609),('linux','native',144911070041,15820353775,144884986560,15821100609)]
meta=json.loads((root/'artifacts.json').read_bytes())['artifacts'];jobs=json.loads((root/'jobs.json').read_bytes())['jobs'];reports=[]
env=dict(os.environ,GIT_NO_REPLACE_OBJECTS='1',PYTHON_COLORS='0',NO_COLOR='1');env.pop('PYTHONOPTIMIZE',None);env.pop('FORCE_COLOR',None)
for platform,role,job_id,artifact,provider_job,provider_archive in roles:
 label=platform+'-'+role;path=root/(str(artifact)+'.zip');deadline=time.monotonic()+900
 while not path.exists():
  if time.monotonic()>=deadline:raise RuntimeError('I have not received the complete provider archive: '+label)
  time.sleep(1)
 row,=[m for m in meta if m['id']==artifact];job,=[j for j in jobs if j['id']==job_id]
 assert path.stat().st_size==row['size_in_bytes']
 with path.open('rb') as stream:assert 'sha256:'+hashlib.file_digest(stream,'sha256').hexdigest()==row['digest']
 (root/(label+'.metadata.json')).write_text(json.dumps(row,indent=2)+'\n');(root/(label+'.job.json')).write_text(json.dumps(job,indent=2)+'\n')
 arguments=dict(archive=path,metadata=root/(label+'.metadata.json'),job=root/(label+'.job.json'),repo=repo,out=root/(label+'.reader.json'),head='3d5c9561e9c9e0f0b95c29e4c60819a07442719c',run=47294639814,role=role,stage2_product='0f6dd5c800aae08255eb2723ff558d79ebb0ed82',platform=platform,provider_run=47286700403,provider_job=provider_job,provider_archive=providers/(str(provider_archive)+'.zip'))
 argv=[sys.executable,'-E',str(reader)]+[part for key,value in arguments.items() for part in ['--'+key.replace('_','-'),str(value)]]
 with (root/(label+'.reader.stdout')).open('xb') as out,(root/(label+'.reader.stderr')).open('xb') as err:proc=subprocess.run(argv,stdout=out,stderr=err,env=env)
 assert proc.returncode==0,(label,proc.returncode)
 report=json.loads(arguments['out'].read_bytes());reports.append(dict(platform=platform,role=role,artifact=artifact,job=job_id,report=report));print(json.dumps(dict(role=label,passed=True,artifact=artifact)),flush=True)
(root/'four-reader-results.json').write_text(json.dumps(dict(all_four_passed=True,run=47294639814,reports=reports,native_execution=False,release_accepted=False),indent=2)+'\n')
