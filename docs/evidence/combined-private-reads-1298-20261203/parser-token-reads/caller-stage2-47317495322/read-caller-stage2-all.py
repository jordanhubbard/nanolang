from pathlib import Path
import subprocess,sys,json,hashlib,time,os
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');base=repo/'docs/evidence/combined-private-reads-1298-20261203';root=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-caller-stage2-run-47317495322');providers=root.parent/'parser-caller-original-run-47308684183'
assert sys.flags.optimize==0
reader=base/'read-parser-caller-stage2-packet.py';assert hashlib.sha256(reader.read_bytes()).hexdigest()=='520f1a565986f0a22395b4897b4a55efef4799458d30f4d6216e95b7fd8a7f8d'
proof=json.loads((base/'parser-token-reads/caller-stage2-reader-preparation.json').read_bytes());recovered=reader.read_text()
for row in reversed(proof['identity_replacements']):
 assert recovered.count(row['after'])==row['count'];recovered=recovered.replace(row['after'],row['before'])
assert recovered==(base/'read-parser-stage2-packet.py').read_text()

roles=[('darwin','raw',144988149938,15832380419,144958147517,15830416017),('darwin','native',144988150256,15830319330,144958147517,15830416017),('linux','raw',144988150280,15832640003,144958147395,15830765676),('linux','native',144988150253,15830453724,144958147395,15830765676)]
meta=json.loads((root/'artifacts.json').read_bytes())['artifacts'];jobs=json.loads((root/'jobs.json').read_bytes())['jobs'];reports=[]
env=dict(os.environ,GIT_NO_REPLACE_OBJECTS='1',PYTHON_COLORS='0',NO_COLOR='1');env.pop('PYTHONOPTIMIZE',None);env.pop('FORCE_COLOR',None)
for platform,role,job_id,artifact,provider_job,provider_archive in roles:
 label=platform+'-'+role;path=root/(str(artifact)+'.zip');deadline=time.monotonic()+900
 while not path.exists():
  if time.monotonic()>=deadline:raise RuntimeError('I have not received the complete provider archive: '+label)
  time.sleep(1)
 row,=[m for m in meta if m['id']==artifact];job,=[j for j in jobs if j['id']==job_id]
 import zipfile
 with zipfile.ZipFile(path) as archive_file:
  predecessor=json.loads(archive_file.read('predecessor-job.json'));predecessor_artifact=json.loads(archive_file.read('predecessor-artifact.json'))
 assert predecessor['id']==provider_job and predecessor['head_sha']=='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3' and predecessor['run_id']==47308684183
 assert predecessor['conclusion']==('success' if platform=='linux' else 'failure')
 assert predecessor_artifact['id']==provider_archive

 assert path.stat().st_size==row['size_in_bytes']
 with path.open('rb') as stream:assert 'sha256:'+hashlib.file_digest(stream,'sha256').hexdigest()==row['digest']
 (root/(label+'.metadata.json')).write_text(json.dumps(row,indent=2)+'\n');(root/(label+'.job.json')).write_text(json.dumps(job,indent=2)+'\n')
 arguments=dict(archive=path,metadata=root/(label+'.metadata.json'),job=root/(label+'.job.json'),repo=repo,out=root/(label+'.reader.json'),head='ab51da055c437ef059caf240b34d09029a7ac925',run=47317495322,role=role,stage2_product='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3',platform=platform,provider_run=47308684183,provider_job=provider_job,provider_archive=providers/(str(provider_archive)+'.zip'))
 argv=[sys.executable,'-B','-E',str(reader)]+[part for key,value in arguments.items() for part in ['--'+key.replace('_','-'),str(value)]]
 with (root/(label+'.reader.stdout')).open('xb') as out,(root/(label+'.reader.stderr')).open('xb') as err:proc=subprocess.run(argv,stdout=out,stderr=err,env=env)
 assert proc.returncode==0,(label,proc.returncode)
 report=json.loads(arguments['out'].read_bytes());reports.append(dict(platform=platform,role=role,artifact=artifact,job=job_id,provider_job_conclusion=predecessor['conclusion'],provider_artifact=provider_archive,report=report));print(json.dumps(dict(role=label,passed=True,artifact=artifact)),flush=True)
(root/'four-reader-results.json').write_text(json.dumps(dict(all_four_passed=True,run=47317495322,reports=reports,native_execution=False,release_accepted=False),indent=2)+'\n')
