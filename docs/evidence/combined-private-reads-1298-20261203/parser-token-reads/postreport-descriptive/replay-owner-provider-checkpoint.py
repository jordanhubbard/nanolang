from pathlib import Path
import subprocess,json,hashlib,datetime
root=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204')
b=root/'docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/postreport-descriptive'
state=Path('/home/jkh/.local/state/nanolang-release-inode-recovery-20261204')
selected=['controller_owner.py','check_controller_owner.py','controller_io.py','check_controller_io.py','check_owner_fixture_integration.py','provider_binding.py','check_provider_binding.py','process_pump.py','fixture_protocol.py','identity.py']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before={n:sha(b/n) for n in selected}
runs=[]
for version,prefix in [('python315',['python3','-B','-I']),('python312',['python3.12','-B','-I']),('python315-optimized',['python3','-B','-I','-O'])]:
 for name,count in [('check_controller_owner.py',70),('check_controller_io.py',59),('check_owner_fixture_integration.py',30),('check_provider_binding.py',1 if '-O' in prefix else 20)]:
  argv=[*prefix,str(b/name)]
  if name=='check_provider_binding.py' and '-O' not in prefix:
   argv+=['--provider-directory','/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-caller-original-run-47308684183','--retained-readback-out',str(state/('provider-checkpoint-replay-'+version+'.json'))]
  process=subprocess.run(argv,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60)
  out=state/('checkpoint-replay-'+name[:-3]+'-'+version+'.json');out.write_bytes(process.stdout)
  (state/('checkpoint-replay-'+name[:-3]+'-'+version+'.stderr')).write_bytes(process.stderr)
  if process.returncode:raise RuntimeError(name+' failed: '+process.stderr.decode(errors='replace'))
  data=json.loads(process.stdout)
  if data['passed']!=count:raise RuntimeError('I refuse a different control count: '+name)
  runs.append(dict(argv=argv,exit_code=process.returncode,controls=data['passed'],output=str(out),output_sha256=sha(out),stderr_bytes=len(process.stderr)))
  print(version,name,data['passed'],flush=True)
after={n:sha(b/n) for n in selected}
if before!=after:raise RuntimeError('I refuse sources changed during replay.')
record=dict(kind='owner_provider_reviewed_source_data_replay',observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources_before_sha256=before,sources_after_sha256=after,sources_unchanged=True,runs=runs,native_product_or_helper_execution=False)
(state/'owner-provider-reviewed-replay.json').write_text(json.dumps(record,indent=2)+'\n')
