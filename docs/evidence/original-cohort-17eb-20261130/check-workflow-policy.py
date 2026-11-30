from pathlib import Path
import subprocess,json,hashlib,yaml
B=Path(__file__).resolve().parent;REV='17eb29a50bcde959a9d0d7186d32d7db6d72f6c0';R='/home/jkh/Src/nanolang'
raw=subprocess.check_output(['/usr/bin/git','show',REV+':.github/workflows/c-repair-original-gates.yml'],cwd=R);q=yaml.safe_load(raw);job=q['jobs']['original-gates'];assert job['timeout-minutes']==180 and 'env' not in q and 'env' not in job
limits={'Build fresh production tools':10,'Execute the complete original cache and worker gates':150,'Execute the original bootstrap with its default limits':150,'Execute the original native compiler and emitter suites':30,'Check compiler line boundaries and native length work':10}
for name,n in limits.items():assert next(s for s in job['steps'] if s.get('name')==name)['timeout-minutes']==n
for step in job['steps']:
 for name in step.get('env',{}):assert name not in ['NANO_SHADOW_TIMEOUT_SECONDS','NANO_BOOTSTRAP_STAGE_TIMEOUT_SECONDS','NANO_BOOTSTRAP_SHADOW_TIMEOUT_SECONDS','NANOLANG_NATIVE_SHADOW_TIMEOUT','NANOLANG_NATIVE_EMITTER_TIMEOUT']
fixture=subprocess.check_output(['/usr/bin/git','show',REV+':tests/test_native_shadow_emitter.py'],cwd=R);assert b'ROOT / "tests/selfhost_shadow_emitter.nano", "-o", emitter], 300)' in fixture
(B/'workflow.yml').write_bytes(raw);(B/'workflow-policy.json').write_text(json.dumps({'source':REV,'workflow_sha256':hashlib.sha256(raw).hexdigest(),'declared_job_minutes':180,'declared_step_minutes':limits,'no_workflow_job_budget_environment':True,'emitter_setup_seconds_in_frozen_fixture':300,'scope':'I verify declared source configuration; manifest1800/30 and actual native/refusal methods are separate runtime evidence.'},indent=2)+'\n')
print('I verify the declared workflow policy and unchanged emitter fixture300-second configuration.')
