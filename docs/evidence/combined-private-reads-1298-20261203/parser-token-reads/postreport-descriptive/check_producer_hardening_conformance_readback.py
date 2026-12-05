"""I bind the focused conformance review without changing its frozen inputs."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent
R=B.parents[4]
checks=[]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def get(name):return json.loads((B/name).read_bytes())
def check(name,ok):
    if not ok:raise RuntimeError('I fail producer conformance readback: '+name)
    checks.append(dict(name=name,passed=True))
kind='current-postreport-producer-hardening-conformance-1298'
invocation=get(kind+'-invocation.json');review=get(kind+'-review.json')['structured_output']
check('focused conformance approves source-model scope',review['verdict']=='approve' and not any(row['severity']=='blocking' for row in review['findings']))
check('restricted successful invocation',invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['restricted'] is True and invocation['tools']==['Read','Glob','Grep'] and invocation['mcp_servers']==[] and invocation['nested_agents_allowed'] is False and invocation['source_edits_allowed'] is False)
check('conformance source unchanged',invocation['sources_unchanged'] is True and invocation['source_before_sha256']==invocation['source_after_sha256'])
for path,digest in invocation['source_after_sha256'].items():
    observed=(B/'producer-hardening-reviewed-roadmap.md').read_bytes() if path=='docs/ROADMAP.md' else (R/path).read_bytes()
    check('frozen conformance input '+path,sha(observed)==digest)
roadmap_delta=get('producer-hardening-roadmap-delta.json');roadmap=(R/'docs/ROADMAP.md').read_bytes()
check('current roadmap pin',sha(roadmap)==roadmap_delta['after_sha256'])
inverse=roadmap.decode()
for row in reversed(roadmap_delta['replacements']):
    check('unique roadmap status delta',inverse.count(row['after'])==1)
    inverse=inverse.replace(row['after'],row['before'])
check('only recorded roadmap updates since review',inverse.encode()==(B/roadmap_delta['archive']).read_bytes() and sha(inverse.encode())==roadmap_delta['before_sha256'])
check('conformance prompt pin',sha((B/(kind+'-prompt.txt')).read_bytes())==invocation['prompt_sha256'])
readback=get('producer-hardening-readback.stdout.json')
check('first independent readback passes',readback['count']==188==len(readback['checks']) and all(c['passed'] is True for c in readback['checks']))
check('readback binds actual current producer',readback['source_sha256']==sha((B/'native_controller.py').read_bytes()))
for key in ('actual_FD_qualification','whole_main_approved','native_execution','release_accepted'):check('first readback boundary '+key,readback[key] is False)
names=['producer-hardening-reviewed-roadmap.md','producer-hardening-roadmap-delta.json','native_controller.py','check_producer_hardening.py','check_producer_hardening_readback.py','check_producer_hardening_conformance_readback.py','producer-hardening-before.native_controller.py.txt','producer-hardening-delta.json','producer-hardening-plan.md','producer-hardening-review-followup.md','producer-hardening-replay.json','producer-hardening-readback.stdout.json']
for prefix in ('current-postreport-producer-hardening-1298',kind):
    names.extend(prefix+suffix for suffix in ('-prompt.txt','-review.json','-invocation.json','-stderr.txt'))
for label in ('315','312','315-opt','312-opt'):names.extend('producer-hardening-'+label+suffix for suffix in ('.stdout.json','.stderr.txt'))
manifest={name:dict(bytes=(B/name).stat().st_size,sha256=sha((B/name).read_bytes())) for name in names}
print(json.dumps(dict(kind='producer_hardening_focused_conformance_independent_readback',count=len(checks),checks=checks,evidence=manifest,actual_FD_qualification=False,whole_main_approved=False,native_execution=False,release_accepted=False),sort_keys=True))
