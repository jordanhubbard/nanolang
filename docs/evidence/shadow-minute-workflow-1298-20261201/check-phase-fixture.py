from pathlib import Path
import yaml,json,copy
w=Path('/home/jkh/.worktrees/nanolang/carrier-field-stores-1213-20261201');b=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp');a=b/'fresh-absolute-completion-60s-1298-20261201';d=yaml.safe_load((w/'.github/workflows/shadow-completion-diagnostic.yml').read_text());run=next(s['run'] for s in d['jobs']['diagnostic']['steps'] if s.get('name','').startswith('Observe one'))
source=run.split("<<'PY'\n",1)[1].split('\nPY',1)[0];audit=source[source.index("assert status['exit_code']==0"):source.index("image=(q/'emitter')")]
stderr=(a/'command.stderr').read_text();parent=json.loads((a/'product-identity.json').read_text())['pid'];scope=dict(json=json,stderr=stderr,status={'exit_code':0,'parent_pid':parent},timeout=False);exec(audit,scope);rows=scope['events'];expected=json.loads((a/'verified.json').read_text());assert scope['times'][-1]==expected['reap_observed_seconds'];controls={}
for label,change in [('wrong-parent',lambda r:r[-1].__setitem__('pid',-1)),('wrong-child',lambda r:r[0].__setitem__('pid',-1)),('wrong-count',lambda r:r[1].__setitem__('value',1138)),('false-aggregate',lambda r:r[3].__setitem__('value',0)),('timeout',lambda r:r[-1].__setitem__('parent_timeout',True)),('wrong-deadline',lambda r:r[-1].__setitem__('deadline_seconds',10)),('bad-clock',lambda r:r[2].__setitem__('clock_ok',False))]:
 changed=copy.deepcopy(rows);change(changed);text='\n'.join(json.dumps(x,separators=(',',':')) for x in changed)
 try:exec(audit,dict(json=json,stderr=text,status={'exit_code':0,'parent_pid':parent},timeout=False))
 except AssertionError:controls[label]='refused'
 else:raise AssertionError(label)
try:exec(audit,dict(json=json,stderr='{"event":"cseed-shadow-phase"',status={'exit_code':0,'parent_pid':parent},timeout=False))
except json.JSONDecodeError:controls['truncated-row']='refused'
else:raise AssertionError('truncated-row')
result={'real_retained_60s_trace_accepted':True,'reap_seconds_matches_existing_receipt':scope['times'][-1],'controls':controls,'native_Darwin_execution':False,'qualification':False};(b/'shadow-minute-workflow-local-validation-1298-20261201.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
