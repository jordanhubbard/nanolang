from pathlib import Path
import json,hashlib,copy
q=Path(__file__).parent;root=q/'source';sha=lambda s:hashlib.sha256(s).hexdigest()
def function(text,name):
 start=text.index(name);start=text.rfind('\n',0,start)+1;begin=text.index('{',start);depth=0;i=begin;state='code'
 while i<len(text):
  ch=text[i];n=text[i:i+2]
  if state=='code':
   if n=='/*':state='comment';i+=2;continue
   if n=='//':state='line';i+=2;continue
   if ch in ['"',"'"]:state=ch
   elif ch=='{':depth+=1
   elif ch=='}':
    depth-=1
    if not depth:return text[start:i+1]
  elif state=='comment':
   if n=='*/':state='code';i+=2;continue
  elif state=='line':
   if ch=='\n':state='code'
  elif ch=='\\':i+=2;continue
  elif ch==state:state='code'
  i+=1
 raise AssertionError(name)
env=(root/'src/env.c').read_text();original=(q/'env.c.original').read_text();inc=(root/'src/eval/value_journal.inc').read_text();original_inc=(q/'value_journal.inc.original').read_text();proof={}
for ordinary,observed in [('env_clear_variables','env_cleanup_observe_final'),('env_reclaim_static_arrays','observer_reclaim_static_arrays'),('env_journal_clear','observer_journal_clear')]:
 text=original_inc if ordinary=='env_journal_clear' else original;current=inc if ordinary=='env_journal_clear' else env
 a=function(text,ordinary+'(');assert function(current,ordinary+'(')==a
 b=function(env,observed+'(');b='\n'.join(line for line in b.split('\n') if 'observer_cleanup_phase(' not in line)
 for old,new in [('env_cleanup_observe_final','env_clear_variables'),('observer_reclaim_static_arrays','env_reclaim_static_arrays'),('observer_journal_clear','env_journal_clear')]:b=b.replace(old,new)
 if ordinary!='env_clear_variables':b=b.removeprefix('static ')
 assert a==b,(ordinary,a,b)
 proof[ordinary]={'ordinary_source_sha256':sha(a.encode()),'normalized_observer_source_sha256':sha(b.encode()),'same_source_text':True}
assert inc==original_inc and env.count('#include "eval/value_journal.inc"')==1
assert 'observer_census' not in env and 'observer_original_journal_record' not in env
assert json.loads((q/'source-before.json').read_text())==json.loads((q/'source-after.json').read_text())
image=json.loads((q/'image.json').read_text());assert image['sha256']==sha((root/'bin/nanoc_c').read_bytes())
def readrows(path):
 rows=[];errors=[]
 for number,line in enumerate(path.read_text().splitlines(),1):
  if not line.startswith('{"event":"cseed-shadow-'):continue
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:errors.append({'line':number,'text':line})
 return rows,errors
def validate(rows,calibration=False):
 assert rows and all(r['clock_ok'] for r in rows)
 sup=[r for r in rows if r['phase']=='supervisor-status'];assert len(sup)==1;s=sup[0];assert s['reaped'] and s['deadline_seconds']==10 and s['parent_start_clock_ok']
 child=[r for r in rows if r['phase']!='supervisor-status'];assert child and {r['pid'] for r in child}=={s['child_pid']}
 ns=lambda r:r['monotonic_seconds']*10**9+r['monotonic_nanoseconds'];times=[ns(r) for r in child];assert times==sorted(times)
 names=[r['phase'] for r in child];assert names[0]=='dispatch-start' and names.count('dispatch-start')==1 and not any('census' in n for n in names)
 for n in ['report-start','report-returned','cleanup-start','cleanup-index-done','cleanup-array-roots-done','cleanup-array-registry-start','cleanup-array-retire-done','cleanup-array-detach-done','cleanup-arrays-done','cleanup-bindings-done','cleanup-journal-start','cleanup-journal-retire-done','cleanup-journal-free-done','cleanup-end','dispatch-returned','completion-written']:
  assert names.count(n)<=1,n
 required=['dispatch-start','report-start','report-returned','cleanup-start','cleanup-index-done','cleanup-arrays-done','cleanup-bindings-done','cleanup-end','dispatch-returned','completion-written']
 present=[names.index(n) for n in required if n in names];assert present==sorted(present)
 if calibration:
  assert all(n in names for n in required) and s['completed'] and s['signal']==0 and s['exit_code']==0 and not s['parent_timeout']
 parent_ns=s['parent_start_seconds']*10**9+s['parent_start_nanoseconds'];assert parent_ns<=times[0] and ns(s)>=times[-1]
 return {'child_pid':s['child_pid'],'supervisor':s,'phases':child,'consecutive_observed_intervals_seconds':[{'from':a['phase'],'to':b['phase'],'seconds':(ns(b)-ns(a))/1e9} for a,b in zip(child,child[1:])],'dispatch_after_parent_start_seconds':(times[0]-parent_ns)/1e9,'reap_after_parent_start_seconds':(ns(s)-parent_ns)/1e9,'report_observed':'report-returned' in names,'cleanup_observed':'cleanup-start' in names,'completion_observed':'completion-written' in names}
controls={}
for label in ['array','record']:
 rows,errors=readrows(q/label/'command.stderr');assert not errors;controls[label]=validate(rows,True)
rows,errors=readrows(q/'emitter/compiler.stderr');assert not errors;large=validate(rows)
result=json.loads((q/'emitter/result.json').read_text());assert result['terminal'] and result['exit_code']==1 and result['leader_exit']==1 and result['command_timeout_seconds']==300 and result['shadow_seconds']==10
assert large['supervisor']['parent_timeout'] and large['supervisor']['signal']==9 and not large['supervisor']['completed'] and not large['report_observed'] and not large['cleanup_observed'] and not large['completion_observed']
refusals=[]
for label in ['wrong-child','bad-clock','missing-cleanup-end']:
 bad=copy.deepcopy(readrows(q/'record/command.stderr')[0])
 if label=='wrong-child':bad[-1]['child_pid']+=1
 elif label=='bad-clock':bad[0]['clock_ok']=False
 else:bad=[r for r in bad if r['phase']!='cleanup-end']
 try:validate(bad,True)
 except AssertionError:refusals.append(label)
 else:raise AssertionError(label)
report={'runtime':'faeddf3e1baa6804102c7fce94421ad8d021808c','head':json.loads((q/'source-base.json').read_text())['head'],'source_files':len(json.loads((q/'source-before.json').read_text())),'computed_clone_equivalence':proof,'image':image,'calibrations':controls,'large':large,'negative_controls':refusals,'raw_parse_errors':errors,'large_cleanup_duration_known':False,'whole_release':False,'limits':['phase markers change timing and code generation','cache state before emitter not recorded; calibration fixtures ran first','reap timestamp is not kill timestamp','no report/body completion evidence for large child','original failure is retained; no gate re-execution','no full object/cache/kernel closure claim']}
(q/'verified.json').write_text(json.dumps(report,indent=2)+'\n');print('Computed ordinary/clone equivalence,4796 source guards, original image, two calibration traces and three reader refusals pass; large child misses10 before report/cleanup')
