import ast,copy,importlib.util,json,subprocess,tempfile
from pathlib import Path
import yaml
p=Path('scripts/ci_darwin_emitter_cpu.py');s=p.read_text();tree=ast.parse(s)
old=ast.parse(subprocess.check_output(['git','show','538d8c80f91846ef976cff1f3f96b44d540370c4:scripts/ci_darwin_emitter_cpu.py'],text=True))
get=lambda t,n:next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==n)
orig=get(old,'validate');current=get(tree,'cpu_identity_records');full=get(tree,'validate')
assert ast.dump(ast.Module(body=orig.body[:12],type_ignores=[])) == ast.dump(ast.Module(body=current.body[:12],type_ignores=[]))
# I compare the complete former validator body around the extracted common prefix.
cut=next(i for i,x in enumerate(orig.body) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='text' for t in x.targets))
assert [ast.dump(x) for x in orig.body[:cut]]==[ast.dump(x) for x in current.body[:-1]]
assert [ast.dump(x) for x in orig.body[cut:]]==[ast.dump(x) for x in full.body[1:]]
w=yaml.safe_load(Path('.github/workflows/fresh-shadow-cpu-profile.yml').read_text());count=0
for step in w['jobs']['diagnostic']['steps']:
 text=step.get('run','');lines=text.splitlines();i=0
 while i<len(lines):
  if "<<'PY" in lines[i]:
   marker=lines[i].split("<<'")[1].split("'")[0];j=i+1
   while j<len(lines) and lines[j]!=marker:j+=1
   assert j<len(lines);ast.parse('\n'.join(lines[i+1:j]));count+=1;i=j
  i+=1
spec=importlib.util.spec_from_file_location('observer',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as tmp:
 q=Path(tmp);parent=100;child=101
 phase=lambda name,t,pid:dict(event='cseed-shadow-phase',phase=name,pid=pid,clock_ok=True,monotonic_seconds=t,monotonic_nanoseconds=0)
 start=phase('dispatch-start',1,child);end=phase('supervisor-status',12,parent);end.update(child_pid=child,reaped=True,deadline_seconds=10,parent_start_clock_ok=True,clock_failure=False)
 rows=[dict(event='clock',numer=1,denom=1)]
 for i in range(11):rows.append(dict(event='sample',usage_result=0,bsd_result=1,pid=child,parent=parent,before_ns=2_000_000_000+i*100_000_000,after_ns=2_000_000_001+i*100_000_000,start_absolute=42,birth_seconds=7,birth_microseconds=8,user_time=i*50_000_000,system_time=i*10_000_000))
 rows += [dict(event='process-event',ident=child,filter=-5,fflags=0x80000000,flags=0),dict(event='end',result=0)]
 obs=[dict(phase='dispatch-start',before_launch_ns=1_100_000_000,sampler_pid=102)]
 workers=[dict(pid=102,terminal_seen_ns=10_000_000_000,returncode=0,forced_stop=False)]
 (q/'command.stderr').write_text('\n'.join(json.dumps(r,separators=(',',':')) for r in [start,end]))
 (q/'dispatch-start.sample.txt').write_text('Process: nanoc_c [101]\nCall graph:\n  12 eval\n')
 def save():
  (q/'cpu.jsonl').write_text('\n'.join(map(json.dumps,rows))+'\n');(q/'cpu-sampling.json').write_text(json.dumps(obs));(q/'cpu-workers.json').write_text(json.dumps(workers))
 save();m.validate_body(q,parent,child)
 cases=[]
 def refuse(label,change,restore):
  change();save()
  try:m.validate_body(q,parent,child)
  except (RuntimeError,KeyError):cases.append(label)
  else:raise AssertionError(label)
  finally:restore();save()
 refuse('birth',lambda:rows[4].update(birth_seconds=99),lambda:rows[4].update(birth_seconds=7))
 refuse('parent',lambda:rows[4].update(parent=999),lambda:rows[4].update(parent=parent))
 refuse('counter',lambda:rows[4].update(user_time=-1),lambda:rows[4].update(user_time=150_000_000))
 refuse('failed-read',lambda:rows[4].update(usage_result=1),lambda:rows[4].update(usage_result=0))
 refuse('stack-crossing',lambda:workers[0].update(terminal_seen_ns=13_000_000_000),lambda:workers[0].update(terminal_seen_ns=10_000_000_000))
 refuse('forced-stop',lambda:workers[0].update(forced_stop=True),lambda:workers[0].update(forced_stop=False))
 print(json.dumps(dict(valid_partial=True,refusals=cases,embedded_python_blocks=count,legacy_validator_ast_unchanged=True)))
