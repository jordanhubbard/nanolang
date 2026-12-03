"""I test prefix-reader refusals using synthetic records, never a product process."""
import copy,importlib.util,json,tempfile,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'scripts'))
spec=importlib.util.spec_from_file_location('cleanup_prefix',root/'scripts/ci_private_value_cleanup.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
start=dict(event='cseed-shadow-phase',phase='report-returned',pid=101,clock_ok=True,monotonic_seconds=9,monotonic_nanoseconds=0,value=1)
status=dict(event='cseed-shadow-phase',phase='supervisor-status',pid=100,child_pid=101,clock_ok=True,monotonic_seconds=10,monotonic_nanoseconds=500000000,deadline_seconds=10,parent_start_clock_ok=True,parent_start_seconds=0,parent_start_nanoseconds=0,reaped=True,clock_failure=False,wait_result=101)
rows=[dict(event='clock',numer=1,denom=1)]
for i in range(90):
 rows.append(dict(event='sample',pid=101,parent=100,before_ns=9001000000+i*10000000,after_ns=9001000001+i*10000000,usage_result=0,bsd_result=136,start_absolute=42,birth_seconds=5,birth_microseconds=6,user_time=100+i*1000,system_time=200+i*500))
rows.extend([dict(event='process-event',ident=101,filter=-5,fflags=0x80000000,flags=0),dict(event='end',result=0)])
base={'short-control.json':dict(passed=True),'cpu.jsonl':rows,'command.stderr':[start,status],
 'cpu-sampling.json':[dict(phase='report-returned',event=start,sampler_pid=303,before_launch_ns=9020000000)],
 'sampler-capture.json':{'303':dict(interrupt_ns=9520000000,ack_seen_ns=9550000000)},
 'cpu-workers.json':[dict(pid=303,returncode=0,forced_stop=False,terminal_seen_ns=12500000000)],
 'report-returned.sample.stderr':'[Interrupted]\nSampling completed, processing symbols...\n',
 'report-returned.sample.txt':'Process: nanoc_c [101]\nCall graph:\n    25 env_clear_variables (in nanoc_c)\n'}
def write(directory,data):
 for name,value in data.items():
  if name in ['cpu.jsonl','command.stderr']:body=''.join(json.dumps(x,separators=(',',':'))+'\n' for x in value)
  elif isinstance(value,str):body=value
  else:body=json.dumps(value)
  (directory/name).write_text(body)
checks=[]
with tempfile.TemporaryDirectory(dir='/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp',prefix='cleanup-reader-') as temporary:
 d=Path(temporary);write(d,base);m.validate_prefix(d,100,101);r=json.loads((d/'cpu-readback.json').read_text());assert r['capture_acknowledged_ns']<r['deadline_ns']<r['symbol_processing_terminal_ns'];checks.append(dict(case='live-prefix-with-later-symbol-processing',passed=True))
 def keep_nine(value, before):
  samples=[r for r in value['cpu.jsonl'] if r['event']=='sample']
  chosen=[r for r in samples if (r['after_ns']<=9550000000 if before else r['before_ns']>=9550000000)][:9]
  value['cpu.jsonl']=[r for r in value['cpu.jsonl'] if r['event']!='sample' or r in chosen or (r['before_ns']>=9550000000 if before else r['after_ns']<=9550000000)]
 cases={
  'nine-before-ack':lambda v:keep_nine(v,True),
  'nine-after-ack':lambda v:keep_nine(v,False),
  'duplicate-report':lambda v:v['command.stderr'].append(copy.deepcopy(v['command.stderr'][0])),
  'different-parent':lambda v:v['cpu.jsonl'][5].update(parent=999),
  'changed-birth':lambda v:v['cpu.jsonl'][5].update(start_absolute=43),
  'decreasing-cpu':lambda v:v['cpu.jsonl'][5].update(user_time=1),
  'foreign-stack-pid':lambda v:v.update({'report-returned.sample.txt':'Process: nanoc_c [999]\nCall graph:\n    25 env_clear_variables\n'}),
  'missing-interrupt':lambda v:v['sampler-capture.json']['303'].pop('interrupt_ns'),
  'ack-after-deadline':lambda v:v['sampler-capture.json']['303'].update(ack_seen_ns=10000000001),
  'ack-before-interrupt':lambda v:v['sampler-capture.json']['303'].update(ack_seen_ns=9500000000),
  'ack-without-live-after-bracket':lambda v:v['sampler-capture.json']['303'].update(ack_seen_ns=9950000000),
  'foreign-supervisor':lambda v:v['command.stderr'][1].update(pid=999),
  'failed-short-control':lambda v:v['short-control.json'].update(passed=False)}
 for name,change in cases.items():
  value=copy.deepcopy(base);change(value);write(d,value);(d/'cpu-readback.json').unlink(missing_ok=True)
  try:m.validate_prefix(d,100,101)
  except (RuntimeError,KeyError):assert not (d/'cpu-readback.json').exists();checks.append(dict(case=name,refused=True))
  else:raise AssertionError(name)
print(json.dumps(dict(synthetic_only=True,native_product_executed=False,checks=checks),indent=2))
