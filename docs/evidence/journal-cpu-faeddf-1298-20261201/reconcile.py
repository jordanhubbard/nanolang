from pathlib import Path
import json,re,collections
q=Path(__file__).parent;p=q/'diagnostic/command/cpu-profile';child=json.loads((q/'child-analysis.json').read_text())['child_pid'];pattern=re.compile(r'^(\S+)\s+(\d+)\s+(\d+\.\d+):\s+(\d+)\s+(\S+):\s*$')
def parse(path):
 rows=[]
 for chunk in path.read_text().split('\n\n'):
  lines=chunk.splitlines()
  if not lines:continue
  match=pattern.match(lines[0])
  if not match:continue
  stack=[s.strip().split(None,1)[1].split('+0x',1)[0] for s in lines[1:] if len(s.strip().split(None,1))==2]
  rows.append((match.groups(),stack[0] if stack else '[no stack]'))
 return rows
all_a=parse(p/'script.stdout');all_b=parse(p/'script-no-inline.stdout');assert len(all_a)==len(all_b)==json.loads((p/'record.json').read_text())['actual_samples']
producer=json.loads((q/'no-inline-producer.json').read_text());import hashlib
assert hashlib.sha256((q/'produce-no-inline.py').read_bytes()).hexdigest()==producer['producer_script_sha256']
assert producer['exit_code']==0 and hashlib.sha256((p/'script-no-inline.stdout').read_bytes()).hexdigest()==producer['stdout_sha256'] and hashlib.sha256((p/'script-no-inline.stderr').read_bytes()).hexdigest()==producer['stderr_sha256']
assert hashlib.sha256((p/'perf.data').read_bytes()).hexdigest()==producer['inputs_after']['data'] and producer['inputs_before']==producer['inputs_after']
a=[r for r in all_a if int(r[0][1])==child];b=[r for r in all_b if int(r[0][1])==child];assert len(a)==len(b)==469
assert len(set(k for k,v in a))==len(a) and len(set(k for k,v in b))==len(b)
assert collections.Counter(k for k,v in a)==collections.Counter(k for k,v in b)
lookup=dict(b);physical=collections.Counter();mapping=collections.Counter()
for identity,inline in a:
 symbol=lookup[identity];period=int(identity[3]);physical[symbol]+=period;mapping[(symbol,inline)]+=period
periods=sum(physical.values());assert periods==json.loads((q/'child-analysis.json').read_text())['child_cycle_periods']
r={'qualification':False,'same_sample_identities_and_periods':True,'unique_event_identities':True,'samples':len(a),'child_cycle_periods':periods,'physical_leaf_percent':{k:v/periods*100 for k,v in physical.most_common()},'physical_to_innermost_inline_mapping':[{'physical':k[0],'inline':k[1],'cycles':v,'percent_child_cycles':v/periods*100} for k,v in mapping.most_common()],'configured_event':json.loads((q/'result.json').read_text())['cpu_profile']['event'],'denominator':'Selected child sampled user-cycle period weights','limits':['Unresolved leaves remain unattributed; no kernel-cost claim','One PMU core type at49Hz; no affinity and no universal coverage or speedup claim','Perf and product monotonic clocks are not cross-calibrated','Inclusive stacks overlap; no exclusive wall-time attribution']}
(q/'symbolization-reconciliation.json').write_text(json.dumps(r,indent=2)+'\n')
phases=[json.loads(s) for s in (q/'diagnostic/command/stderr').read_text().splitlines() if s.startswith('{"event":"cseed-shadow-phase"')];supervisor=phases[-1];report=next(r for r in phases if r['phase']=='report-returned');start_ns=supervisor['parent_start_seconds']*1000000000+supervisor['parent_start_nanoseconds'];report_ns=report['monotonic_seconds']*1000000000+report['monotonic_nanoseconds']
outcome={'qualification':False,'attempted_shadow_count_at_reporting':next(r['value'] for r in phases if r['phase']=='report-start'),'per_body_trace_collected':False,'all_shadow_bodies_passed_proven':False,'report_file_proven':False,'parent_start_to_report_returned_seconds':(report_ns-start_ns)/1e9,'report_return_value':report['value'],'supervisor':supervisor,'correction':'The report-start count is attempted bodies; report-returned is not a per-body success receipt or proof of a report file.'};(q/'outcome-scope.json').write_text(json.dumps(outcome,indent=2)+'\n');print('469 unique actual child events reconciled; local body-success claim explicitly unproven.')
