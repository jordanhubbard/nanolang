from pathlib import Path
import json,re,collections,subprocess
q=Path(__file__).resolve().parent;p=q/'diagnostic/command/cpu-profile'
rows=[json.loads(s) for s in (q/'diagnostic/command/stderr').read_text().splitlines() if s.startswith('{"event":"cseed-shadow-phase"')]
start=next(r for r in rows if r.get('phase')=='dispatch-start');end=next(r for r in rows if r.get('phase')=='supervisor-status');child=start['pid'];assert child==end['child_pid']
pattern=re.compile(r'^(\S+)\s+(\d+)\s+(\d+\.\d+):\s+(\d+)\s+(\S+):\s*$')
samples=[]
for chunk in (p/'script.stdout').read_text().split('\n\n'):
 lines=chunk.splitlines()
 if not lines:continue
 match=pattern.match(lines[0])
 if not match:continue
 comm,pid,stamp,period,event=match.groups();samples.append({'command':comm,'pid':int(pid),'time':float(stamp),'period':int(period),'stack':lines[1:]})
assert len(samples)==json.loads((p/'record.json').read_text())['actual_samples']
selected=[s for s in samples if s['pid']==child];assert selected
begin=start['monotonic_seconds']+start['monotonic_nanoseconds']/1e9;finish=end['monotonic_seconds']+end['monotonic_nanoseconds']/1e9
# Perf's default clock domain is not proven equal to CLOCK_MONOTONIC.
# I select by the actual child PID, not an invented timestamp offset.
leaves=collections.Counter();count=collections.Counter();inclusive=collections.Counter();inclusive_count=collections.Counter()
for s in selected:
 frames=[]
 for line in s['stack']:
  parts=line.strip().split(None,1)
  if len(parts)==2:
   symbol=parts[1].split('+0x',1)[0];frames.append(symbol)
 leaf=frames[0] if frames else '[no stack]';leaves[leaf]+=s['period'];count[leaf]+=1
 for symbol in set(frames):inclusive[symbol]+=s['period'];inclusive_count[symbol]+=1
periods=sum(s['period'] for s in selected)
def top(counter,counts):return [{'symbol':k,'samples':counts[k],'cycles':v,'percent_sampled_cycles':v/periods*100} for k,v in counter.most_common(25)]
a={'qualification':False,'source':json.loads((q/'setup.json').read_text())['source'],'parent_pid':end['pid'],'child_pid':child,'total_all_process_samples':len(samples),'supervised_child_samples':len(selected),'child_cycle_periods':periods,'phase_start':begin,'supervisor_end':finish,'first_child_sample':min(s['time'] for s in selected),'last_child_sample':max(s['time'] for s in selected),'samples_by_process':dict(collections.Counter(s['pid'] for s in samples)),'self_top':top(leaves,count),'inclusive_top_overlapping':top(inclusive,inclusive_count),'limitations':['One diagnostic hardware profile changes timing; not Darwin or qualification','Cycles and inclusive overlapping stacks are not exclusive wall durations','Perf default timestamps and product CLOCK_MONOTONIC are different/unqualified domains; no cross-clock interval claim','Inlining and truncated 8192-byte stacks limit callers','No exclusive historical cause or speedup established']}
(q/'child-analysis.json').write_text(json.dumps(a,indent=2)+'\n')
argv=[json.loads((p/'record.json').read_text())['perf'],'report','--stdio','--no-children','--percentage','relative','--call-graph','none','--pid',str(child),'--sort','dso,symbol','--percent-limit','0.3','-i',str(p/'perf.data')]
with (q/'child-report.stdout').open('wb') as out,(q/'child-report.stderr').open('wb') as err:subprocess.run(argv,stdout=out,stderr=err,check=True,timeout=60)
print(json.dumps(a,indent=2))
