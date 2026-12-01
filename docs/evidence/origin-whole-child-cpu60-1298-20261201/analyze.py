"""I attribute physical leaf samples to the actual supervised child."""
from pathlib import Path
import collections,json,re,subprocess
q=Path(__file__).resolve().parent;p=q/'command/cpu-profile';perf=json.loads((p/'record.json').read_text())['perf']
phases=[]
for line in (q/'command/stderr').read_text().splitlines():
 if line.startswith('{"event":"cseed-shadow-phase"'):phases.append(json.loads(line))
start=next(r for r in phases if r['phase']=='dispatch-start');end=next(r for r in phases if r['phase']=='supervisor-status');child=end['child_pid'];assert start['pid']==child
parent=json.loads((q/'result.json').read_text())['pid'];assert end['pid']==parent
ids=json.loads((q/'product-identities.json').read_text());assert not ids['errors'];assert any(r['pid']==child and r['uids']==[1000]*4 for r in ids['processes'])
argv=[perf,'script','--no-inline','-i',str(p/'perf.data')]
with (q/'physical-script.stdout').open('wb') as out,(q/'physical-script.stderr').open('wb') as err:subprocess.run(argv,stdout=out,stderr=err,timeout=120,check=True)
pattern=re.compile(r'^(\S+)\s+(\d+)\s+(\d+\.\d+):\s+(\d+)\s+(\S+):\s*$')
def parse(path):
 samples=[]
 for chunk in path.read_text().split('\n\n'):
  lines=chunk.splitlines()
  if not lines:continue
  m=pattern.match(lines[0])
  if not m:continue
  comm,pid,stamp,period,event=m.groups();samples.append({'command':comm,'pid':int(pid),'time':stamp,'period':int(period),'event':event,'stack':lines[1:]})
 return samples
samples=parse(q/'physical-script.stdout');inline=parse(p/'script.stdout')
identity=lambda s:(s['command'],s['pid'],s['time'],s['period'],s['event'])
assert list(map(identity,samples))==list(map(identity,inline))
assert len(samples)==json.loads((p/'record.json').read_text())['actual_samples']
selected=[s for s in samples if s['pid']==child];assert selected
leaves=collections.Counter();counts=collections.Counter();inclusive=collections.Counter();inclusive_counts=collections.Counter()
for sample in selected:
 frames=[]
 for line in sample['stack']:
  fields=line.strip().split(None,1)
  if len(fields)==2:frames.append(fields[1].split('+0x',1)[0])
 leaf=frames[0] if frames else '[no stack]';leaves[leaf]+=sample['period'];counts[leaf]+=1
 for symbol in set(frames):inclusive[symbol]+=sample['period'];inclusive_counts[symbol]+=1
periods=sum(s['period'] for s in selected)
def top(c,n):return [{'symbol':k,'samples':n[k],'cycle_periods':v,'percent_sampled_cycles':100*v/periods} for k,v in c.most_common(30)]
result={'qualification':False,'source':'1a1a03fd7c414ed6cc14e01560a94170d8b3bec5','parent_pid':parent,'child_pid':child,'whole_command_samples':len(samples),'child_samples':len(selected),'child_cycle_periods':periods,'samples_by_pid':dict(collections.Counter(s['pid'] for s in samples)),'same_event_inline_physical_identities_equal':True,'physical_leaf_top':top(leaves,counts),'inclusive_overlapping_top':top(inclusive,inclusive_counts),'supervisor':end,'limitations':['One Linux ARM64 sampled diagnostic, no paired speedup or Darwin acceptance','PMU may omit other core types; no affinity pinned','Default perf clock not equated to product CLOCK_MONOTONIC; no cross-clock phase attribution','Physical and inline views are the same events; inclusive stacks overlap','New configured NANO_BUILD_CACHE does not establish every module/cache input was cold','Provider modules were not in the before/after hash set; runtime source/include/bin/lib were','Current profile does not establish original 10-second acceptance']}
(q/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');(q/'phases.json').write_text(json.dumps(phases,indent=2)+'\n');print(json.dumps(result,indent=2))
