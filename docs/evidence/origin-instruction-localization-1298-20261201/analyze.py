"""I map retained supervised-child leaf offsets to the exact ELF and DWARF."""
from pathlib import Path
import collections,hashlib,json,re,subprocess
q=Path(__file__).resolve().parent;r=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/origin-whole-child-cpu60-1298-20261201');inv=json.loads((r/'invocation.json').read_text());binary=Path(inv['argv'][0]);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(binary)==inv['image_sha256'];before=sha(binary)
tools={n:Path('/usr/bin/'+n).resolve() for n in ('nm','addr2line','objdump')};tool_hashes={n:sha(p) for n,p in tools.items()};commands=[]
def command(label,argv,input=None):
 done=subprocess.run(list(map(str,argv)),input=input,capture_output=True,text=True,timeout=60);(q/(label+'.stdout')).write_text(done.stdout);(q/(label+'.stderr')).write_text(done.stderr);commands.append({'label':label,'argv':list(map(str,argv)),'exit_code':done.returncode});assert done.returncode==0;return done.stdout
nm=command('nm',[tools['nm'],'-n','-S','--defined-only',binary]);symbols=collections.defaultdict(list)
for line in nm.splitlines():
 fields=line.split()
 if len(fields)==4 and fields[2] in ['t','T']:symbols[fields[3]].append((int(fields[0],16),int(fields[1],16)))
header=re.compile(r'^(\S+)\s+(\d+)\s+(\d+\.\d+):\s+(\d+)\s+(\S+):\s*$');frame=re.compile(r'^\s*([0-9a-f]+) (.+?)\+0x([0-9a-f]+) \((.+)\)$');samples=[]
for chunk in (r/'physical-script.stdout').read_text().split('\n\n'):
 lines=chunk.splitlines()
 if not lines:continue
 m=header.match(lines[0])
 if not m or int(m[2])!=3315887:continue
 frames=[]
 for line in lines[1:]:
  f=frame.match(line)
  if f:frames.append({'ip':f[1],'symbol':f[2],'offset':int(f[3],16),'dso':f[4]})
 samples.append({'period':int(m[4]),'time':m[3],'frames':frames,'raw_stack':lines[1:]})
assert len(samples)==594 and sum(s['period'] for s in samples)==29426019265
# A missing or non-symbol leaf must never promote its caller to a leaf.
for s in samples:
 first=frame.match(s['raw_stack'][0]) if s['raw_stack'] else None
 s['leaf']=None if first is None else {'ip':first[1],'symbol':first[2],'offset':int(first[3],16),'dso':first[4]}
targets=['journal_new_handle','eval_expression_impl','gc_alloc','gc_is_managed','symbol_lookup'];addresses={};selected={}
for name in targets:
 assert len(symbols[name])==1,name
 base,size=symbols[name][0];subset=[s for s in samples if s['leaf'] and s['leaf']['symbol']==name and s['leaf']['dso']==str(binary)];assert subset
 for s in subset:
  assert s['leaf']['offset']<size
  addresses[base+s['leaf']['offset']]=(name,s['leaf']['offset'])
 selected[name]=subset
text=command('addr2line',[tools['addr2line'],'-a','-f','-i','-e',binary],''.join(hex(a)+'\n' for a in sorted(addresses)));mapped={};current=None
for line in text.splitlines():
 if re.fullmatch('0x[0-9a-f]+',line):current=int(line,16);mapped[current]=[]
 else:mapped[current].append(line)
assert set(mapped)==set(addresses)
prior=json.loads((r/'analysis.json').read_text());prior_leaves={row['symbol']:row for row in prior['physical_leaf_top']}
for name,subset in selected.items():
 assert len(subset)==prior_leaves[name]['samples']
 assert sum(row['period'] for row in subset)==prior_leaves[name]['cycle_periods']
 biases={int(row['leaf']['ip'],16)-symbols[name][0][0]-row['leaf']['offset'] for row in subset}
 assert len(biases)==1
report={}
for name,subset in selected.items():
 base,size=symbols[name][0];offsets=collections.Counter();counts=collections.Counter();callers=collections.Counter();caller_counts=collections.Counter();lines=collections.Counter()
 for s in subset:
  off=s['leaf']['offset'];offsets[off]+=s['period'];counts[off]+=1;location=tuple(mapped[base+off]);lines[location]+=s['period']
  caller=s['raw_stack'][1].strip() if len(s['raw_stack'])>1 else '[missing]';caller=re.sub(r'^[0-9a-f]+ ','',caller);callers[caller]+=s['period'];caller_counts[caller]+=1
 report[name]={'samples':len(subset),'cycle_periods':sum(s['period'] for s in subset),'offsets':[{'offset':hex(off),'address':hex(base+off),'cycle_periods':weight,'samples':counts[off],'dwarf':mapped[base+off]} for off,weight in offsets.most_common()],'callers':[{'frame':caller,'cycle_periods':weight,'samples':caller_counts[caller]} for caller,weight in callers.most_common()],'locations':[{'dwarf':list(loc),'cycle_periods':weight} for loc,weight in lines.most_common()]}
 command('objdump-'+name,[tools['objdump'],'-d','-l','--disassemble='+name,binary])
assert sha(binary)==before
assert {n:sha(p) for n,p in tools.items()}==tool_hashes
(q/'result.json').write_text(json.dumps({'qualification':False,'product_executions':0,'source':inv['source'],'binary':str(binary),'binary_sha256':before,'tools':{n:{'path':str(tools[n]),'sha256':h} for n,h in tool_hashes.items()},'commands':commands,'child_samples':594,'child_cycle_periods':29426019265,'targets':report,'limitations':['Sample skid can attribute stalls to a nearby instruction; no exclusive instruction latency','DWARF optimized inline locations can be approximate','Immediate callers can be absent/truncated; leaf roles are preserved','One user-only ARM PMU profile, not cross-host timing or acceptance']},indent=2)+'\n')
for name,row in report.items():print(name,row['samples'],json.dumps(row['offsets'][:5]))
