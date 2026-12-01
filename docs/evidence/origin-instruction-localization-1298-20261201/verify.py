"""I recompute leaf-offset attribution from the retained child sample stream."""
from pathlib import Path
import collections,gzip,json,re
p=Path(__file__).resolve().parent
profile=p.parent/'origin-whole-child-cpu60-1298-20261201'
def unpack(path):return gzip.decompress(path.read_bytes()).decode()
result=json.loads((p/'result.json').read_text());assert result['product_executions']==0 and result['qualification'] is False
prior=json.loads((profile/'analysis.json').read_text());assert prior['child_pid']==3315887
symbols={}
for line in unpack(p/'nm.stdout.gz').splitlines():
    fields=line.split()
    if len(fields)==4 and fields[2] in ('t','T'):symbols[fields[3]]=(int(fields[0],16),int(fields[1],16))
header=re.compile(r'^(\S+)\s+(\d+)\s+(\d+\.\d+):\s+(\d+)\s+(\S+):\s*$')
frame=re.compile(r'^\s*([0-9a-f]+) (.+?)\+0x([0-9a-f]+) \((.+)\)$')
weights=collections.defaultdict(collections.Counter);counts=collections.defaultdict(collections.Counter);biases=collections.defaultdict(set);child_count=child_periods=0
for chunk in unpack(profile/'physical-script.stdout.gz').split('\n\n'):
    lines=chunk.splitlines()
    if not lines:continue
    h=header.match(lines[0])
    if not h or int(h[2])!=3315887:continue
    child_count+=1;child_periods+=int(h[4]);f=frame.match(lines[1]) if len(lines)>1 else None
    if not f or f[2] not in result['targets']:continue
    name=f[2];assert f[4]==result['binary'];off=int(f[3],16);base,size=symbols[name];assert off<size
    weights[name][off]+=int(h[4]);counts[name][off]+=1;biases[name].add(int(f[1],16)-base-off)
assert child_count==result['child_samples']==594 and child_periods==result['child_cycle_periods']==29426019265
mapped={};current=None
for line in (p/'addr2line.stdout').read_text().splitlines():
    if re.fullmatch('0x[0-9a-f]+',line):current=int(line,16);mapped[current]=[]
    else:mapped[current].append(line)
for name,row in result['targets'].items():
    assert len(biases[name])==1 and sum(counts[name].values())==row['samples']
    assert sum(weights[name].values())==row['cycle_periods']
    assert len(row['offsets'])==len(weights[name])
    for offset in row['offsets']:
        off=int(offset['offset'],16);address=int(offset['address'],16)
        assert address==symbols[name][0]+off
        assert weights[name][off]==offset['cycle_periods'] and counts[name][off]==offset['samples']
        assert mapped[address]==offset['dwarf']
assert sum(counts['journal_new_handle'][off] for off in (0x334,0x2dc,0x2e0))==45
assert '69cf4:' in unpack(p/'objdump-journal_new_handle.stdout.gz')
print(json.dumps({'verified':True,'targets':len(result['targets']),'child_samples':child_count,'product_executions':0,'qualification':False}))
