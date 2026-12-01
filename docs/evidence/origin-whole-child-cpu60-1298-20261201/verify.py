"""I recompute the retained sample attribution without executing a product."""
from pathlib import Path
import collections,gzip,hashlib,json,re
p=Path(__file__).resolve().parent
def raw(n):
    f=p/n
    return gzip.decompress(f.read_bytes()) if f.suffix=='.gz' else f.read_bytes()
def read(n):return json.loads(raw(n))
a=read('analysis.json');r=read('result.json');inv=read('invocation.json');g=read('guard.json')
assert r['terminal'] and r['exit_code']==0 and not r['command_timeout']
assert not r['observer_errors'] and r['output_complete'] and r['sampler_stopped']
assert g['equal'] and g['count']==5652
assert read('inputs-before.json.gz')==read('inputs-after.json.gz')
assert len(read('canonical.json.gz'))==inv['canonical_inputs']==4762
assert len(read('provider-source.json.gz'))==inv['provider_source_inputs']==875
assert inv['diagnostic_shadow_seconds']==60 and inv['outer_seconds']==300
assert inv['qualification'] is False and inv['original10_passed'] is False
assert read('calibration/control.json')['valid']
controls=read('controls/controls.json');assert [c['exit_code'] for c in controls]==[0,23,-9]
pattern=re.compile(r'^(\S+)\s+(\d+)\s+(\d+\.\d+):\s+(\d+)\s+(\S+):\s*$')
def parse(n):
    result=[]
    for chunk in raw(n).decode().split('\n\n'):
        lines=chunk.splitlines()
        if not lines:continue
        match=pattern.match(lines[0])
        if match:result.append((match.groups(),lines[1:]))
    return result
physical=parse('physical-script.stdout.gz');inline=parse('command/cpu-profile/script.stdout.gz')
assert [r[0] for r in physical]==[r[0] for r in inline]
assert len(physical)==r['cpu_profile']['actual_samples']==a['whole_command_samples']==4579
child=a['child_pid'];selected=[s for s in physical if int(s[0][1])==child]
assert len(selected)==a['child_samples']==594
periods=sum(int(s[0][3]) for s in selected);assert periods==a['child_cycle_periods']==29426019265
weights=collections.Counter();counts=collections.Counter()
for fields,stack in selected:
    frames=[line.strip().split(None,1)[1].split('+0x',1)[0] for line in stack if len(line.strip().split(None,1))==2]
    leaf=frames[0] if frames else '[no stack]';weights[leaf]+=int(fields[3]);counts[leaf]+=1
for row in a['physical_leaf_top']:
    symbol=row['symbol'];assert row['cycle_periods']==weights[symbol] and row['samples']==counts[symbol]
    assert abs(row['percent_sampled_cycles']-100*weights[symbol]/periods)<1e-9
phases=read('phases.json');end=next(x for x in phases if x['phase']=='supervisor-status')
assert end['pid']==r['pid'] and end['child_pid']==child and end['reaped'] and end['completed']
assert not end['parent_timeout'] and end['deadline_seconds']==60
assert next(x for x in phases if x['phase']=='report-returned')['value']==1
assert next(x for x in phases if x['phase']=='report-start')['value']==1139
identities=read('product-identities.json');assert not identities['errors']
assert any(x['pid']==child and x['uids']==[1000]*4 for x in identities['processes'])
assert read('private-data.json')['sha256']==r['cpu_profile']['data_sha256']
print(json.dumps({'verified':True,'child_samples':len(selected),'cycle_periods':periods,'qualification':False}))
