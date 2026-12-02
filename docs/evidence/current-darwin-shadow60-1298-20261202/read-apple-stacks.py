"""I count retained Apple call-graph samples, never CPU seconds or allocations."""
from pathlib import Path
import collections,json,re,sys,zipfile

def read(text):
    graph=text.split('Call graph:\n',1)[1].split('Total number in stack',1)[0]
    roots=[];stack=[];nodes=[]
    for line in graph.splitlines():
        match=re.match(r'^([ +!|:]*)\b(\d+) (.+)$',line)
        if not match:continue
        depth=match.start(2);node=dict(depth=depth,count=int(match.group(2)),description=match.group(3),children=[])
        while stack and stack[-1]['depth']>=depth:stack.pop()
        if stack:stack[-1]['children'].append(node)
        else:roots.append(node)
        node['path']=[n['description'] for n in stack]+[node['description']]
        stack.append(node);nodes.append(node)
    leaves=[];totals=collections.Counter();allocators=collections.Counter()
    for node in nodes:
        exclusive=node['count']-sum(c['count'] for c in node['children']);assert exclusive>=0
        if not exclusive:continue
        leaves.append(dict(samples=exclusive,path=node['path']))
        totals[node['description'].split(' + ')[0]]+=exclusive
        if 'libsystem_malloc' in node['description']:
            caller=next((p for p in reversed(node['path'][:-1]) if '(in nanoc_c)' in p),'no owned caller')
            allocators[caller.split(' + ')[0]]+=exclusive
    root_samples=sum(n['count'] for n in roots);assert sum(n['samples'] for n in leaves)==root_samples
    return dict(root_samples=root_samples,exclusive_count_sum=sum(n['samples'] for n in leaves),top_leaves=totals.most_common(15),
                allocator_owned_callers=allocators.most_common(15),top_paths=sorted(leaves,key=lambda n:-n['samples'])[:20],
                limits='I count observed stack samples. I infer no exclusive CPU seconds, allocation counts or paired speedup.')

if __name__=='__main__':
    with zipfile.ZipFile(Path(sys.argv[1])) as archive:
        result={phase:read(archive.read('.test_output/shadow-completion-diagnostic/'+phase+'.sample.txt').decode())
                for phase in ['dispatch-start','report-returned']}
    print(json.dumps(result,indent=2))
