"""I count exclusive sampled leaves in my independently accepted body packet."""
import argparse,collections,hashlib,json,re,subprocess,zipfile
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
for name in ['archive','repo','out']:parser.add_argument('--'+name,type=Path,required=True)
a=parser.parse_args()
sha=lambda raw:hashlib.sha256(raw).hexdigest()
assert sha(a.archive.read_bytes())=='8d2e84c4b476a9c0cdec245c408608f9aa566a9c84d67ee86a1193e5b4f2b9fb'
with zipfile.ZipFile(a.archive) as z:
 assert z.testzip() is None
 raw=z.read('dispatch-start.sample.txt')
text=raw.decode().split('Call graph:\n',1)[1].split('\nTotal number in stack',1)[0]
nodes=[];stack=[]
for line in text.splitlines():
 match=re.match(r'^([ +!:|]*)(\d+) (.+?)(?:  \(in |$)',line)
 if not match:continue
 node=dict(depth=len(match[1]),count=int(match[2]),name=match[3],children=0,parent=None)
 while stack and stack[-1]['depth']>=node['depth']:stack.pop()
 if stack:node['parent']=stack[-1];stack[-1]['children']+=node['count']
 nodes.append(node);stack.append(node)
leaves=collections.Counter();callers=collections.Counter()
for node in nodes:
 own=node['count']-node['children'];assert own>=0
 if own:
  leaves[node['name']]+=own
  if 'strcmp' in node['name']:callers[node['parent']['name'] if node['parent'] else 'ROOT']+=own
assert sum(leaves.values())==658 and sum(callers.values())==96 and callers['builtin_is_array_operation']==14
report=dict(provider_run=47181098539,provider_artifact=15760994531,zip_sha256=sha(a.archive.read_bytes()),sample_sha256=sha(raw),exclusive_samples=sum(leaves.values()),strcmp_exclusive_samples=sum(callers.values()),strcmp_callers=dict(callers),selected_classifier_samples=callers['builtin_is_array_operation'],limits='I count exclusive sampled leaves, not function invocations or wall time. This profile uses08e; the classifier source is identical at independent baselinec01. I infer no speedup.')
for revision in ['08e38a2a83a6981ababd0f587c5d19676a07e0c6','c01f192b35ae33a84182469234cd248a7cbfcc11']:
 report[revision]=sha(subprocess.check_output(['git','show',revision+':src/builtins_registry.c'],cwd=a.repo))
assert report['08e38a2a83a6981ababd0f587c5d19676a07e0c6']==report['c01f192b35ae33a84182469234cd248a7cbfcc11']
a.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
