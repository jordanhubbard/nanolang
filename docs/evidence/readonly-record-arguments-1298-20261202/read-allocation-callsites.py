"""I read the retained Darwin sample and disassembly as data."""
from pathlib import Path
import collections,hashlib,json,re,sys,zipfile
archive=Path(sys.argv[1]);disassembly=Path(__file__).with_name('allocator-callsite-disassembly.txt').read_text()
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='3ea6ea645fb60b482779f23a8b26836af9d043d21f26d905b82ff8049459368c'
with zipfile.ZipFile(archive) as z:
 assert hashlib.sha256(z.read('bin/nanoc_c')).hexdigest()=='e64cbf8fd0732a6cbc74d1bfc7cf23288ea45f8ff12ef15773038d56fde1705e'
 text=z.read('.test_output/shadow-completion-diagnostic/dispatch-start.sample.txt').decode()
graph=text.split('Call graph:\n',1)[1].split('Total number in stack',1)[0];stack=[];nodes=[]
for line in graph.splitlines():
 m=re.match(r'^([ +!|:]*)\b(\d+) (.+)$',line)
 if not m:continue
 node=dict(depth=m.start(2),count=int(m.group(2)),description=m.group(3),children=[])
 while stack and stack[-1]['depth']>=node['depth']:stack.pop()
 if stack:stack[-1]['children'].append(node)
 node['path']=[n['description'] for n in stack]+[node['description']];nodes.append(node);stack.append(node)
counts=collections.Counter();total=0;runtime_bases=set()
for node in nodes:
 n=node['count']-sum(c['count'] for c in node['children']);assert n>=0;total+=n
 if n and 'libsystem_malloc' in node['description']:
  caller=next((p for p in reversed(node['path'][:-1]) if '(in nanoc_c)' in p),'')
  if caller.startswith('allocate_struct_carrier '):
   m=re.search(r'\+ (\d+)  \[(0x[0-9a-f]+)\]',caller);assert m,caller
   offset=int(m.group(1));runtime_bases.add(int(m.group(2),16)-offset);counts[offset]+=n
assert total==584 and sum(counts.values())==100 and len(runtime_bases)==1
base=int(re.search(r'\n([0-9a-f]+):',disassembly).group(1),16)
for offset in counts:
 address=base+offset-4
 line=next(s for s in disassembly.splitlines() if s.startswith(f'{address:x}:'))
 assert re.search(r'\bbl\s+',line) and 'symbol stub for: _malloc' in line
expected=json.loads(Path(__file__).with_name('allocator-callsite-readback.json').read_text())
assert {str(k):v for k,v in counts.items()}==expected['return_offset_counts']
assert base==int(expected['static_function_address'],16) and next(iter(runtime_bases))-base==int(expected['aslr_slide'],16)
print(json.dumps(dict(root_samples=total,allocator_leaf_samples=sum(counts.values()),return_offset_counts=dict(sorted(counts.items())),retained_binary_executed=False,qualification=False),indent=2))
