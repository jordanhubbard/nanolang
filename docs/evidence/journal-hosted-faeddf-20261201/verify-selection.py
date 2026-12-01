from pathlib import Path
import subprocess,json,re,zipfile,hashlib
q=Path(__file__).parent;w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');head='faeddf3e1baa6804102c7fce94421ad8d021808c'
receipt=json.loads((q/'verification-final.json').read_text());assert receipt['head']==head
run=json.loads((q/'run.json').read_text());jobs=json.loads((q/'jobs.json').read_text());assert run['status']=='completed' and run['conclusion']=='success' and run['head_sha']==head
assert jobs['total_count']==len(jobs['jobs'])==5 and all(j['status']=='completed' and j['conclusion']=='success' for j in jobs['jobs'])
source=subprocess.check_output(['git','show',head+':tests/test_eval.c'],cwd=w).decode();main=source.split('int main(void) {',1)[1];expected=re.findall(r'^[ \t]*TEST\(([^)]+)\);',main,re.M);assert len(expected)==134
expected_tree=subprocess.check_output(['git','ls-tree','-r',head,'--','src','tests','Makefile.gnu','.github/workflows/parser-ownership.yml'],cwd=w)
rows=[]
for profile in receipt['profiles']:
 with zipfile.ZipFile(q/(profile['name']+'.zip')) as z:
  p='.test_output/parser-ownership/'
  assert z.read(p+'source-tree.txt')==expected_tree
  log=z.read(p+'interpreter.log').decode();actual=re.findall(r'^  Testing ([^.\n]+)\.\.\.',log,re.M);assert actual==expected
  arch={}
  for name in profile['images']:
   data=z.read(name)
   if profile['name'].startswith('parser-ownership-xcode'):
    assert data[:4]==bytes.fromhex('cffaedfe') and int.from_bytes(data[4:8],'little')==0x0100000c
    arch[name]='Mach-O64 ARM64'
   else:
    assert data[:6]==b'\x7fELF\x02\x01' and int.from_bytes(data[18:20],'little')==62
    arch[name]='ELF64 x86-64'
  rows.append({'profile':profile['name'],'eval_method_order_matches_source':True,'eval_method_count':len(actual),'exact_source_tree':True,'architectures':arch,'compiler':z.read(p+'compiler.txt').decode()})
(q/'selection-readback.json').write_text(json.dumps({'head':head,'run':run['id'],'profiles':rows,'release_acceptance':False},indent=2)+'\n');print('Exact original134-method order, source trees and50 native image architectures verified')
