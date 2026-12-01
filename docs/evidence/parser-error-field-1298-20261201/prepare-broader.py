from pathlib import Path
import re,subprocess,tarfile,shutil,json,hashlib,difflib
w=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/worktrees/default-shadow-1266-20261130');a=Path(__file__).parent;q=a.parent/'parser-error-production-fields-1298-20261201';q.mkdir();r=q/'source';r.mkdir();ref='faeddf3e1baa6804102c7fce94421ad8d021808c'
names=[x for x in subprocess.check_output(['git','ls-tree','--name-only',ref],cwd=w,text=True).splitlines() if x!='docs']
p=subprocess.Popen(['git','archive',ref,*names],cwd=w,stdout=subprocess.PIPE)
with tarfile.open(fileobj=p.stdout,mode='r|') as t:t.extractall(r,filter='data')
assert p.wait()==0
f=r/'src_nano/parser.nano';s=f.read_text();spans=[]
tokens=re.compile(r'"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27|/\*.*?\*/|//[^\n]*|\#[^\n]*|[{}]',re.S)
for m in re.finditer(r'^shadow\s+\w+\s*\{',s,re.M):
 depth=1
 for t in tokens.finditer(s,m.end()):
  if t.group()=='{':depth+=1
  if t.group()=='}':depth-=1
  if depth==0:spans.append((m.start(),t.end()));break
 else:raise ValueError('unclosed shadow')
assert len(spans)==len(re.findall(r'^shadow\s+',s,re.M))
changes=[]
for m in re.finditer(r'\(parser_has_error ([A-Za-z_][A-Za-z_0-9]*)\)',s):
 if not any(start<=m.start()<end for start,end in spans):changes.append(m)
new=s
for m in reversed(changes):new=new[:m.start()]+m[1]+'.has_error'+new[m.end():]
# Independently reconstruct all shadow sections in new text and compare bytes in order.
def sections(text):
 result=[]
 for m in re.finditer(r'^shadow\s+\w+\s*\{',text,re.M):
  depth=1
  for t in tokens.finditer(text,m.end()):
   if t.group()=='{':depth+=1
   if t.group()=='}':depth-=1
   if depth==0:result.append(text[m.start():t.end()]);break
 return result
assert sections(s)==sections(new);assert s.count('\n')==new.count('\n');f.write_text(new)
(q/'candidate.diff').write_text(''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True),fromfile='a/src_nano/parser.nano',tofile='b/src_nano/parser.nano')))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['bin','lib']:shutil.copytree(a/'source'/name,r/name)
for name in ['output','tmp','source/obj/module_cache']:(q/name).mkdir(parents=True,exist_ok=True)
setup=json.loads((a/'setup.json').read_text());setup.update(parser_after=sha(f),only_product_change=str(len(changes))+' simple-variable production getter calls; all '+str(len(spans))+' shadow sections byte-identical',initial_full_export=None)
(q/'setup.json').write_text(json.dumps(setup,indent=2)+'\n');(q/'shadow-preservation.json').write_text(json.dumps({'sections':len(spans),'equal':True,'production_substitutions':len(changes),'line_count_equal':True,'original_shadow_sha256':hashlib.sha256('\0'.join(sections(s)).encode()).hexdigest(),'candidate_shadow_sha256':hashlib.sha256('\0'.join(sections(new)).encode()).hexdigest()},indent=2)+'\n')
for n in ['run.py','worker.json','restored-providers.json']:shutil.copy2(a/n,q/n)
worker=json.loads((q/'worker.json').read_text());worker['expires']='2026-12-01T09:05:21.433141532Z';(q/'worker.json').write_text(json.dumps(worker,indent=2)+'\n')
print(json.loads((q/'shadow-preservation.json').read_text()));print(q)
