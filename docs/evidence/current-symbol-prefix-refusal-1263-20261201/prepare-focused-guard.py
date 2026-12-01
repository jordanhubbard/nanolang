from pathlib import Path
import re,hashlib,json
q=Path(__file__).resolve().parent;text=(q/'candidate-output.c').read_text();first=re.search(r'^static .* nl_[A-Za-z0-9_]+\(.*;$',text,re.M);assert first
prefix=text[:first.start()];functions=[];records=[]
for name in ['nl_tc_global_prefix_clear','nl_tc_global_prefix_begin','nl_tc_global_prefix_last']:
 match=re.search(r'^static [^\n]*\b'+name+r'\([^\n]*\) \{',text,re.M);assert match
 start=match.start();i=match.end();depth=1;quote=None;escape=False
 while depth:
  ch=text[i]
  if quote:
   if escape:escape=False
   elif ch=='\\':escape=True
   elif ch==quote:quote=None
  elif ch in ['"',"'"]:quote=ch
  elif ch=='{':depth+=1
  elif ch=='}':depth-=1
  i+=1
 body=text[start:i]+'\n';assert body.endswith('}\n');functions.append(body);records.append({'name':name,'start_line':text[:start].count('\n')+1,'bytes':len(body.encode()),'sha256':hashlib.sha256(body.encode()).hexdigest()})
focused=prefix+'\n'+'\n'.join(functions);(q/'focused-emitted-prefix.c').write_text(focused)
old=(q/'emitted-key-guard.c').read_text();a=old.index('static int retained_fixture_entry');b=old.index('#include <assert.h>');driver=old[:a]+'#include "focused-emitted-prefix.c"\n'+old[b:]
main=text[text.index('int main(int argc, char **argv) {'):];names=re.findall(r'^\s*\(void\)(\w+);',main,re.M);names=[n for n in names if not n.startswith('nl_') and n not in ('argc','argv')];keep='\n'.join('    (void)'+n+';' for n in names);driver=driver.replace('    assert(argc == 2);',keep+'\n    assert(argc == 2);');(q/'emitted-key-focused.c').write_text(driver)
(q/'focused-source-proof.json').write_text(json.dumps({'generated_c_sha256':hashlib.sha256(text.encode()).hexdigest(),'runtime_prefix_sha256':hashlib.sha256(prefix.encode()).hexdigest(),'runtime_prefix_bytes':len(prefix.encode()),'functions':records,'function_bodies_verbatim':True,'full_fixture_entry_included':False,'vm_comparison':False},indent=2)+'\n')
controller=(q/'emitted-key-guard.py').read_text().replace('emitted-key-guard.c','emitted-key-focused.c').replace("q/'emitted-key-guard'","q/'emitted-key-focused'").replace('emitted-key-guard-result.json','emitted-key-focused-result.json').replace("'guard-'","'focused-'").replace("'guard-build'","'focused-build'");(q/'emitted-key-focused.py').write_text(controller)
