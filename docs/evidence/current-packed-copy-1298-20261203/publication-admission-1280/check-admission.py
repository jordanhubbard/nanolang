"""I exercise my actual admission helpers and preserve every original AST node."""
import argparse,ast,collections,copy,hashlib,json,subprocess,tempfile
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
old_source=git('show','944633283df4c37329014ece5716930c9b269d80:scripts/qualify_short_record_names.py').decode();new_source=(a.repo/'scripts/qualify_short_record_names.py').read_text();old_ast=ast.parse(old_source);new_ast=ast.parse(new_source)
helpers={'publication_paths','publication_test_overlay','publication_guard_paths'}
class OriginalOnly(ast.NodeTransformer):
 def visit_FunctionDef(self,node):
  if node.name in helpers:return None
  return self.generic_visit(node)
 def visit_Assign(self,node):
  names=[n.id for n in node.targets if isinstance(n,ast.Name)]
  if any(n.startswith('PUBLICATION_') for n in names) or names in [['publication'],['publication_overlay']]:return None
  return self.generic_visit(node)
 def visit_Expr(self,node):
  value=node.value
  if isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute) and isinstance(value.func.value,ast.Name) and value.func.value.id=='allowed' and value.func.attr=='update' and len(value.args)==1 and isinstance(value.args[0],ast.Name) and value.args[0].id=='publication':return None
  return self.generic_visit(node)
 def visit_If(self,node):
  if isinstance(node.test,ast.Name) and node.test.id=='publication':return None
  return self.generic_visit(node)
 def visit_AugAssign(self,node):
  if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='publication_guard_paths':return None
  return self.generic_visit(node)
recovered=OriginalOnly().visit(copy.deepcopy(new_ast))
assert ast.dump(recovered)==ast.dump(old_ast)
namespace={'Path':Path,'hashlib':hashlib,'json':json}
selected=[n for n in new_ast.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id.startswith('PUBLICATION_') for t in n.targets) or isinstance(n,ast.FunctionDef) and n.name in helpers|{'packed_observer_paths'}]
exec(compile(ast.Module(body=selected,type_ignores=[]),'real-admission-helpers','exec'),namespace)
proof=json.loads((a.out.parent/'approved-publication-projection.json').read_text());assert namespace['PUBLICATION_PROJECTION']==proof['entries'];assert hashlib.sha256(json.dumps(proof['entries'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==namespace['PUBLICATION_PROJECTION_SHA256']==proof['sha256']
main=next(n for n in old_ast.body if isinstance(n,ast.FunctionDef) and n.name=='main')
allowed=ast.literal_eval(next(n.value for n in main.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='allowed' for t in n.targets)))
for n in ast.walk(main):
 if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='allowed' and n.func.attr=='update' and isinstance(n.args[0],ast.Set):allowed.update(ast.literal_eval(n.args[0]))
whole=next(n for n in main.body if isinstance(n,ast.Assert) and isinstance(n.test,ast.Call) and isinstance(n.test.func,ast.Name) and n.test.func.id=='all')
after=next(n for n in ast.walk(main) if isinstance(n,ast.Assert) and any(isinstance(v,ast.Name) and v.id=='guards' for v in ast.walk(n)))
def tree(ref):
 result={}
 for row in git('ls-tree','-rz',ref).split(b'\0'):
  if row:
   meta,name=row.split(b'\t',1);result[name.decode()]=meta.decode()
 return result
base=tree('a41113f04b02f658f866770323f91ae24994de39');head=tree('944633283df4c37329014ece5716930c9b269d80');past=tree('c01f192b35ae33a84182469234cd248a7cbfcc11')
# I retain all changed keys and the complete publication subtree; other unchanged keys cannot affect either predicate.
keys={n for n in base.keys()|head.keys()|past.keys() if base.get(n)!=head.get(n) or base.get(n)!=past.get(n)}|set(proof['entries'])|{'.github/workflows/packed-record-copy.yml','src/lexer.c'}
base={n:v for n,v in base.items() if n in keys};head={n:v for n,v in head.items() if n in keys};past={n:v for n,v in past.items() if n in keys}
allowed.update(namespace['packed_observer_paths'](head));checks=[]
def admit(new,packed=True,old=None):
 old=base if old is None else old
 changed=sorted(n for n in old.keys()|new.keys() if old.get(n)!=new.get(n))
 paths=namespace['publication_paths'](old,new,changed,packed)
 exec(compile(ast.Module(body=[whole],type_ignores=[]),'unchanged-whole-source-assert','exec'),dict(changed=changed,allowed=allowed|paths))
 return paths
def refuse(label,call):
 try:call()
 except (AssertionError,FileExistsError):checks.append(dict(case=label,refused=True))
 else:raise AssertionError(label)
assert admit(past)==set();checks.append(dict(case='historical-c01',passed=True))
assert admit(head)==set(proof['entries']);checks.append(dict(case='reviewed-944',passed=True))
workflow=json.loads((a.out.parent/'workflow-boundary.json').read_text());modified=dict(head);modified['.github/workflows/packed-record-copy.yml']='100644 blob '+workflow['new_blob'];assert admit(modified)==set(proof['entries']);checks.append(dict(case='reviewed-branch-list-workflow',passed=True))
for name,identity in proof['entries'].items():
 mutated=dict(head);del mutated[name];refuse('delete:'+name,lambda m=mutated:admit(m))
 mutated=dict(head);mutated[name]=identity.rsplit(' ',1)[0]+' '+'0'*40;refuse('blob:'+name,lambda m=mutated:admit(m))
 for mode in [('100644' if identity.startswith('100755 ') else '100755'),'120000']:
  mutated=dict(head);mutated[name]=mode+' '+identity.split(' ',1)[1];refuse('mode-'+mode+':'+name,lambda m=mutated:admit(m))
for name in ['docs/evidence/publication-handoff-1280-20261202/extra.json','skills/releasing/extra.py','.github/workflows/release-publication-extra.yml']:
 mutated=dict(head);mutated[name]='100644 blob '+'1'*40;refuse('extra:'+name,lambda m=mutated:admit(m))
for selected_names in [[namespace['PUBLICATION_TEST']],['scripts/release.sh'],[n for n in proof['entries'] if n.startswith(namespace['PUBLICATION_EVIDENCE_PREFIX'])]]:
 mutated=dict(past)
 for name in selected_names:mutated[name]=head[name]
 refuse('partial:'+selected_names[0],lambda m=mutated:admit(m))
mutated=dict(head);mutated['src/lexer.c']='100644 blob '+'2'*40;refuse('unrelated-source',lambda:admit(mutated))
refuse('non-packed',lambda:admit(head,False))
old=dict(base);old[namespace['PUBLICATION_TEST']]=head[namespace['PUBLICATION_TEST']];refuse('introduced-member-in-old',lambda:admit(head,old=old))
pin=namespace['PUBLICATION_PROJECTION_SHA256'];namespace['PUBLICATION_PROJECTION_SHA256']='0'*64;refuse('tampered-pin',lambda:admit(head));namespace['PUBLICATION_PROJECTION_SHA256']=pin
mutated=dict(head);mutated['.github/workflows/packed-record-copy.yml']='100644 blob '+'3'*40;refuse('unreviewed-workflow',lambda:admit(mutated))
evidence=next(n for n in proof['entries'] if n.startswith(namespace['PUBLICATION_EVIDENCE_PREFIX']))
mutated=dict(head);mutated[evidence+'.renamed']=mutated.pop(evidence);refuse('renamed-evidence',lambda:admit(mutated))
projection=namespace['PUBLICATION_PROJECTION'];tampered=dict(projection);tampered[namespace['PUBLICATION_TEST']]='100644 blob '+'4'*40
namespace['PUBLICATION_PROJECTION']=tampered;refuse('tampered-embedded-projection',lambda:admit(head));namespace['PUBLICATION_PROJECTION']=projection
mutated=dict(head);mutated['.github/workflows/packed-record-copy.yml']='100755 '+head['.github/workflows/packed-record-copy.yml'].split(' ',1)[1];refuse('unreviewed-workflow-mode',lambda:admit(mutated))
fixture=namespace['PUBLICATION_TEST'];raw=git('show','944633283df4c37329014ece5716930c9b269d80:'+fixture)
with tempfile.TemporaryDirectory(prefix='publication-copy-',dir=a.out.parent) as temporary:
 root=Path(temporary)/'root';(root/'tests').mkdir(parents=True);(root/fixture).write_bytes(raw)
 counter=0
 def baseline():
  global counter
  counter+=1;path=Path(temporary)/('baseline'+str(counter));(path/'tests').mkdir(parents=True);return path
 dest=baseline();receipt=namespace['publication_test_overlay'](root,dest,base,set(base));assert (dest/fixture).read_bytes()==raw and receipt['git_blob']==namespace['PUBLICATION_TEST_BLOB'];checks.append(dict(case='exclusive-copy',passed=True))
 guarded=namespace['publication_guard_paths'](dest,'baseline',True);assert guarded==[dest/fixture]
 assert namespace['publication_guard_paths'](dest,'candidate',True)==[] and namespace['publication_guard_paths'](dest,'baseline',False)==[]
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();guards={'baseline':{str(p):sha(p) for p in guarded}}
 def after_guard():
  assignment=next(n for n in ast.walk(main) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='after' for t in n.targets))
  exec(compile(ast.Module(body=[assignment,after],type_ignores=[]),'unchanged-final-guard','exec'),dict(guards=guards,sha=sha,Path=Path))
 after_guard();(dest/fixture).write_bytes(raw+b'\n# synthetic mutation\n');refuse('copied-fixture-after-mutation',after_guard)
 dest=baseline();(dest/fixture).write_bytes(b'previous');refuse('existing-destination-file',lambda:namespace['publication_test_overlay'](root,dest,base,set(base)));assert (dest/fixture).read_bytes()==b'previous'
 dest=baseline();(dest/fixture).symlink_to(dest/'missing');refuse('existing-dangling-symlink',lambda:namespace['publication_test_overlay'](root,dest,base,set(base)));assert (dest/fixture).is_symlink()
 dest=baseline();refuse('tracked-destination',lambda:namespace['publication_test_overlay'](root,dest,base,{fixture}))
 (root/fixture).write_bytes(raw+b'\n');dest=baseline();refuse('wrong-source-blob',lambda:namespace['publication_test_overlay'](root,dest,base,set(base)));assert not (dest/fixture).exists()
 (root/fixture).unlink();(root/fixture).symlink_to(a.repo/fixture);dest=baseline();refuse('symlink-source',lambda:namespace['publication_test_overlay'](root,dest,base,set(base)))
for name,expected in [('old_blob',git('show','944633283df4c37329014ece5716930c9b269d80:.github/workflows/packed-record-copy.yml')),('new_blob',(a.repo/'.github/workflows/packed-record-copy.yml').read_bytes())]:
 actual=subprocess.check_output(['git','hash-object','--stdin'],cwd=a.repo,input=expected).decode().strip();assert actual==workflow[name]
report=dict(checks=checks,total_checks=len(checks),original_module_ast_recovered_exactly=True,original_assertions_targets_budgets_and_guards_unchanged=True,projection_entries=66,projection_sha256=pin,source_copy_receipt=receipt,workflow_blobs_verified_with_git=True,native_execution=False)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='checks'}))
