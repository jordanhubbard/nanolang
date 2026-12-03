"""I simulate my original pre-build assertions on real Git blobs only."""
import argparse,ast,hashlib,json,subprocess,types
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
base='a41113f04b02f658f866770323f91ae24994de39';head='944633283df4c37329014ece5716930c9b269d80';historical='c01f192b35ae33a84182469234cd248a7cbfcc11'
source=git('show',head+':scripts/qualify_short_record_names.py').decode();tree=ast.parse(source);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
allowed=ast.literal_eval(next(n.value for n in main.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='allowed' for t in n.targets)))
for n in ast.walk(main):
 if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='allowed' and n.func.attr=='update' and isinstance(n.args[0],ast.Set):allowed.update(ast.literal_eval(n.args[0]))
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='packed_observer_paths');scope={};exec(compile(ast.Module(body=[function],type_ignores=[]),'original-admission','exec'),scope)
def git_tree(ref):
 rows={}
 for item in git('ls-tree','-rz',ref).split(b'\0'):
  if item:
   meta,name=item.split(b'\t',1);rows[name.decode()]=meta.decode()
 return rows
old=git_tree(base);new=git_tree(head);past=git_tree(historical);allowed.update(scope['packed_observer_paths'](new))
changed=lambda other:sorted(n for n in old.keys()|other.keys() if old.get(n)!=other.get(n))
assertion=next(n for n in ast.walk(main) if isinstance(n,ast.Assert) and isinstance(n.test,ast.Call) and isinstance(n.test.func,ast.Name) and n.test.func.id=='all')
prefixes=('docs/evidence/short-record-names-1298-20261202/','docs/evidence/packed-record-copy-1298-20261203/','docs/evidence/current-packed-copy-1298-20261203/')
refused=[n for n in changed(new) if n not in allowed and not n.startswith(prefixes)]
projection=json.loads((a.out.parent/'approved-publication-projection.json').read_text());assert set(refused)==set(projection['entries']) and len(refused)==66
execute=lambda node,namespace:exec(compile(ast.Module(body=[node],type_ignores=[]),'unchanged-original-assertion','exec'),namespace)
execute(assertion,dict(changed=changed(past),allowed=allowed))
first_refused=False
try:execute(assertion,dict(changed=changed(new),allowed=allowed))
except AssertionError:first_refused=True
assert first_refused
execute(assertion,dict(changed=changed(new),allowed=allowed|set(projection['entries'])))
marker=b'# I validate private packed clones while retaining every public name-copy test.'
original_make=git('show',base+':Makefile.gnu');target=git('show',head+':Makefile.gnu').split(marker)
make_assert=next(n for n in ast.walk(main) if isinstance(n,ast.Assert) and ast.get_source_segment(source,n).startswith("assert target[0]"))
execute(make_assert,dict(target=target,original_make=original_make))
fixture='tests/test_release_publication.py';packed='tests/test_packed_record_copy.c'
names=['src/nanolang.h']+[n for n in new if n.startswith('tests/') and n!=packed]
missing=[n for n in names if n not in old];different=[n for n in names if n in old and old[n]!=new[n]]
assert missing==[fixture] and different==[] and fixture not in old
assert new[fixture]=='100644 blob be36641174eae130f4ef8e32db3bdf6c518d6700'
objects=sorted({new[n].split()[-1] for n in names})
raw=subprocess.check_output(['git','cat-file','--batch'],cwd=a.repo,input=''.join(oid+'\n' for oid in objects).encode());offset=0;bodies={}
for oid in objects:
 end=raw.index(b'\n',offset);fields=raw[offset:end].split();assert fields[:2]==[oid.encode(),b'blob'];size=int(fields[2]);body=raw[end+1:end+1+size];offset=end+size+2
 assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+body).hexdigest()==oid
 bodies[oid]=body
assert offset==len(raw)
class Root:
 def __init__(self,rows):self.rows=rows
 def __truediv__(self,name):return types.SimpleNamespace(read_bytes=lambda:bodies[self.rows[name].split()[-1]])
virtual=dict(old);virtual[fixture]=new[fixture]
loop=next(n for n in main.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='name' and isinstance(n.iter,ast.Name) and n.iter.id=='names')
execute(loop,dict(names=names,root=Root(new),sources={'baseline':Root(virtual)}))
report=dict(baseline=base,head=head,historical_head=historical,historical_original_admission_passed=True,head_original_admission_refused=True,exactly_66_publication_paths_refused=True,projection_extension_passes_same_original_assertion=True,original_make_prefix_assertion_passed=True,old_header_and_test_blobs_equal=len(names)-1,new_fixture_only_missing=fixture,new_fixture_git_blob='be36641174eae130f4ef8e32db3bdf6c518d6700',original_whole_test_loop_passes_with_only_additive_fixture_overlay=True,original_assertions_executed_without_modification=True,native_execution=False)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
