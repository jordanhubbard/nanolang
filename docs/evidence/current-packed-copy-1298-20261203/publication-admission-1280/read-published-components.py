"""I retain every old component assertion and verify the one new shared overlay."""
import argparse,ast,contextlib,hashlib,io,json,subprocess,sys,tempfile,zipfile
from pathlib import Path
BASE='a41113f04b02f658f866770323f91ae24994de39'
FROZEN_PATH='docs/evidence/packed-record-copy-1298-20261203/read-components.py'
FROZEN_SHA='3c95336538db1c8a83a096455c0e6e0968902bc2645ee35065f2cf5c83816d27'
PUB='tests/test_release_publication.py'
PUB_BLOB='be36641174eae130f4ef8e32db3bdf6c518d6700'
PIN='893f316add84eb76561d2ddd36dd0ab740f5192dfd07df7c469da1a0823dd978'
p=argparse.ArgumentParser(description=__doc__)
for n in ['archive','metadata','job','repo','out']:p.add_argument('--'+n,type=Path,required=True)
p.add_argument('--head',required=True);p.add_argument('--run',type=int,required=True)
p.add_argument('--compiler',choices=['gcc','clang'],required=True);p.add_argument('--profile',choices=['normal','san'],required=True);a=p.parse_args()
git=lambda *v:subprocess.check_output(['git',*v],cwd=a.repo)
sha=lambda raw:hashlib.sha256(raw).hexdigest()
job=json.loads(a.job.read_text());meta=json.loads(a.metadata.read_text())
assert job['run_id']==meta['workflow_run']['id']==a.run and job['head_sha']==meta['workflow_run']['head_sha']==a.head
assert job['status']=='completed' and job['conclusion']=='success' and job['name']=='My packed record copies ('+a.compiler+', '+a.profile+')'
original=git('show',BASE+':'+FROZEN_PATH);assert sha(original)==FROZEN_SHA
text=original.decode();substitutions={'bbf6c08a4fcf22a5f8f217490aa28b2beba6b3f4':a.head,'5cc975383194a87e8c5ffd660c1195cf45b29121':BASE,'47012220241':str(a.run)}
for before,after in substitutions.items():assert text.count(before)==1;text=text.replace(before,after)
tree=ast.parse(text);before_assertions=[ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Assert)]
class SharedFixture(ast.NodeTransformer):
 count=0
 def visit_Compare(self,node):
  if isinstance(node.left,ast.Name) and node.left.id=='rel' and len(node.ops)==1 and isinstance(node.ops[0],ast.In) and len(node.comparators)==1 and isinstance(node.comparators[0],ast.List) and ast.literal_eval(node.comparators[0])==['Makefile.gnu','tests/test_packed_record_copy.c']:
   self.count+=1;node.comparators[0].elts.append(ast.Constant(PUB))
  return self.generic_visit(node)
transform=SharedFixture();tree=transform.visit(tree);assert transform.count==1
assert before_assertions==[ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Assert)]
helper_path='docs/evidence/compound-list-portable-1322-20261202/readback.py';helper=git('show',BASE+':'+helper_path)
with tempfile.TemporaryDirectory(prefix='publication-component-reader-',dir=a.archive.parent) as d:
 root=Path(d);legacy=root/'evidence/packed-record-copy-1298-20261203';legacy.mkdir(parents=True);image=root/'evidence/compound-list-portable-1322-20261202';image.mkdir();(image/'readback.py').write_bytes(helper)
 output=root/'withheld.json';saved=sys.argv
 try:
  sys.argv=[FROZEN_PATH,'--archive',str(a.archive.resolve()),'--metadata',str(a.metadata.resolve()),'--compiler',a.compiler,'--profile',a.profile,'--repo',str(a.repo.resolve()),'--output',str(output)]
  with contextlib.redirect_stdout(io.StringIO()):exec(compile(ast.fix_missing_locations(tree),FROZEN_PATH,'exec'),{'__name__':'frozen_published_component','__file__':str(legacy/'read-components.py')})
 finally:sys.argv=saved
 report=json.loads(output.read_text())
 assert report['accepted_component'] and not report['release_accepted']
 assert (image/'readback.py').read_bytes()==helper
with zipfile.ZipFile(a.archive) as z:
 load=lambda n:json.loads(z.read(n));overlay=load('publication-overlay.json');before=load('sources-before.json');after=load('sources-after.json');commands=load('commands.json')
 assert overlay['active'] and overlay['projection_sha256']==PIN and overlay['preexisting_header_and_test_equality_count']==2350 and overlay['original_tests_unchanged_excludes_additive_fixture']
 fixture=overlay['copied_fixture'];body=git('show',a.head+':'+PUB)
 assert hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()==PUB_BLOB
 assert fixture==dict(fixture=PUB,git_blob=PUB_BLOB,sha256=sha(body),bytes=len(body),baseline_old_absent=True,baseline_tracked_absent=True,source_regular=True,destination_exclusively_created=True)
 assert git('ls-tree',BASE,'--',PUB)==b''
 assert before==after
 for role in ['baseline','candidate','disabled']:
  root=Path(next(r['cwd'] for r in commands if r['role']==role));assert before[role][str(root/PUB)]==sha(body)
 empty={role:[] for role in ['baseline','candidate','disabled']}
 assert load('publication-bytecode-before.json')==load('publication-bytecode-after.json')==empty
 current=ast.parse(git('show',a.head+':scripts/qualify_short_record_names.py').decode())
 projection=next(ast.literal_eval(n.value) for n in current.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PUBLICATION_PROJECTION' for t in n.targets))
 assert len(projection)==66 and sha(json.dumps(projection,sort_keys=True,separators=(',',':')).encode())==PIN
 paths=list(projection);prefix='docs/evidence/publication-handoff-1280-20261202/'
 selected={}
 for row in git('ls-tree','-rz',a.head,'--',*paths,prefix.rstrip('/')).split(b'\0'):
  if row:
   identity,name=row.split(b'\t',1);selected[name.decode()]=identity.decode()
 assert selected==projection
 assert git('ls-tree',a.head,'--','.github/workflows/packed-record-copy.yml').split()[2].decode()=='e06d99668f436639967e525d0e30a5270cfa023e'
report.update(job=job['id'],frozen_reader_revision=BASE,frozen_reader_sha256=FROZEN_SHA,frozen_assertions_retained=len(before_assertions),only_additive_baseline_overlay_branch=True,publication_projection_verified=True,preexisting_header_and_test_equality_count=2350,publication_fixture_pinned=True,publication_bytecode_checkpoints_empty=True,release_accepted=False,native_product_execution=False)
a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
