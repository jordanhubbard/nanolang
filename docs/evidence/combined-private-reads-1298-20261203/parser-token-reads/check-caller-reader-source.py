from pathlib import Path
import ast,collections,hashlib,json,types,subprocess
repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');base=repo/'docs/evidence/combined-private-reads-1298-20261203';e=base/'parser-token-reads';head='766c9c6534ece8baae4f1a6ea03940c74be142eb'
sha=lambda b:hashlib.sha256(b).hexdigest()
old=(base/'read-parser-focused-packets.py').read_text();new=(base/'read-parser-caller-focused-packets.py').read_text();proof=json.loads((e/'caller-reader-source-proof.json').read_text())
for row in proof['identity_substitutions']:
 assert old.count(row['before'])==row['count'];old=old.replace(row['before'],row['after'])
a=collections.Counter(ast.dump(n) for n in ast.walk(ast.parse(old)) if isinstance(n,ast.Assert));b=collections.Counter(ast.dump(n) for n in ast.walk(ast.parse(new)) if isinstance(n,ast.Assert));assert not(a-b) and sum(a.values())==198 and sum((b-a).values())==1 and 'CALLER_MANIFEST_PATH' in next(iter(b-a))
assert sha(new.encode())=='47aaa6fa2b9105973fb178b93fa694c92fb9cd97411e23123e21f52c9a5f9547'
git=lambda *args:subprocess.check_output(['git',*args],cwd=repo)
wrapper_path='docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/qualify-callers.py';manifest_path='docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/parser-query-inverse-dry-run.json'
wrapper=git('show',head+':'+wrapper_path);manifest=git('show',head+':'+manifest_path)
assert sha(wrapper)=='24ca5f490332714bb52e8ec062e3f5e93d4da8ec3e0a3000f32f77130cdeada4' and sha(manifest)=='271f790d623f7db80cb8c7072bde5294d81cc3c2d48a6d28db08336ecb1e56d2'
node,=[n for n in ast.parse(new).body if isinstance(n,ast.ClassDef) and n.name=='PinnedEvidencePath'];ns={'git':git,'HEAD':head};exec(compile(ast.Module(body=[node],type_ignores=[]),'reader-path-only','exec'),ns);F=ns['PinnedEvidencePath'];assert (F()/manifest_path).read_bytes()==manifest
controls=[]
for label,path in [('sibling','docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/sibling.json'),('dot-dot','docs/evidence/combined-private-reads-1298-20261203/parser-token-reads/../parser-token-reads/parser-query-inverse-dry-run.json')]:
 try:(F()/path).read_bytes()
 except AssertionError as error:assert str(error)=='I refuse CALLER_MANIFEST_PATH.';controls.append(label)
 else:raise AssertionError(label)
names={'sha','function','recover_parser','AdmitParser','controller_tree','admit_changes'};constants={'PARENT','SOURCE_PRODUCT','PARSER','BEFORE','AFTER','CONTROLLER','EVIDENCE','WORKFLOW','SELF','HEADERS'}
selected=[n for n in ast.parse(wrapper).body if (isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names) or (isinstance(n,ast.Assign) and all(isinstance(t,ast.Name) and t.id in constants for t in n.targets))]
scope={'ast':ast,'hashlib':hashlib,'json':json,'Path':types.SimpleNamespace(cwd=lambda:F())};exec(compile(ast.Module(body=selected,type_ignores=[]),'admission-only','exec'),scope)
before=git('show',scope['PARENT']+':src_nano/parser.nano');after=git('show',head+':src_nano/parser.nano');recovery=scope['recover_parser'](before,after);_,count=scope['controller_tree'](git('show',head+':scripts/ci_combined_private_reads.py'));assert count==125
report=dict(reader_sha256=sha(new.encode()),all_198_retargeted_assertion_AST_multiset_preserved=True,one_added_path_assertion=True,manifest_from_observer_git_sha256=sha(manifest),facade_positive=True,facade_refusals=controls,inverse_recovery=recovery,frozen_controller_assertions=125,native_execution=False,packet_data_read=False,accepted=False)
(e/'caller-reader-source-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
