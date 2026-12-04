"""I preserve my frozen census reader at explicit combined identities."""
from pathlib import Path
import ast,hashlib,os,subprocess,sys
REV = '82976a15ef0a19a47aa6b67f7c7a86c0a4f92217'
SOURCE = 'docs/evidence/current-copy-census-1298-20261203/read-census.py'
SHA = 'ce45b12818d2e5d3bde5aae439477c415202ad8a73edcc0137415e6646d70a17'
REPLACEMENTS = {'af4c62e10e2559c49494c393586d046fce39ca8d': '6da08eace402a19ebac72a3ea5d5fe3260b1d6a4', 'ci_run_current_copy_census.py': 'ci_run_combined_copy_census.py', 'ci_current_copy_census.py': 'ci_combined_copy_census.py', "f'current-copy-census-{os_name}-{PRODUCT}-{args.observer}'": "f'combined-copy-census-{os_name}-{PRODUCT}-{args.observer}'"}
COUNTS = {'af4c62e10e2559c49494c393586d046fce39ca8d': 1, 'ci_run_current_copy_census.py': 1, 'ci_current_copy_census.py': 3, "f'current-copy-census-{os_name}-{PRODUCT}-{args.observer}'": 1}
BINDINGS = {'--observer': 'b8cecb66be79dad89d25afa03fb301941776a5cd', '--run': '47280495612', '--job-id': '144864636361', '--platform': 'darwin', '--product': '6da08eace402a19ebac72a3ea5d5fe3260b1d6a4'}
options={'--archive','--metadata','--job','--repo','--out','--observer','--run','--job-id','--platform','--product'}
assert len(sys.argv)==1+2*len(options) and set(sys.argv[1::2])==options, 'I require each exact full option once.'
assert all(not value.startswith('--') for value in sys.argv[2::2])
assert '--repo' in sys.argv and '--out' in sys.argv
repo = Path(sys.argv[sys.argv.index('--repo') + 1])
out = Path(sys.argv[sys.argv.index('--out') + 1])
assert not os.path.lexists(out), 'I refuse an existing report.'
for flag,value in BINDINGS.items():
    assert sys.argv.count(flag) == 1 and sys.argv[sys.argv.index(flag) + 1] == value, 'I require my exact combined census identity: ' + flag
raw = subprocess.check_output(['git','show',REV+':'+SOURCE],cwd=repo)
assert hashlib.sha256(raw).hexdigest() == SHA
text = raw.decode()
for before,after in REPLACEMENTS.items():
    assert text.count(before) == COUNTS[before]
    text = text.replace(before,after)
publisher_source=subprocess.check_output(['git','show','b8cecb66be79dad89d25afa03fb301941776a5cd:docs/evidence/combined-private-reads-1298-20261203/read-stage2-packet.py'],cwd=repo)
assert hashlib.sha256(publisher_source).hexdigest()=='2fb3a17aa4dc85009c1f200860d121e32e0f6bb55c763b2227e5088323d265a6'
nodes=[node for node in ast.parse(publisher_source).body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in {'ExclusivePublication','publish_exclusive'}]
assert len(nodes)==2
publisher={'ast':ast}
exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-exclusive-publisher','exec'),publisher)
tree=ast.parse(text)
assertions=[ast.dump(node) for node in ast.walk(tree) if isinstance(node,ast.Assert)]
transform=publisher['ExclusivePublication']();tree=transform.visit(tree)
assert transform.count==1
assert assertions==[ast.dump(node) for node in ast.walk(tree) if isinstance(node,ast.Assert)]
exec(compile(ast.fix_missing_locations(tree),SOURCE,'exec'),{'__name__':'__main__','_publish_stage2_exclusive':publisher['publish_exclusive']})
