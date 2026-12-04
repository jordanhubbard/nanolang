"""I verify my refused CPU window without accepting a stack observation."""
import ast,hashlib,json,os,subprocess,sys
from pathlib import Path
os.environ['GIT_NO_REPLACE_OBJECTS']='1'
if sys.flags.optimize:raise RuntimeError('I require enabled reader assertions.')
options={'--archive','--metadata','--job','--provider-archive','--repo','--out'}
values=sys.argv[1:]
assert values.count('--refused-window')==1
values.remove('--refused-window')
assert len(values)==12 and set(values[::2])==options and all(values[::2].count(k)==1 for k in options)
assert all(not value.startswith('--') for value in values[1::2])
arguments=dict(zip(values[::2],values[1::2]));repo=Path(arguments['--repo']);out=Path(arguments['--out'])
assert not os.path.lexists(out)
git=lambda spec:subprocess.check_output(['git','show',spec],cwd=repo)
source=git('4f9d3994785e5f86298211ba5fc2f0d6cd3e28fb:docs/evidence/private-value-cpu-1298-20261203/read-body-packet.py')
assert hashlib.sha256(source).hexdigest()=='9bb563d29e5c6294cada8d3b9f6e475b9407f9ba1265591ef89d3c8e82ca2564'
REPLACEMENTS={'08e38a2a83a6981ababd0f587c5d19676a07e0c6': '0f6dd5c800aae08255eb2723ff558d79ebb0ed82', 'e6ec2c54e954291724d3b3641576690896760f48': 'e70196c438edda49d3aa3c2ec22b63a438c5c75b', '47181098539': '47292514764', '144520263650': '144904060765', '05d2f7c7cfc613bf2714421f4ac2f23aed50a14dafaccdfea17e1d83caa72880': '493e7b7d01a5b6c85155cf87f98a810ca317c56956853ec1e9ae53d25d7e7564', 'private-value-cpu-': 'parser-token-cpu-', 'ci_private_value_cpu.py': 'ci_parser_token_cpu.py', '73685057': '73707837', '15761473180': '15820490186', '47171708592': '47286700403', '144486543324': '144884986932', '--refused-identity': '--refused-window', 'refused_identity': 'refused_window', 'I refuse failed CPU identity reads before child exit.': 'I refuse incomplete or phase-crossing stack windows.'}
COUNTS={'08e38a2a83a6981ababd0f587c5d19676a07e0c6': 1, 'e6ec2c54e954291724d3b3641576690896760f48': 1, '47181098539': 1, '144520263650': 1, '05d2f7c7cfc613bf2714421f4ac2f23aed50a14dafaccdfea17e1d83caa72880': 1, 'private-value-cpu-': 1, 'ci_private_value_cpu.py': 2, '73685057': 1, '15761473180': 1, '47171708592': 1, '144486543324': 1, '--refused-identity': 1, 'refused_identity': 5, 'I refuse failed CPU identity reads before child exit.': 2}

text=source.decode()
for before,after in REPLACEMENTS.items():
    assert text.count(before)==COUNTS[before]
    text=text.replace(before,after)
tree=ast.parse(text)
assertions=[ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Assert)]
assert len(assertions)==81
publisher=git('e3d953d010535191c3901e432ca7b13258490002:docs/evidence/combined-private-reads-1298-20261203/read-stage2-packet.py')
assert hashlib.sha256(publisher).hexdigest()=='2fb3a17aa4dc85009c1f200860d121e32e0f6bb55c763b2227e5088323d265a6'
nodes=[n for n in ast.parse(publisher).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ['ExclusivePublication','publish_exclusive']]
assert len(nodes)==2
scope={'ast':ast};exec(compile(ast.Module(body=nodes,type_ignores=[]),'pinned-exclusive-publication','exec'),scope)
transform=scope['ExclusivePublication']();tree=transform.visit(tree)
assert transform.count==1
assert assertions==[ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Assert)]
exec(compile(ast.fix_missing_locations(tree),'frozen-parser-cpu-refusal-reader','exec'),{'__name__':'__main__','_publish_stage2_exclusive':scope['publish_exclusive']})
