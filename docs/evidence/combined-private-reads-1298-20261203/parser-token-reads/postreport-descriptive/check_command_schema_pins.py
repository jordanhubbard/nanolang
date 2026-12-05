"""I pin the trusted policy and fixture contract before interpreting them as data."""
import hashlib,importlib.util,json,os
from pathlib import Path
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
 if not ok:raise RuntimeError('I refuse my command schema pins: '+name)
 checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
PINS={'helper_capture_policy.py':'b7d7f6094f8a56c00b61b2d772fe5e45c050a47ab1b70fdc99859bed3669a6a0','raw-helper-capture-schema.json':'5bcae3bb78a4586141086c78d66a0ce1d020963b773c382b590aba9fc3437d88','reader-inputs-model.json':'372bc5c5927e80f1b5c65b5ba4e461e1688e7e4d2b5eeb5deaee3f42360e6705'}
raw={}
for name,digest in PINS.items():
 raw[name]=(B/name).read_bytes();check('exact trusted source/data epoch '+name,sha(raw[name])==digest)
# This is the pinned trusted constant module; I execute no artifact-provided source.
spec=importlib.util.spec_from_file_location('command_schema_fixed_policy',B/'helper_capture_policy.py');policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
schema=json.loads(raw['raw-helper-capture-schema.json']);model=json.loads(raw['reader-inputs-model.json'])
check('all original fixture members required',type(model['files']) is dict and len(model['files'])==132)
rows=schema['command_instances'];keys=tuple(row['folder']+':'+row['directory'] for row in rows)
check('schema exact ordered ten command keys',len(keys)==10 and policy.COMMAND_KEYS==keys)
folders=tuple(dict.fromkeys(row['folder'] for row in rows));groups=tuple((folder,tuple(row['directory'][:-len('-dependencies')] for row in rows if row['folder']==folder and row['directory'].endswith('-dependencies'))) for folder in folders)
check('schema ordered folders and helper groups',policy.GROUPS==groups and tuple(group for group,_ in policy.GROUPS)==folders)
for name,key in (('MAX_COMMAND_RECEIPT','command_receipt_bytes'),('MAX_RESOURCE_RECEIPT','resource_receipt_bytes'),('MAX_HELPER_IMAGE','image_bytes'),('MAX_STREAM','stream_bytes'),('MAX_MANIFEST','manifest_bytes'),('MAX_TICKS','ticks')):
 check('shared bound matches pinned schema '+name,type(getattr(policy,name)) is int and getattr(policy,name)==schema['caps'][key])
print(json.dumps(dict(kind='helper_command_schema_contract_pins',count=len(checks),checks=checks,pinned_sha256=PINS,helper_capture_policy_sha256=sha(raw['helper_capture_policy.py']),fixture_members=132,policy_matches_source_schema=True,trusted_pinned_constant_module_only=True,artifact_code_executed=False,receipt_body_semantics_checked=False,actual_FD_qualification=False,native_execution=False,release_accepted=False),sort_keys=True))
