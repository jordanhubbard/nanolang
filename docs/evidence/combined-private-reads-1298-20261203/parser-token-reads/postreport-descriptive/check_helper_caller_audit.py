"""I attribute identity and inventory controls to their actual pure gates."""
import hashlib,importlib.util,json,os,sys
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
    if not ok:raise RuntimeError('I fail helper caller gate audit: '+name)
    checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):
    spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value);return value
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','helper_build_argv','helper_capture_policy','reader_inputs','helper_dependencies','reader_dependency_resolution','reader_helper_resolutions','helper_command_deadline','reader_helper_capture','macho_image','reader_helper_commands','helper_caller_model'):value=load(name)
m=sys.modules['reader_helper_commands'];models=value;raw=(B/'reader-preparation-model.json').read_bytes();check('fixed142-member source fixture',sha(raw)=='7f57ca0cd80519fba1785e9e4f58e36a9ed91d0c947634041a58bc02c8594530' and len(json.loads(raw)['files'])==142)
ns={'__file__':str(B/'command-producer-capture-model.py.txt')};exec(compile(Path(ns['__file__']).read_bytes(),'<trusted-serializer-method-data-model>','exec'),ns)
p=models.Packet(json.loads(raw),m,ns['model'],check);a=p.arguments();key=m.policy.COMMAND_KEYS[0];base=p.base(key)
q=p.clone();v=json.loads(q.data[base+'/command.json']);v['owner_manifest'].update(device=1<<105,inode=999);q.seal_command(key,value=v);result=m.verify(*q.arguments());check('unused changed owner identity paired positive',result.commands==10 and len(result.references)==45)
roles={'command':base+'/command.json','manifest':base+'/manifest.json','stdout':base+'/capture/compiler-version.stdout','stderr':base+'/capture/compiler-version.stderr','resource':'fixed-preparation/helpers/compiler-resource-resolution.json','image':'fixed-preparation/helpers/query_identity'}
for role,path in roles.items():
    args=list(a);index={name:(size,digest) for name,size,digest in args[2]};index[path]=(index[path][0],'f'*64);args[2]=tuple((name,*row) for name,row in sorted(index.items()))
    with patch.object(m.inputs,'verify',wraps=m.inputs.verify) as first,patch.object(m.resolutions,'verify',wraps=m.resolutions.verify) as second,patch.object(m.capture,'verify',wraps=m.capture.verify) as third:
        error=None
        try:m.verify(*args)
        except m.HelperCommandRefusal as raised:error=raised
        expected=(1,0,0) if role in ('command','resource','image') else (2,1,0) if role=='manifest' else (2,1,1)
        check('index corruption reaches exact gate '+role,error is not None and (first.call_count,second.call_count,third.call_count)==expected)
# The restoration child already enforces original restored pairwise identity uniqueness.
q=p.clone();rows=list(q.p['restored']['files'].values());rows[1].update(device=rows[0]['device'],inode=rows[0]['inode']);rows[1]['metadata'].update(device=rows[0]['device'],inode=rows[0]['inode'])
with patch.object(m.inputs.admission,'verify_restore',wraps=m.inputs.admission.verify_restore) as child,patch.object(m.resolutions,'verify',wraps=m.resolutions.verify) as later:
    error=None
    try:m.verify(*q.arguments())
    except m.HelperCommandRefusal as raised:error=raised
    check('restored aliases rejected in actual restoration child',error is not None and child.call_count==1 and later.call_count==0)
print(json.dumps(dict(kind='helper_full_caller_gate_attribution_audit',count=len(checks),checks=checks,source_sha256=sha((B/'reader_helper_commands.py').read_bytes()),actual_pure_children_called=True,owner_noncollision_positive=True,restored_uniqueness_already_enforced=True,artifact_code_executed=False,actual_FD_qualification=False,native_execution=False,release_accepted=False),sort_keys=True))
