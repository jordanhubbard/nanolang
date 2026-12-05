"""I supplement the frozen caller controls with direct inventory and alias corruptions."""
import copy,hashlib,importlib.util,json,os,sys
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
checks=[]
def check(name,ok):
    if not ok:raise RuntimeError('I fail helper caller review control: '+name)
    checks.append(dict(name=name,passed=True))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(name):
    spec=importlib.util.spec_from_file_location(name,B/(name+'.py'));value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value);return value
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','helper_build_argv','helper_capture_policy','reader_inputs','helper_dependencies','reader_dependency_resolution','reader_helper_resolutions','helper_command_deadline','reader_helper_capture','macho_image','reader_helper_commands','helper_caller_model'):value=load(name)
m=sys.modules['reader_helper_commands'];models=value
manifest_raw=(B/'reader-preparation-model.json').read_bytes();check('fixed original fixture manifest',sha(manifest_raw)=='7f57ca0cd80519fba1785e9e4f58e36a9ed91d0c947634041a58bc02c8594530');meta=json.loads(manifest_raw);check('all142 original fixture members required',len(meta['files'])==142)
capture_ns={'__file__':str(B/'command-producer-capture-model.py.txt')};exec(compile(Path(capture_ns['__file__']).read_bytes(),'<trusted-serializer-data-model>','exec'),capture_ns)
p=models.Packet(meta,m,capture_ns['model'],check);a=p.arguments();baseline=m.verify(*a);check('supplement actual full caller paired pass',baseline.commands==10 and baseline.streams==20)
def refuse(label,fn):
    error=None
    try:fn()
    except Exception as raised:error=raised
    check(label+' refuses',type(error) is m.HelperCommandRefusal)
    check(label+' private',error.args==('I refuse my helper command correspondence.',) and error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is False)
# Raw bytes and every prepared value remain unchanged; only the supplied inventory differs.
key=m.policy.COMMAND_KEYS[0];base=p.base(key)
roles={'command':base+'/command.json','manifest':base+'/manifest.json','stdout':base+'/capture/compiler-version.stdout','stderr':base+'/capture/compiler-version.stderr','resource':'fixed-preparation/helpers/compiler-resource-resolution.json','image':'fixed-preparation/helpers/query_identity'}
for role,path in roles.items():
    for mode in ('hash','size','missing'):
        args=list(a);index={name:(size,digest) for name,size,digest in args[2]};size,digest=index[path]
        if mode=='hash':index[path]=(size,'f'*64)
        elif mode=='size':index[path]=(size+1,digest)
        else:index.pop(path)
        args[2]=tuple((name,*row) for name,row in sorted(index.items()));refuse('index-only '+role+'/'+mode,lambda args=args:m.verify(*args))
check('zero stream wrong-hash case included',dict((name,(size,digest)) for name,size,digest in a[2])[roles['stderr']][0]==0)
# The existing schema owns initial publication relationships; this caller adds every owner relationship.
for target in ('resource','resolution','restored','retained','image','other-owner'):
    q=p.clone();value=json.loads(q.data[base+'/command.json'])
    if target=='resource':row=q.p['helper_commands']['resources']['helpers']
    elif target=='resolution':row=q.p['helpers']['query_identity']['dependency_resolution']['preprocess']
    elif target=='restored':row=next(iter(q.p['restored']['files'].values()))
    elif target=='retained':row=next(iter(q.p['retained_inputs']['files'].values()))
    elif target=='image':row=q.p['helpers']['query_identity']['image']
    else:row=json.loads(q.data[q.base(m.policy.COMMAND_KEYS[1])+'/command.json'])['owner_manifest']
    value['owner_manifest'].update(device=row['device'],inode=row['inode']);q.seal_command(key,value=value);refuse('owner source identity alias '+target,lambda q=q:m.verify(*q.arguments()))
# Same-size replacements exercise hashes independently of byte counts.
args=list(a);commands=list(args[7]);row=list(commands[0]);row[3]=b'x'*len(row[3]);commands[0]=tuple(row);args[7]=tuple(commands);refuse('same-size changed stdout with original manifest/receipt/index',lambda:m.verify(*args))
q=p.clone();swap_key='helpers:query_identity-build';q.set_capture(swap_key,stdout=b'left',stderr=b'riht');args=list(q.arguments());check('equal-sized stream swap paired pass',m.verify(*args).commands==10);commands=list(args[7]);number=m.policy.COMMAND_KEYS.index(swap_key);row=list(commands[number]);row[3],row[4]=row[4],row[3];commands[number]=tuple(row);args[7]=tuple(commands);refuse('equal-sized stdout stderr swap',lambda:m.verify(*args))
# A stream can match the actual parsed manifest and index while the receipt row still contradicts it.
q=p.clone();q.set_capture(swap_key,stdout=b'new-stream');v=json.loads(q.data[q.base(swap_key)+'/command.json']);v['stdout']['sha256']='f'*64;q.seal_command(swap_key,value=v);refuse('manifest stream bytes versus stale receipt row',lambda q=q:m.verify(*q.arguments()))
# Prepared and receipt argv are corrupted together; the prior strict-input gate must refuse them.
q=p.clone();helper='query_identity';q.p['helpers'][helper]['argv'].append('-unreviewed');v=json.loads(q.data[q.base(swap_key)+'/command.json']);v['argv'].append('-unreviewed');q.seal_command(swap_key,value=v);args=q.arguments()
with patch.object(m.inputs,'verify',wraps=m.inputs.verify) as first,patch.object(m.resolutions,'verify',wraps=m.resolutions.verify) as later:
    refuse('coherently changed prepared and receipt argv',lambda:m.verify(*args));check('argv corruption refused in strict inputs',first.call_count==1 and later.call_count==0)
# Command one-over is checked by the actual command JSON parser, in addition to main preflight controls.
raw=b' '*(m.policy.MAX_COMMAND_RECEIPT-2)+b'{}';check('actual command JSON maximum envelope',m.inputs._json(raw,m.policy.MAX_COMMAND_RECEIPT)=={})
with patch.object(m.inputs.json,'loads',side_effect=RuntimeError('decoder must not run')) as decoder:
    error=None
    try:m.inputs._json(raw+b' ',m.policy.MAX_COMMAND_RECEIPT)
    except Exception as raised:error=raised
    check('actual command JSON one-over before decoder',error is not None and decoder.call_count==0)
print(json.dumps(dict(kind='helper_full_caller_review_supplement',count=len(checks),checks=checks,source_sha256=sha((B/'reader_helper_commands.py').read_bytes()),fixture_manifest_sha256=sha(manifest_raw),fixture_members=142,direct_inventory_corruptions=True,actual_pure_children_called=True,source_model_capture_only=True,artifact_code_executed=False,preparation_composition_integrated=False,actual_FD_qualification=False,native_execution=False,release_accepted=False),sort_keys=True))
