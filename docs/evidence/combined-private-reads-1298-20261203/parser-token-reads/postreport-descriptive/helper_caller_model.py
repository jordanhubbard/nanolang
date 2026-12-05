"""I synthesize successor capture data from hashed retained fixtures and trusted ASTs."""
import copy,hashlib,json,shlex,struct
from pathlib import Path
B=Path(__file__).resolve().parent

def sha(raw):return hashlib.sha256(raw).hexdigest()
def body(value):return (json.dumps(value,indent=2)+'\n').encode()
def image(number=1):
    header=struct.pack('<8I',0xFEEDFACF,0x0100000C,0,2,2,96,0,0)
    token=struct.pack('<II',0x1B,24)+number.to_bytes(16,'big')
    text=struct.pack('<II16sQQQQiiII',0x19,72,b'__TEXT',0x100000000,4096,0,128,7,5,0,0)
    return header+token+text

class Packet:
    def __init__(self,meta,m,model,check,*,held_different=False,fixture_different=False,aliases=None):
        self.m=m;self.model=model;self.check=check;self.data={};self.hash_cache={};self.p=None;self.aliases=aliases or {};self.commands=tuple(m.policy.COMMAND_KEYS)
        root=Path(meta['root'])
        for path,row in meta['files'].items():
            raw=(root/path).read_bytes();check('retained fixture member '+path,len(raw)==row['bytes'] and sha(raw)==row['sha256']);self.data[path]=raw;self.hash_cache[path]=(raw,row['sha256'])
        self.p=json.loads(self.data['documents/prepared.json']);self.docs={name:json.loads(self.data['fixed-preparation/inputs/'+name+'.json']) for name in m.inputs.DOCS}
        for helper,row in self.p['helpers'].items():row['compiler_resource_root']=row['argv'][row['argv'].index('-resource-dir')+1]
        for helper,change in (('owned_held_writer',held_different),('owned_fixture',fixture_different)):
            if change:
                row=self.p['helpers'][helper];previous=row['compiler_resource_root'];current=previous.rsplit('/',1)[0]+'/different';row['compiler_resource_root']=current;row['argv'][row['argv'].index('-resource-dir')+1]=current
                for path in tuple(row['dependencies']):
                    if path.startswith(previous+'/'):
                        target=current+path[len(previous):];metadata=row['dependencies'].pop(path);metadata['path']=target;metadata['inode']+=100000;row['dependencies'][target]=metadata;self.docs['roles']['dependency:'+target]=copy.deepcopy(self.docs['roles']['dependency:'+path])
        for helper,row in self.p['helpers'].items():
            row['dependency_resolution']={};folder='held-helper' if helper=='owned_held_writer' else 'helpers'
            for stage,suffix in (('preprocess','before'),('compile','after')):
                keys=sorted(row['dependencies'],reverse=stage=='compile');raw=('owned-helper: '+' '.join(shlex.quote(path) for path in keys)+'\n').encode()
                value=dict(kind='helper_dependency_resolution',version=1,stage=stage,helper=helper,raw_bytes=len(raw),raw_sha256=sha(raw),source=row['source']['path'],allowed_roots=[self.p['tools']['record']['sdk_resolved'],row['compiler_resource_root']],tokens=[dict(raw=path,resolved=path) for path in keys])
                base='fixed-preparation/'+folder+'/'+helper+'.'+suffix;self.data[base+'.d']=raw;self.data[base+'.resolution.json']=body(value);row[stage+'_dep_sha256']=sha(raw)
                number=m.inputs.HELPERS.index(helper)*2+(stage=='compile')+1;row['dependency_resolution'][stage]=self.reference(base+'.resolution.json',body(value),1<<101,number)
            raw=image(m.inputs.HELPERS.index(helper)+1);path='fixed-preparation/'+folder+'/'+helper;self.data[path]=raw;row['image'].update(size=len(raw),sha256=sha(raw))
        self.p['helper_commands']=dict(environment_sha256='a'*64,commands={},resources={})
        for number,key in enumerate(self.commands):self.set_capture(key,initial=True)
        for group,_ in m.policy.GROUPS:self.seal_resource(group)
        self.data['fixed-preparation/inputs/roles.json']=body(self.docs['roles'])
        self.policy=(B/'reader-admission-restore-policy.json').read_bytes()
    def reference(self,path,raw,device,inode):
        absolute=self.m.inputs.OUTPUT+'/'+path
        return dict(path=absolute,published=True,error=None,temporary_path=absolute.rpartition('/')[0]+'/.owned-capture-caller_model_'+str(inode),temporary_removed=True,nlink=1,bytes=len(raw),sha256=sha(raw),device=device,inode=inode)
    def base(self,key):return 'fixed-preparation/'+key.replace(':','/')
    def seal_command(self,key,*,value=None,manifest=None):
        base=self.base(key);value=copy.deepcopy(value if value is not None else json.loads(self.data[base+'/command.json']))
        if manifest is not None:
            self.data[base+'/manifest.json']=body(manifest);value['owner_manifest'].update(bytes=len(self.data[base+'/manifest.json']),sha256=sha(self.data[base+'/manifest.json']))
            for channel in ('stdout','stderr'):value[channel]=copy.deepcopy(manifest['processes'][0]['files'][channel])
        raw=body(value);self.data[base+'/command.json']=raw
        if key in self.p['helper_commands']['commands']:self.p['helper_commands']['commands'][key].update(bytes=len(raw),sha256=sha(raw))
        else:self.p['helper_commands']['commands'][key]=self.reference(base+'/command.json',raw,1<<102,self.commands.index(key)+1)
    def set_capture(self,key,*,initial=False,stdout=None,stderr=None,clock_start=None,argv=None):
        m=self.m;group,name=key.split(':');base=self.base(key);label=name.replace('_','-');number=self.commands.index(key);absolute=m.inputs.OUTPUT+'/'+base
        if initial:
            if name=='compiler-version':original=self.p['tools']['record']['version'].encode()
            elif name=='compiler-resources':original=(self.aliases.get(group,'/raw-alias/'+group+'/./clang/../99')+'\n').encode('utf-8')
            else:original=b'arbitrary-build-output\0\xff'
            old_stdout=original;old_stderr=b'';compiler=self.p['tools']['record']['tools']['clang']['path']
            if name=='compiler-version':planned=(compiler,'--version')
            elif name=='compiler-resources':planned=(compiler,'-print-resource-dir')
            elif name.endswith('-build'):planned=tuple(self.p['helpers'][name[:-6]]['argv'])
            else:
                helper=name[:-len('-dependencies')];row=self.p['helpers'][helper]
                planned=tuple(m.inputs.build_argv.dependency_argv(compiler=compiler,source=row['source']['path'],sdk=self.p['tools']['record']['sdk_resolved'],resource=row['compiler_resource_root'],depfile=m.inputs.PREPARATION+'/'+group+'/'+helper+'.before.d'))
        else:
            old_stdout=self.data[base+'/capture/'+label+'.stdout'];old_stderr=self.data[base+'/capture/'+label+'.stderr'];planned=json.loads(self.data[base+'/command.json'])['argv']
        stdout=old_stdout if stdout is None else stdout;stderr=old_stderr if stderr is None else stderr;argv=tuple(planned if argv is None else argv)
        args=self.model(stdout,stderr,label=label,argv=argv,cwd=m.inputs.SOURCE_ROOT,capture=absolute+'/capture',pid=101,clock_start=(100+number*1000 if clock_start is None else clock_start));manifest=json.loads(args[0]);proc=manifest['processes'][0]
        for channel,raw in (('stdout',stdout),('stderr',stderr)):self.data[base+'/capture/'+label+'.'+channel]=raw
        if initial:
            deadline,completion=m.capture.deadline.verify(proc['spawn_start_ns'],proc['spawn_returned_ns'],proc['terminal_ns'],proc['channels']['stdout']['eof_processing_complete_ns'],proc['channels']['stderr']['eof_processing_complete_ns'],60)
            value=dict(kind='preparatory_command_capture',version=1,key=key,argv=list(argv),cwd=m.inputs.SOURCE_ROOT,environment_sha256=self.p['helper_commands']['environment_sha256'],declared_spawn_policy=dict(m.SPAWN_POLICY),wait_completion=dict(deadline_ns=deadline,completion_ns=completion),owner_manifest=self.reference(base+'/manifest.json',args[0],1<<103,number+1),stdout=proc['files']['stdout'],stderr=proc['files']['stderr'],observer_before=copy.deepcopy(self.p['observer']),observer_after=copy.deepcopy(self.p['observer']),tools_before=copy.deepcopy(self.p['tools']),tools_after=copy.deepcopy(self.p['tools']),caller_returned=True)
        else:
            value=json.loads(self.data[base+'/command.json']);value['argv']=list(argv);deadline,completion=m.capture.deadline.verify(proc['spawn_start_ns'],proc['spawn_returned_ns'],proc['terminal_ns'],proc['channels']['stdout']['eof_processing_complete_ns'],proc['channels']['stderr']['eof_processing_complete_ns'],60);value['wait_completion']=dict(deadline_ns=deadline,completion_ns=completion)
        self.seal_command(key,value=value,manifest=manifest)
    def seal_resource(self,group,*,value=None):
        path='fixed-preparation/'+group+'/compiler-resource-resolution.json';key=group+':compiler-resources';base=self.base(key);raw=self.data[base+'/capture/compiler-resources.stdout'];command=self.data[base+'/command.json'];helper=dict(self.m.policy.GROUPS)[group][0];canonical=self.p['helpers'][helper]['compiler_resource_root'];parent=self.p['tools']['record']['tools']['clang']['path'].rsplit('/',2)[0]+'/lib/clang'
        value=value if value is not None else dict(kind='compiler_resource_resolution',version=1,group=group,command_key=key,command_receipt_sha256=sha(command),raw_bytes=len(raw),raw_sha256=sha(raw),raw_decoded=raw[:-1].decode('utf-8'),canonical_resource=canonical,compiler_resource_parent=parent)
        receipt=body(value);self.data[path]=receipt
        if group in self.p['helper_commands']['resources']:self.p['helper_commands']['resources'][group].update(bytes=len(receipt),sha256=sha(receipt))
        else:self.p['helper_commands']['resources'][group]=self.reference(path,receipt,1<<104,1 if group=='helpers' else 2)
    def arguments(self):
        m=self.m;self.data['documents/prepared.json']=body(self.p);rows=[]
        for path,raw in sorted(self.data.items()):
            cached=self.hash_cache.get(path)
            digest=cached[1] if cached is not None and cached[0] is raw else sha(raw)
            self.hash_cache[path]=(raw,digest);rows.append((path,len(raw),digest))
        index=tuple(rows)
        documents=tuple((name,self.data['fixed-preparation/inputs/'+name+'.json']) for name in m.inputs.DOCS)
        pairs=[]
        for helper,stage in m.resolutions.PAIRS:
            folder='held-helper' if helper=='owned_held_writer' else 'helpers';suffix='before' if stage=='preprocess' else 'after';base='fixed-preparation/'+folder+'/'+helper+'.'+suffix;pairs.append((helper+':'+stage,self.data[base+'.d'],self.data[base+'.resolution.json']))
        commands=[]
        for key in self.commands:
            base=self.base(key);label=key.split(':')[1].replace('_','-');commands.append((key,self.data[base+'/command.json'],self.data[base+'/manifest.json'],self.data[base+'/capture/'+label+'.stdout'],self.data[base+'/capture/'+label+'.stderr']))
        resources=tuple((group,self.data['fixed-preparation/'+group+'/compiler-resource-resolution.json']) for group,_ in m.policy.GROUPS)
        images=tuple((helper,self.data['fixed-preparation/'+('held-helper' if helper=='owned_held_writer' else 'helpers')+'/'+helper]) for helper in m.inputs.HELPERS)
        return self.data['documents/prepared.json'],documents,index,self.policy,self.data['fixed-preparation/restore-intent.json'],self.data['fixed-preparation/admission.json'],tuple(pairs),tuple(commands),resources,images
    def clone(self):
        result=object.__new__(Packet);result.__dict__=dict(self.__dict__);result.p=copy.deepcopy(self.p);result.docs=copy.deepcopy(self.docs);result.data=dict(self.data);result.hash_cache=dict(self.hash_cache);return result
