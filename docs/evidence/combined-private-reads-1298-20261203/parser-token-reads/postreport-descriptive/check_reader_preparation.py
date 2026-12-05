"""I distinguish actual composed data gates from private mocked wiring controls."""
import ast
import contextlib
from dataclasses import asdict,fields,replace,FrozenInstanceError
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
if os.statvfs(BASE).f_favail<=1000:raise RuntimeError('I require free evidence inodes.')
def load(name):
    spec=importlib.util.spec_from_file_location(name,BASE/(name+'.py'));module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
for name in ('reader_git_tree','reader_source','reader_roots','reader_admission','reader_inputs','reader_provider','reader_preparation'):m=load(name)
t=load('reader_tree')
MODEL=json.loads((BASE/'reader-preparation-model.json').read_bytes());PROVENANCE=json.loads((BASE/'reader-preparation-provenance.json').read_bytes())
controls=[]
def sha(raw):return hashlib.sha256(raw).hexdigest()
def check(name,value):
    if not value:raise RuntimeError('I fail my preparation composition control: '+name)
    controls.append(dict(name=name,passed=True))
def refuse(name,action):
    caught=None
    try:action()
    except Exception as error:caught=error
    check(name+' refusal',type(caught) is m.CompositionRefusal)
    check(name+' private fixed error',caught.args==('I refuse my preparation reader composition.',) and str(caught)=='I refuse my preparation reader composition.' and repr(caught)=="CompositionRefusal('I refuse my preparation reader composition.')" and caught.__cause__ is None and caught.__context__ is None and caught.__suppress_context__ is False)
    return caught

def arguments(owner):
    index=owner.index()
    prepared=owner.read('documents/prepared.json',m.inputs.MAX_PREPARED)
    documents=tuple((n,owner.read('fixed-preparation/inputs/'+n+'.json',limit)) for n,limit in zip(m.inputs.DOCS,m.inputs.DOC_LIMITS))
    source=(('tree',owner.read('fixed-preparation/inputs/provider-source-tree.txt',m.source.git_tree.MAX_INPUT)),('commit',(BASE/'reader-original-product.commit.txt').read_bytes()),('catalog',(BASE/'reader-source-catalog.json').read_bytes()),('bootstrap-policy',(BASE/'reader-source-provider-sources.json').read_bytes()),('generated-index',owner.read('fixed-preparation/inputs/generated-index.json',63328)),('restoration-policy',(BASE/'reader-admission-restore-policy.json').read_bytes()))
    provider=tuple((n,owner.read('entry-inputs/'+path,limit)) for n,path,limit in (('zip','provider.zip',m.provider.ZIP_BYTES),('metadata','provider-metadata.json',1024**2),('job','provider-job.json',1024**2)))
    admission=(('restore-intent',owner.read('fixed-preparation/restore-intent.json',m.admission.MAX_JSON)),('original-resources',owner.read('fixed-preparation/admission.json',m.admission.MAX_JSON)),*((n,owner.read('resources/'+n+'/admission.json',m.admission.MAX_JSON)) for n in m.admission.LABELS))
    return prepared,documents,index,source,provider,admission

def actual_positive(root,version,files):
    published=[]
    with t.Tree(root) as owner:
        args=arguments(owner)
        check('actual complete index '+version,{p:(size,digest) for p,size,digest in args[2]}=={p:(r['bytes'],r['sha256']) for p,r in files.items()})
        result=m.verify(*args)  # All five child gates are actual, unmodified calls.
        owner.verify()
    published.append(result)
    check('actual FD close before publication '+version,owner._closed and owner._root_fd is None and len(published)==1)
    check('actual provider version '+version,result.producer_python_version==version)
    check('actual source and tree '+version,(result.original_source_records,result.original_tree_rows,result.original_tree_oid)==(5465,678632,m.source.git_tree.ORIGINAL_TREE))
    check('original provider failure separate '+version,(result.original_provider_run,result.original_provider_job,result.original_provider_artifact,result.original_provider_conclusion)==(47308684183,144958147517,15830416017,'failure'))
    check('actual admission counts '+version,(result.original_restored_files,result.original_restored_bytes,result.resource_documents,result.resource_refreshes)==(13,52644168,9,7))
    check('untransported source files '+version,len(result.untransported_source_paths)==1394 and not result.source_content_transport_checked)
    check('exact component order '+version,tuple(n for n,_ in result.components)==('inputs','restoration','resources','provider','source'))
    check('nonempty pending '+version,result.semantic_obligations==m.PENDING and len(m.PENDING)==8)
    for field in fields(result):
        if field.type is bool:check('exact top-level boundary '+version+' '+field.name,getattr(result,field.name) is (field.name=='partial_composition'))
    check('empty uncovered paths grants no closure '+version,result.unreferenced_paths==() and not result.full_artifact_reference_closure_checked)
    check('every reference bound to one inventory '+version,all((r.path,r.bytes,r.sha256) in args[2] for r in result.references))
    caught=None
    try:result.inventory_paths=0
    except FrozenInstanceError as error:caught=error
    check('frozen slots '+version,caught is not None and not hasattr(result,'__dict__'))
    return args,result

GATES=(('inputs',m.inputs,'verify'),('restoration',m.admission,'verify_restore'),('resources',m.admission,'verify_resources'),('provider',m.provider,'verify'),('source',m.source,'verify_original'))
@contextlib.contextmanager
def wiring(result,overrides=None):
    """I reuse actual results only in explicitly mocked private wiring tests."""
    values=dict(result.components);overrides=overrides or {};calls=[];mocks={}
    with contextlib.ExitStack() as stack:
        for name,module,method in GATES:
            def run(*args,name=name):
                calls.append((name,args));value=overrides.get(name,values[name])
                if isinstance(value,BaseException):raise value
                return value
            mocks[name]=stack.enter_context(patch.object(module,method,side_effect=run))
        yield calls,mocks

def sync(args,group,number,raw):
    values=list(args);pairs=list(values[group]);name=pairs[number][0];pairs[number]=(name,raw);values[group]=tuple(pairs)
    paths={1:lambda n:'fixed-preparation/inputs/'+n+'.json',3:lambda n:{'tree':'fixed-preparation/inputs/provider-source-tree.txt','generated-index':'fixed-preparation/inputs/generated-index.json'}.get(n),4:lambda n:'entry-inputs/'+{'zip':'provider.zip','metadata':'provider-metadata.json','job':'provider-job.json'}[n],5:lambda n:{'restore-intent':'fixed-preparation/restore-intent.json','original-resources':'fixed-preparation/admission.json'}.get(n,'resources/'+n+'/admission.json')}
    path=paths[group](name)
    if path:values[2]=tuple((p,len(raw),sha(raw)) if p==path else (p,size,digest) for p,size,digest in values[2])
    return tuple(values)

def private_controls(args,result):
    with wiring(result) as (calls,mocks):
        check('mocked wiring positive exact result',m.verify(*args)==result)
        check('mocked order',[n for n,_ in calls]==[n for n,_,_ in GATES])
        source=dict(args[3]);provider=dict(args[4]);adm=dict(args[5]);docs=dict(args[1]);prepared=m.inputs._json(args[0],m.inputs.MAX_PREPARED);bootstrap=m.inputs._json(docs['bootstrap'],16*1024**2,pinned_bootstrap=True)
        expected=(args[:3]+(source['restoration-policy'],adm['restore-intent'],adm['original-resources']),(adm['restore-intent'],m.inputs._encode(prepared['restored']),source['restoration-policy']),(adm['original-resources'],docs['resource-admission'],tuple(adm[n] for n in m.admission.LABELS)),(provider['zip'],provider['metadata'],provider['job'],docs['bootstrap'],docs['provider_custody'],source['catalog'],source['restoration-policy']),(source['tree'],source['commit'],source['catalog'],source['bootstrap-policy'],m._derived(prepared['source']['sources']),m._derived(bootstrap['sources']),source['generated-index']))
        for (name,actual),want in zip(calls,expected):
            check('same exact argument bytes '+name,actual==want)
            for a,b in zip(actual,want):
                if type(b) is bytes and b not in (expected[1][1],expected[4][4],expected[4][5]):check('raw object identity '+name,a is b)
    for group in (1,3,4,5):
        original=args[group]
        invalid=(list(original),tuple(reversed(original)),original[:-1],original+(original[0],),((original[0][0],bytearray(original[0][1])),)+original[1:],(('unknown',original[0][1]),)+original[1:])
        for number,body in enumerate(invalid):
            values=list(args);values[group]=body
            with wiring(result) as (calls,_):refuse('pair group '+str(group)+' case '+str(number),lambda:m.verify(*values));check('pair refusal before gates',not calls)
    # Each explicit artifact binding refuses a changed index before any child gate.
    for path in ('documents/prepared.json',*[r.path for r in result.references if r.role.startswith(('input-document:','provider:','resource:'))],'fixed-preparation/inputs/provider-source-tree.txt','fixed-preparation/inputs/generated-index.json','fixed-preparation/restore-intent.json','fixed-preparation/admission.json'):
        values=list(args);values[2]=tuple((p,size,'0'*64) if p==path else (p,size,digest) for p,size,digest in args[2])
        with wiring(result) as (calls,_):refuse('inventory digest '+path,lambda:m.verify(*values));check('index bind before gates',not calls)
    # Shared policy mutations with original actual child results expose digest checks.
    for number in (2,3,4,5):
        raw=args[3][number][1];changed=raw[:-1]+(b' ' if raw[-1:]!=b' ' else b'\n')
        with wiring(result):refuse('shared policy digest '+args[3][number][0],lambda number=number,changed=changed:m.verify(*sync(args,3,number,changed)))
    for number in (0,1,*range(2,len(args[5]))):
        changed=args[5][number][1]+b' '
        with wiring(result):refuse('shared admission digest '+args[5][number][0],lambda number=number,changed=changed:m.verify(*sync(args,5,number,changed)))
    values=list(args);prepared=json.loads(args[0]);prepared['source']['sources']=dict(reversed(tuple(prepared['source']['sources'].items())));raw=(json.dumps(prepared,indent=2)+'\n').encode();values[0]=raw;values[2]=tuple((p,len(raw),sha(raw)) if p=='documents/prepared.json' else (p,s,h) for p,s,h in args[2]);changed_inputs=replace(dict(result.components)['inputs'],prepared_sha256=sha(raw))
    with wiring(result,{'inputs':changed_inputs}):check('derived source projection ignores dictionary order',m.verify(*values).partial_composition)
    # These are composition projection controls, with actual source results reused privately.
    for label,value in (('extra source key',{'extra':0}),('float source size',{'size':1.0})):
        values=list(args);prepared=json.loads(args[0]);path=next(iter(prepared['source']['sources']));prepared['source']['sources'][path].update(value);raw=(json.dumps(prepared,indent=2)+'\n').encode();values[0]=raw;values[2]=tuple((p,len(raw),sha(raw)) if p=='documents/prepared.json' else (p,s,h) for p,s,h in args[2])
        changed_inputs=replace(dict(result.components)['inputs'],prepared_sha256=sha(raw))
        with wiring(result,{'inputs':changed_inputs}):refuse('derived projection '+label,lambda:m.verify(*values))
    for name,field,value in (('inputs','prepared_sha256','0'*64),('restoration','intent_sha256','0'*64),('restoration','records',12),('resources','raw_sha256',()),('resources','refreshes',6),('provider','original_job_conclusion','success'),('provider','transported_git_source_files',1394),('provider','producer_python_version','unqualified'),('source','tree_sha256','0'*64),('source','root_oid','0'*40),('source','source_records',1394)):
        with wiring(result,{name:replace(dict(result.components)[name],**{field:value})}):refuse('child data correspondence '+name+' '+field,lambda:m.verify(*args))
    for position,(name,_,_) in enumerate(GATES):
        for bad in (object(),None):
            with wiring(result,{name:bad}) as (calls,_):refuse('exact child type '+name,lambda:m.verify(*args));check('type failure stops later gates '+name,[n for n,_ in calls]==[n for n,_,_ in GATES[:position+1]])
        child=dict(result.components)[name]
        for field in fields(child):
            if field.type is bool:
                bad=replace(child,**{field.name:not getattr(child,field.name)})
                with wiring(result,{name:bad}):refuse('child boolean boundary '+name+' '+field.name,lambda:m.verify(*args))
        for error in (RuntimeError('private source path and credentials'),KeyboardInterrupt('private'),SystemExit(37)):
            with wiring(result,{name:error}) as (calls,_):
                if type(error) is RuntimeError:refuse('child private error '+name,lambda:m.verify(*args))
                else:
                    caught=None
                    try:m.verify(*args)
                    except BaseException as raised:caught=raised
                    check('interrupt identity '+name+' '+type(error).__name__,caught is error)
                check('child error prevents later calls '+name,[n for n,_ in calls]==[n for n,_,_ in GATES[:position+1]])
    with wiring(result),contextlib.ExitStack() as stack:
        import builtins
        spies=[stack.enter_context(patch.object(obj,name,side_effect=RuntimeError('I forbid mocked wiring IO.'))) for obj,name in ((builtins,'open'),(os,'open'),(Path,'read_bytes'))]
        check('mocked wiring no named IO',m.verify(*args)==result and all(s.call_count==0 for s in spies))


def authored(args,result):
    raw=(BASE/'reader_preparation.py').read_text()
    cases=[]
    values=list(args);values[2]=tuple((p,size,'0'*64) if p=='entry-inputs/provider.zip' else (p,size,digest) for p,size,digest in args[2]);cases.append(('binding',"_need(index.get(path)==(len(raw),_sha(raw)))","_need(True)",tuple(values),{}))
    child=dict(result.components)['source'];bad=replace(child,original_tree_checked=False)
    cases.append(('childflags',"if item.type is bool:_need(type(getattr(value,item.name)) is bool and getattr(value,item.name) is (item.name in true_names))","if item.type is bool:pass",args,{'source':bad}))
    values=list(args);values[5]=tuple(reversed(args[5]));cases.append(('pairorder',"and pair[0]==names[number]","",tuple(values),{}))
    for name,needle,replacement,values,overrides in cases:
        check('unique authored guard '+name,raw.count(needle)==1)
        with wiring(result,overrides):refuse('enabled authored guard '+name,lambda:m.verify(*values))
        module=types.ModuleType('preparation_mutant_'+name);sys.modules[module.__name__]=module;exec(compile(raw.replace(needle,replacement),'<authored-composition-control>','exec'),module.__dict__)
        with wiring(result,overrides):check('disabled guard exposes '+name,module.verify(*values).partial_composition)
    tree=ast.parse(raw);imports={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}|{a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}
    check('static import boundary',imports=={'dataclasses','hashlib','json','reader_inputs','reader_source','reader_provider'})
    check('no public callback or result shortcut',len(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify').args.args)==6)
    check('no source file execution or IO',not any(isinstance(n,ast.Name) and n.id in ('open','exec','eval','__name__') or isinstance(n,ast.Attribute) and n.attr in ('open','read_bytes','argv') for n in ast.walk(tree)))

def fd_faults():
    volume=os.statvfs('/dev/shm');check('tmpfs fault model admission eight KiB',volume.f_bavail*volume.f_frsize>=8192)
    for fault in ('late-mutation','failed-close'):
        with tempfile.TemporaryDirectory(prefix='reader-preparation-fd-',dir='/dev/shm') as directory:
            root=Path(directory)/'reader';root.mkdir(mode=0o700);file=root/'packet';file.write_bytes(b'original');file.chmod(0o600);published=[];saved=[];real_enter=t.Tree.__enter__;real_close=t.os.close
            def enter(owner):value=real_enter(owner);saved.append(owner._root_fd);return value
            def close(fd):
                real_close(fd)
                if fd in saved:raise RuntimeError('I fail my final model close.')
            def action():
                with t.Tree(str(root)) as owner:
                    owner.index();owner.read('packet',8)
                    if fault=='late-mutation':file.write_bytes(b'modified')
                    owner.verify()
                published.append(True)
            caught=None
            with contextlib.ExitStack() as stack:
                if fault=='failed-close':stack.enter_context(patch.object(t.Tree,'__enter__',enter));stack.enter_context(patch.object(t.os,'close',close))
                try:action()
                except t.TreeRefusal as error:caught=error
            check('FD refusal and no outside publication '+fault,caught is not None and not published)

args,result=actual_positive(MODEL['root'],'3.15.2',MODEL['files'])
variant=PROVENANCE['variant_312'];args312,result312=actual_positive(variant['root'],'3.12.3',variant['files'])
private_controls(args,result);authored(args,result);fd_faults()
print(json.dumps(dict(kind='partial_preparation_composition_data_controls',count=len(controls),controls=controls,results=[asdict(result),asdict(result312)],actual_unmocked_full_source_provider_and_Tree_positives=2,private_wiring_mutations_use_mocked_actual_child_results=True,actual_whole_run_or_native_prepare_executed=False,evidence_free_inodes=os.statvfs(BASE).f_favail,native_execution=False,independent_full_reader_checked=False,release_accepted=False),sort_keys=True))
