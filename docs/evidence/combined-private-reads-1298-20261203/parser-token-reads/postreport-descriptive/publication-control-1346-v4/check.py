"""I run one approved source/data cohort; I execute no controller or native body."""
from pathlib import Path
import ast,copy,dataclasses,hashlib,io,json,os,re,signal,socket,stat,subprocess,sys,threading,time,types,_thread
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
E=Path(__file__).resolve().parent;checks=[];models=[];sources={}
def need(label,value):
    if not value:raise AssertionError(label)
    checks.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def module(name,raw):
    need('fresh module '+name,name not in sys.modules);m=types.ModuleType(name);m.__file__='<'+name+'>';sys.modules[name]=m;exec(compile(raw,m.__file__,'exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m
serial=0
def selected(name,raw,names,namespace):
    global serial
    serial+=1;name=name+'_'+str(serial);tree=ast.parse(raw);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];need('selected exact functions '+name,len(nodes)==len(names));m=types.ModuleType(name);m.__dict__.update(namespace);exec(compile(ast.Module(body=nodes,type_ignores=[]),'<'+name+'>','exec',dont_inherit=True,optimize=sys.flags.optimize),m.__dict__);return m
def selected_method(name,raw,klass,method,namespace):
    tree=ast.parse(raw);classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==klass];need('unique selected class '+name,len(classes)==1);nodes=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name==method];need('unique selected method '+name,len(nodes)==1);ns=dict(namespace);exec(compile(ast.Module(body=nodes,type_ignores=[]),'<'+name+'>','exec',dont_inherit=True,optimize=sys.flags.optimize),ns);return ns[method]
def raised(label,action,expected=None,identity=None):
    try:action()
    except BaseException as error:
        need(label,error is identity if identity is not None else isinstance(error,expected));return error
    raise AssertionError('I expected refusal: '+label)
FENCES=[(__import__('builtins'),['open']),(io,['open']),(os,['open','read','write','stat','lstat','fstat','listdir','scandir','readlink','close','fork','execv','execve','system','kill','killpg','mkdir','unlink','rename','replace','pipe','getpid','getppid','geteuid']),(subprocess,['Popen','run']),(socket,['socket']),(signal,['signal','raise_signal','alarm','pthread_sigmask']),(threading.Thread,['start']),(_thread,['start_new_thread']),(time,['time','time_ns','monotonic','monotonic_ns','perf_counter','perf_counter_ns','sleep','clock_gettime_ns'])]
@contextmanager
def fence():
    hits=[]
    def blocked(label):
        def fail(*a,**kw):hits.append(label);raise AssertionError('I refuse an actual IO call.')
        return fail
    with ExitStack() as stack:
        for obj,names in FENCES:
            for name in names:
                if hasattr(obj,name):stack.enter_context(patch.object(obj,name,side_effect=blocked(name)))
        yield hits

def source_checks(config):
    manifest=json.loads(sources['candidate-manifest.json']);base=json.loads(sources['baseline-policy.json']);delta=json.loads(sources['producer-deltas.json']);shape=json.loads(sources['source-shape.json'])
    need('complete96/31 materialization',len(manifest['files'])==96 and len(manifest['python_files'])==31 and shape['package_files']==96 and shape['code_roles']==31)
    changed=[]
    for name,row in manifest['files'].items():
        raw=sources['successor/'+name];need('candidate pin '+name,row==dict(bytes=len(raw),sha256=sha(raw)))
        if raw!=sources['previous/'+name]:changed.append(name)
    need('exact3previous overrides',set(changed)=={'publication.py','observer_run.py','observer_entry.py'})
    stage_pins=json.loads(sources['inverse-stages.json'])
    for name,row in delta['changed'].items():
        raw=sources['successor/'+name];need('delta output '+name,sha(raw)==row['after_sha256']);text=sources['previous/'+name].decode();states=[text];steps=row['replacements'];pins=stage_pins[name]
        if name=='publication.py':need('shared after-fragment countermodel retained',any(raw.decode().count(step['after'])>1 for step in row['replacements']))
        need('one independent pin per source stage '+name,len(pins)==len(steps))
        for number,(step,pin) in enumerate(zip(steps,pins)):
            need('unique forward before '+name,text.count(step['before'])==1);position=text.index(step['before'])
            need('pinned source stage input '+name,pin==dict(number=number,position_chars=position,before_fragment_sha256=sha(step['before'].encode()),after_fragment_sha256=sha(step['after'].encode()),before_source_sha256=sha(text.encode()),after_source_sha256=pin['after_source_sha256']))
            text=text[:position]+step['after']+text[position+len(step['before']):];need('pinned source stage output '+name,sha(text.encode())==pin['after_source_sha256']);states.append(text)
        need('exact forward candidate '+name,text.encode()==raw)
        for step,pin,previous in reversed(list(zip(steps,pins,states[:-1]))):
            position=pin['position_chars'];after=step['after'];need('exact inverse stage boundary '+name,sha(text.encode())==pin['after_source_sha256'] and text[position:position+len(after)]==after)
            text=text[:position]+step['before']+text[position+len(after):];need('exact inverse whole intermediate '+name,text==previous and sha(text.encode())==pin['before_source_sha256'])
        need('whole-file exact inverse '+name,text.encode()==sources['previous/'+name] and sha(text.encode())==row['before_sha256'])
    reader_delta=json.loads(sources['reader-deltas.json'])
    for name in ('reader_roots.py','reader_control_capture.py'):
        text=sources['readers/'+name].decode()
        for step in reversed([s for s in reader_delta if s['file']==name]):need('reader inverse unique',text.count(step['after'])==1);text=text.replace(step['after'],step['before'],1)
        need('reader exact inverse '+name,text.encode()==sources['historical/'+name])
    scanner_hash=selected('exact_pinned_scanner_ast_hash',sources['old-scanner.py.txt'],{'sha','ast_sha'},dict(ast=ast,json=json,hashlib=hashlib))
    schema_helper=module('independent_control_schema_models',sources['schema_models.py.txt']);h=types.SimpleNamespace(need=need,sources=sources,document=document,roots=roots,ast_sha=scanner_hash.ast_sha);independent_schema=schema_helper.derive(h)
    # I independently compare the trusted epoch pins to exact source-policy outputs.
    need('manifest literal pin',sha(sources['candidate-manifest.json'])==document.epoch.MANIFEST_SHA256)
    need('policy literal pin',sha(sources['policy.json'])==document.epoch.POLICY_SHA256)
    # I statically enumerate every sibling loader literal before runtime graph inspection.
    static_imports=[];dynamic=[]
    for name in config['readers']:
        for node in ast.walk(ast.parse(sources['readers/'+name])):
            if isinstance(node,ast.Import):
                static_imports.extend((name,a.name) for a in node.names if a.name+'.py' in config['readers'])
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='spec_from_file_location' and len(node.args)>=2:
                dynamic.append((name,ast.unparse(node.args[0]),ast.unparse(node.args[1])))
    need('static load census nonempty',bool(static_imports) and bool(dynamic))
    return dict(static_imports=static_imports,dynamic_loads=dynamic),independent_schema

def epoch_models(builder):
    bodies={n:sources['successor/'+n] for n in json.loads(sources['candidate-manifest.json'])['files']};before={n:sources['original/'+n] for n in bodies}
    arguments=(sources['old-scanner.py.txt'],sources['baseline-policy.json'],before,bodies,sources['policy.json'],sources['epoch-build-pins.json'],sources['call-census.json'],sources['execution-domain-pins.json'])
    out=builder.build(*arguments);need('reproduced three exact static outputs',out==(sources['candidate-manifest.json'],sources['static-inventory.json'],sources['call-census.json']))
    domain_pins=json.loads(sources['execution-domain-pins.json']);need('all execution domains accounted without trusted qualification',len(domain_pins['code_sites'])==6 and len(domain_pins['trusted_sites'])==4 and domain_pins['trusted_sites_qualified'] is False)
    ns,constants,baseline=builder.namespace(*arguments[:2]);need('current exact primitive-list symmetric difference',set(ns['PRIMITIVE_EXCLUSIONS'])-set(constants['PRIMITIVE_EXCLUSIONS'])==set(builder.EXTRA) and not set(constants['PRIMITIVE_EXCLUSIONS'])-set(ns['PRIMITIVE_EXCLUSIONS']))
    for raw in (sources['previous/publication.py'],b'import os\nos.my_unreviewed_fifth_primitive()\n'):
        raised('unknown primitive spelling refuses',lambda:ns['sites']('publication.py',raw),expected=ns['InventoryRefusal'])
    for field in ('classification_sha256','exclusion_sites_sha256'):
        pins=json.loads(arguments[5]);pins[field]='0'*64;bad=list(arguments);bad[5]=encode(pins);raised('independent epoch hash refuses '+field,lambda:builder.build(*bad),expected=builder.EpochRefusal)
    for key in ('trusted_sites','trusted_sites_qualified'):
        domains=json.loads(arguments[7]);domains[key]=domains[key][:-1] if key=='trusted_sites' else True;bad=list(arguments);bad[7]=encode(domains);raised('trusted execution domain refuses omission/inflation '+key,lambda:builder.build(*bad),expected=builder.EpochRefusal)
    pins=json.loads(arguments[5]);pins['primitive_exclusions'].append('re.escape');bad=list(arguments);bad[5]=encode(pins);raised('single primitive addition refuses',lambda:builder.build(*bad),expected=builder.EpochRefusal)

def main():
    global sources,document,roots
    config=json.loads(Path(sys.argv[1]).read_bytes());sources={n:(E/path).read_bytes() for n,path in config['paths'].items()}
    for name,pin in config['files'].items():need('input pin '+name,sha(sources[name])==pin)
    need('isolated modes',sys.flags.isolated==sys.flags.no_site==sys.flags.dont_write_bytecode==sys.flags.ignore_environment==1 and sys.flags.safe_path is True)
    loader=module('control_publication_pinned_loader',sources['reader-loader.py.txt']);reader_sources={name:sources['readers/'+name] for name in config['readers']};pinned=loader.Pinned(E/'readers',reader_sources,config['readers']);document=pinned.load();roots=document.roots;graph=pinned.graph(document)
    need('one current root module',all(getattr(m,'roots',roots) is roots for m,n in graph.values()))
    need('exact17instances15files',len(graph)==17 and len({n for m,n in graph.values()})==15 and set(n for m,n in graph.values())==set(config['readers']))
    need('every trusted graph module prehashed',all(sha(reader_sources[n])==config['readers'][n] and m.__loader__.__class__ is loader.Buffer for m,n in graph.values()))
    bool_counts={'document':sum(f.type is bool for f in dataclasses.fields(document.Result)),'roots':sum(f.type is bool for f in dataclasses.fields(roots.Result)),'capture':sum(f.type is bool for f in dataclasses.fields(document.capture.Result)),'publication':sum(f.type is bool for f in dataclasses.fields(document.publication.Result)),'protocol':sum(f.type is bool for f in dataclasses.fields(document.capture.protocols.Result))}
    need('nonvacuous exact authority-flag field counts',bool_counts==config['bool_field_counts'])
    census,independent_schema=source_checks(config);io_model=module('control_publication_fake_io',sources['model_io.py.txt']);owner_model=module('control_publication_owner_models',sources['owner-byte-models.py.txt']);source_model=module('control_publication_source_models',sources['source_models.py.txt']);doc_model=module('control_publication_document_models',sources['document_models.py.txt']);builder=module('control_publication_epoch_builder',sources['epoch_builder.py.txt'])
    h=types.SimpleNamespace(need=need,raised=raised,selected=selected,selected_method=selected_method,module=module,sources=sources,models=models,io_model=io_model,owner_model=owner_model,document=document,roots=roots,publication=document.publication,encode=encode,sha=sha,schema=independent_schema,bool_counts=config['bool_field_counts'])
    with fence() as hits:
        source_model.run(h);doc_model.run(h);epoch_models(builder);need('all models and readers no actual IO',hits==[])
    need('reader graph identities unchanged',pinned.graph(document)==graph)
    for name,pin in config['files'].items():need('final source pin '+name,sha((E/config['paths'][name]).read_bytes())==pin)
    return dict(complete=True,count=len(checks),checks=checks,version=sys.version,executable=sys.executable,flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},optimized=bool(sys.flags.optimize),graph_instances=len(graph),graph_files=len(config['readers']),loader_census=census,actual_selected_source_ASTs=True,synthetic_document_models=True,static_epoch_reproduced=True,full_controller_or_package_imported=False,actual_FD_or_native_executed=False,actual_host_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,release_accepted=False)
if __name__=='__main__':
    report=dict(complete=False,checks=checks);started=time.monotonic()
    try:report=main()
    finally:report.update(count=len(checks),seconds=time.monotonic()-started);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
