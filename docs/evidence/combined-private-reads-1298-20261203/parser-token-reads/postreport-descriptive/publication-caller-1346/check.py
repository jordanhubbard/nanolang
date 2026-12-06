"""I preserve source/data controls and qualify real guarded-prefix fixture retention."""
from pathlib import Path
import ast,hashlib,json,os,sys,time,types
D=Path(__file__).resolve().parent;B=D.parent;checks=[];runtime_reports=[]
def need(label,value):
    if not value:raise AssertionError(label)
    checks.append(label)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode()
def raised(label,action,expected=None,identity=None):
    try:action()
    except BaseException as error:need(label,error is identity if identity is not None else isinstance(error,expected));return error
    raise AssertionError('I expected refusal: '+label)
def module(name,raw,path,*,optimize=None):
    need('fresh trusted snapshot '+name,name not in sys.modules);m=types.ModuleType(name);m.__file__=str(path);sys.modules[name]=m;exec(compile(raw,str(path),'exec',dont_inherit=True,optimize=sys.flags.optimize if optimize is None else optimize),m.__dict__);return m

def main():
    config=json.loads(Path(sys.argv[1]).read_bytes());sources={n:(D/p).read_bytes() for n,p in config['paths'].items()}
    for n,digest in config['files'].items():need('trusted current input '+n,sha(sources[n])==digest)
    version=sys.version.split()[0];entry=config['interpreters'].get(version,{})
    need('exact interpreter identity',sys.executable==entry.get('executable') and sys.version==entry.get('sys_version') and sha(Path(sys.executable).read_bytes())==entry.get('executable_sha256'))
    need('real isolated no-site no-bytecode startup',sys.flags.isolated==sys.flags.no_site==sys.flags.no_user_site==sys.flags.ignore_environment==sys.flags.dont_write_bytecode==sys.flags.safe_path==1 and sys.flags.optimize in (0,1) and 'site' not in sys.modules)
    old_path=(D/config['paths']['old_check']).resolve(strict=True);old=module('publication_caller_preserved_controls',sources['old_check'],old_path);need('preserved physical old harness path',old.E==old_path.parent)
    aliases=('reader_git_tree','reader_source','reader_roots','fixture_protocol','held_writer','reader_fixture_protocol','reader_control_capture','reader_publication','reader_epoch','reader_control_document');before={n:sys.modules.get(n) for n in aliases};need('no preexisting static reader aliases',all(v is None for v in before.values()));saved_argv=sys.argv[:];old_report=None;cleanup=[]
    try:
        sys.argv=[str(old_path),str((D/config['paths']['old_config']).resolve(strict=True))];old_report=old.main()
        need('all preserved4358controls and static epoch',old_report['complete'] is True and old_report['count']==len(old_report['checks'])==4358 and old_report['static_epoch_reproduced'] is True and old_report['graph_instances']==17 and old_report['graph_files']==15)
        reader=sys.modules['reader_control_document'].publication;need('selected actual reader bytes identity',Path(reader.__file__).name=='reader_publication.py' and sources['reader_publication.py']==(old_path.parent/'readers/reader_publication.py').read_bytes())
    finally:
        sys.argv=saved_argv
        for n in aliases:
            if n in sys.modules:sys.modules.pop(n);cleanup.append(n)
    need('exact ten owned static aliases removed',sorted(cleanup)==sorted(aliases) and all(n not in sys.modules for n in aliases))
    helper_check=module('publication_caller_runtime_util',sources['runtime_check'],(D/config['paths']['runtime_check']).resolve(strict=True));helper_check.need=need;helper_check.raised=raised
    helper=module('publication_caller_runtime_contexts',sources['runtime_cases'],(D/config['paths']['runtime_cases']).resolve(strict=True));caller=module('publication_caller_prefix_cases',sources['caller_cases.py.txt'],D/'caller_cases.py.txt');bootstrap=module('publication_caller_actual_bootstrap',sources['observer_bootstrap.py'],(D/config['source_root']).resolve(strict=True)/'observer_bootstrap.py',optimize=0)
    h=types.SimpleNamespace(need=need,raised=raised,sha=sha,encode=encode,module=module,sources=sources,bootstrap=bootstrap,source_root=(D/config['source_root']).resolve(strict=True),manifest_path=(D/config['manifest']).resolve(strict=True),manifest_sha=config['manifest_sha256'],census=json.loads(sources['import-census.json']),schedule=json.loads(sources['schedule-v2.json']),runtime_reports=runtime_reports,mode_root=D/'runs'/config['mode_labels'][version+('-opt' if sys.flags.optimize else '')],reader_fence=helper_check.reader_fence)
    need('exact selected external manifest',sha(h.manifest_path.read_bytes())==h.manifest_sha=='7cb3552e73fc57f3afc3f507db64122313461d0f52feafe5e8faec372df22d57')
    prefixes,census=caller.prepare(h)
    with helper_check.safety() as hits:
        if sys.flags.optimize:runtime=helper_check.optimized_refusal(h)
        else:runtime=caller.run(h,helper,prefixes,reader,sources['reader_publication.py'],(D/config['paths']['reader_publication.py']).resolve(strict=True))
        need('finite producer process signal thread network guards zero calls',hits==[])
    for n,digest in config['files'].items():need('final input pin '+n,sha((D/config['paths'][n]).read_bytes())==digest)
    return dict(complete=True,count=len(checks),checks=checks,preserved_source_data_checks=old_report['checks'],preserved_source_data_count=4358,static_epoch_reproduced=True,version=sys.version,executable=sys.executable,flags={n:getattr(sys.flags,n) for n in ('isolated','no_site','dont_write_bytecode','safe_path','ignore_environment','optimize')},optimized=bool(sys.flags.optimize),runtime=runtime,runtime_reports=runtime_reports,whole_function_census=census,owned_static_aliases_removed=cleanup,source_prefix_only=True,historical_statement_uses_selected_library=True,actual_controller_module_initialization=not bool(sys.flags.optimize),owner_init_executed=False,owner_lifecycle_executed=False,whole_control_executed=False,actual_native_caller_executed=False,producer_prepare_or_main_executed=False,native_helper_executed=False,workflow_or_build_executed=False,source_host_authenticated=False,independent_full_reader_checked=False,whole_main_approved=False,native_execution=False,release_accepted=False)
if __name__=='__main__':
    report=dict(complete=False,checks=checks,runtime_reports=runtime_reports);started=time.monotonic()
    try:report=main()
    finally:report.update(count=len(checks),seconds=time.monotonic()-started);print(json.dumps(report,sort_keys=True,separators=(',',':')),flush=True)
