"""I run my original checker component on a separately allocated hosted ARM worker."""
from pathlib import Path
import datetime,hashlib,json,os,signal,subprocess,time,shutil
PIN='5682123ece687f19f17925b432167e678f3f217f'
ROOT=Path(os.environ['CHECKER_PRODUCT_ROOT']).resolve()
BASE=Path(os.environ['CHECKER_EVIDENCE_ROOT']).resolve()
OUT=BASE/'complete-cohort'
OUT.mkdir(exist_ok=False)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
    temp=p.with_suffix(p.suffix+'.new');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(p)
def allocation():
    assert os.environ['GITHUB_ACTIONS']=='true'
    assert os.environ['RUNNER_ARCH']=='ARM64'
    assert os.uname().sysname=='Linux' and os.uname().machine=='aarch64'
allocation()
for key in ('NANO_SHADOW_TIMEOUT_SECONDS','NANO_REJECTED_DECLARATION_COMPILER','PYTHONOPTIMIZE','CMD_TIMEOUT','TEST_TIMEOUT','ASAN_OPTIONS','UBSAN_OPTIONS','LSAN_OPTIONS','CFLAGS','CPPFLAGS','LDFLAGS','CC','MAKEFLAGS','MAKEFILES','PYTHONPATH','LD_PRELOAD','CPATH','COMPILER_PATH','GCC_EXEC_PREFIX','LIBRARY_PATH'):
    assert key not in os.environ,key
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==PIN
names=subprocess.check_output(['git','ls-files','-z','--',':!:docs/**'],cwd=ROOT).decode().split('\0')
paths=sorted({n for n in names if n and (ROOT/n).is_file()})
def guards():return {n:sha(ROOT/n) for n in paths}
provider=Path('/usr/bin/cc').resolve()
products=['bin/nanoc_c','bin/nano_virt','bin/nano_vm','bin/nanoisa','bin/nvm2c','bin/nano_aot_runtime.o']
provider_before=sha(provider);before=guards();save(OUT/'source-before.json',before)
top=subprocess.check_output(['git','ls-tree','--name-only',PIN],cwd=ROOT,text=True).splitlines()
listing=subprocess.check_output(['git','ls-tree','-r','-z',PIN,'--',*[n for n in top if n!='docs']],cwd=ROOT)
entries={}
for row in listing.split(b'\0'):
    if row:
        header,name=row.split(b'\t',1);mode,kind,oid=header.decode().split()
        entries[name.decode()]=dict(mode=mode,kind=kind,oid=oid)
checked={}
for name,digest in before.items():
    raw=(ROOT/name).read_bytes();entry=entries[name]
    assert entry['kind']=='blob' and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==entry['oid'],name
    checked[name]=dict(sha256=digest,git_blob=entry['oid'])
save(OUT/'materialized-head-blobs.json',checked)
qualified_trees={'src':'c1ff12e8707673e788da6a5642ca52c5e966f6a0','src_nano':'210632624a8d3a83af2ec85fe76e3fde8ef22278','std':'f2eb11551f7fbe04e5432cdef284036befad217f','stdlib':'7285a645518f2652ef0ae2e71124bf0716415437','modules':'b4a6944f3c818eccc1a2e3695a82e95738ffb979'}
actual_trees={n:subprocess.check_output(['git','rev-parse',PIN+':'+n],cwd=ROOT,text=True).strip() for n in qualified_trees}
assert actual_trees==qualified_trees
save(OUT/'compiler-source-diff.json',dict(base='4e0d06879c',head=PIN,method='I check the exact qualified compiler subtree identities; my independent reader rechecks the canonical4e0d diff.',qualified_trees=qualified_trees,actual_trees=actual_trees,diff_names=''))
status=subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all','--','src','src_nano','std','stdlib','modules','schema','spec','tools','scripts','tests','Makefile.gnu'],cwd=ROOT,text=True)
(OUT/'product-status-before.txt').write_text(status);assert not status,status
providers={}
for name in ['cc','make','python3','ld']:
    path=Path('/usr/bin/cc') if name=='cc' else Path(shutil.which(name))
    providers[name]=dict(path=str(path),resolved=str(path.resolve()),sha256=sha(path.resolve()),version=subprocess.check_output([str(path),'--version'],stderr=subprocess.STDOUT,text=True))
save(OUT/'providers.json',dict(uname=list(os.uname()),tools=providers,environment={k:os.environ[k] for k in ['PATH','LD_LIBRARY_PATH'] if k in os.environ},environment_admission='I preserve the operator library search path and refuse the compiler, preload, Python and Make overrides listed in my controller.'))
state=dict(product_revision=PIN,observer_revision=os.environ['CHECKER_OBSERVER_REVISION'],executor='github-hosted-linux-arm64',local_worker_lease=False,source_guard_count=len(before),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),passed=False,whole_release=False,commands=[])
save(OUT/'state.json',state)
(OUT/'tmp').mkdir();environment=dict(os.environ,TMPDIR=str(OUT/'tmp'))
make=['make','-f','Makefile.gnu','-j1','CC=/usr/bin/cc']
def run(label,argv,limit,env):
    allocation();d=OUT/label;d.mkdir();state['phase']=label;save(OUT/'state.json',state)
    started=time.monotonic();failure=None
    with (d/'stdout').open('wb') as so,(d/'stderr').open('wb') as se:
        p=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=so,stderr=se,start_new_session=True)
        state['active_pid']=p.pid;save(OUT/'state.json',state)
        try:
            while p.poll() is None:
                allocation()
                if time.monotonic()-started>=limit:raise TimeoutError('original observer deadline')
                try:p.wait(timeout=min(1,max(.01,limit-(time.monotonic()-started))))
                except subprocess.TimeoutExpired:pass
        except BaseException as exc:
            failure=repr(exc)
            if p.poll() is None:os.killpg(p.pid,signal.SIGKILL);p.wait()
    after=guards();save(d/'source-after.json',after)
    record=dict(argv=argv,exit=p.returncode,deadline_seconds=limit,seconds=time.monotonic()-started,failure=failure,guards_match=before==after,compiler_before=provider_before,compiler_after=sha(provider),environment={k:env[k] for k in ('TMPDIR','ASAN_OPTIONS') if k in env})
    save(d/'result.json',record);state['commands'].append(record);state.pop('active_pid',None);save(OUT/'state.json',state)
    assert failure is None and p.returncode==0,(label,record)
    assert before==after and provider_before==sha(provider)
    saved=d/'retained-products';saved.mkdir()
    candidates=([ROOT/'obj/test_checker_rejected_declarations',ROOT/'obj/test_checker_owned_contexts'] if label=='normal' else list((OUT/'sanitized-obj').glob('test_checker_*')) if label=='sanitized' else [])
    for source in candidates:
        if source.is_file():
            raw=source.read_bytes()
            if label=='normal':assert b'__asan_init' not in raw and b'__ubsan_handle_' not in raw
            else:assert b'__asan_init' in raw and b'__ubsan_handle_' in raw
            shutil.copy2(source,saved/source.name)
    return d
assert not (ROOT/'bin/nanoc_c').exists(), 'I require a fresh C-seed build.'
run('prerequisites',make+['bin/nanoc_c'],600,environment)
product_before={n:sha(ROOT/n) for n in products if (ROOT/n).is_file()};save(OUT/'products-before.json',product_before)
assert 'bin/nanoc_c' in product_before
(OUT/'current-products').mkdir();shutil.copy2(ROOT/'bin/nanoc_c',OUT/'current-products/nanoc_c')
source_out=OUT/'current-source'
for name in ['src/typechecker.c','tests/test_checker_rejected_declarations.c','tests/test_checker_rejected_declarations.py','tests/test_checker_owned_contexts.c','Makefile.gnu']:
    target=source_out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
normal=run('normal',make+['test-checker-rejected-declarations','test-checker-rejected-declaration-cli','test-checker-owned-contexts','test-eval-builtin-resolution','test-env-string-binding-hint','test-env-symbol-index','test-eval','test-env-scoping'],900,environment)
flags='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
san=run('sanitized',make+['OBJ_DIR='+str(OUT/'sanitized-obj'),'COMPILER_INPUT_ARCHIVE='+str(OUT/'sanitized-inputs.a'),'CFLAGS='+flags,'LDFLAGS=-lm -fsanitize=address,undefined','test-checker-rejected-declarations','test-checker-owned-contexts'],600,dict(environment,ASAN_OPTIONS='detect_leaks=1'))
product_after={n:sha(ROOT/n) for n in product_before};save(OUT/'products-after.json',product_after);assert product_after==product_before
import re
expected=[('legal-name',False,True),('legal-name',True,True),('orphan-shadow',False,False),('orphan-shadow',True,False),('reserved-with-shadow',False,False),('reserved-without-shadow',False,False)]
for phase in ['normal','sanitized']:
    output=(OUT/phase/'stdout').read_text()
    records=[json.loads(line) for line in output.splitlines() if line.startswith('{"case":') and '"accepted":' in line]
    assert [(r['case'],r['module'],r['accepted']) for r in records]==expected
cli=(OUT/'normal/stderr').read_text()
for name in ['test_legal_renamed_function_executes','test_reserved_declaration_with_and_without_shadow']:
    assert cli.count(f'{name} (tests.test_checker_rejected_declarations.RejectedDeclarations.{name}) ... ok')==1
summary=re.search(r'^Ran (\d+) tests in ([0-9.]+)s\n\n([^\n]+)',cli,re.M)
assert summary and summary[1]=='2' and summary[3]=='OK'
for name,row in providers.items():assert sha(Path(row['resolved']))==row['sha256']
save(OUT/'providers-after.json',{n:sha(Path(r['resolved'])) for n,r in providers.items()})
state.update(direct_cases_per_build=6,cli_methods=2,invalid_subcases_in_unchanged_source=4,legal_native_execution=True,passed=True,phase='passed',ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),products_match=True)
save(OUT/'state.json',state);save(OUT/'result.json',state);print(json.dumps(state,indent=2))
