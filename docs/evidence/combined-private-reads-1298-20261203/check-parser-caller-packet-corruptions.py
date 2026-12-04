"""I require specific full-packet refusals without executing a retained native image."""
import argparse,copy,hashlib,json,os,re,shutil,stat,struct,subprocess,sys,tempfile,time,warnings,zipfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for name in ['root','repo','out']:p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();assert not a.out.exists()
reader=Path(__file__).with_name('read-parser-caller-focused-packets.py')
assert hashlib.sha256(reader.read_bytes()).hexdigest()=='47aaa6fa2b9105973fb178b93fa694c92fb9cd97411e23123e21f52c9a5f9547'
HEAD='766c9c6534ece8baae4f1a6ea03940c74be142eb';RUN=47309771804
base={name:json.loads((a.root/name).read_text()) for name in ['run.json','jobs.json','artifacts.json']}
metadata=base['artifacts.json']['artifacts'];qualification=[m for m in metadata if m['name'].startswith('combined-private-reads-')]
target,=[m for m in qualification if '-ubuntu-latest-gcc-normal-' in m['name']]
extra=next(m for m in metadata if m not in qualification)
sanitized=next(m for m in qualification if '-ubuntu-latest-gcc-san-' in m['name'])
# I place the chosen profile first only in these negative-control metadata copies.
base['artifacts.json']['artifacts']=[target]+[m for m in metadata if m is not target]
sha=lambda b:hashlib.sha256(b).hexdigest()
scratch=Path(tempfile.mkdtemp(prefix='combined-corruptions-',dir=str(a.out.parent)))
(scratch/'harness.py').write_bytes(Path(__file__).read_bytes());(scratch/'reports').mkdir()
with zipfile.ZipFile(a.root/(str(target['id'])+'.zip')) as z:
    originals={n:z.read(n) for n in z.namelist()}
with zipfile.ZipFile(a.root/(str(extra['id'])+'.zip')) as z:
    extra_originals={n:z.read(n) for n in z.namelist()}
rows=[]
def number(fragment):
    exact=fragment.startswith('EXACT:');needle=fragment[6:] if exact else fragment
    lines=[i for i,line in enumerate(reader.read_text().splitlines(),1) if (line.strip()==needle.strip() if exact else needle in line)]
    assert len(lines)==1,(fragment,lines)
    return lines[0]
def jload(files,name):return json.loads(files[name])
def jput(files,name,value):files[name]=(json.dumps(value,indent=2)+'\n').encode()
def refresh(files):
    manifest=jload(files,'artifacts.json')
    for n in list(manifest):
        if n not in files:del manifest[n]
    for n,b in files.items():
        if n!='artifacts.json':manifest[n]=dict(size=len(b),sha256=sha(b))
    jput(files,'artifacts.json',manifest)
def rewrite(path,files,duplicate=None,symlink=False):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        def emit(name,body):
            info=zipfile.ZipInfo(name);info.create_system=3;info.external_attr=(stat.S_IFREG|0o644)<<16;z.writestr(info,body)
        for name,body in files.items():emit(name,body)
        if duplicate:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',UserWarning);emit(duplicate,files[duplicate])
        if symlink:
            info=zipfile.ZipInfo('control-link');info.create_system=3
            info.external_attr=(stat.S_IFLNK|0o777)<<16;z.writestr(info,b'target')
def meta_for(document,artifact):
    return next(m for m in document['artifacts.json']['artifacts'] if m['id']==artifact)
def check(label,expected,mutate=None,kind=None,git_spec=None,core_meta=None,expected_exception="AssertionError",lambda_tail=False,missing_member=None):
    folder=scratch/label;folder.mkdir();document=copy.deepcopy(base)
    changed=None;details={};files=None
    if kind:
        chosen=extra if kind.startswith('extra') else (core_meta or target)
        if core_meta:document['artifacts.json']['artifacts']=[copy.deepcopy(chosen)]+[m for m in document['artifacts.json']['artifacts'] if m['id']!=chosen['id']]
        changed=folder/(str(chosen['id'])+'.zip')
        if kind.endswith('crc'):
            raw=bytearray((a.root/(str(chosen['id'])+'.zip')).read_bytes())
            with zipfile.ZipFile(a.root/(str(chosen['id'])+'.zip')) as z:offset=z.start_dir
            assert raw[offset:offset+4]==b'PK\x01\x02';raw[offset+16]^=1;changed.write_bytes(raw)
            details['central_directory_crc_byte']=offset+16
        elif kind=='raw-zip':
            raw=bytearray((a.root/(str(chosen['id'])+'.zip')).read_bytes());raw[0]^=1;changed.write_bytes(raw)
        else:
            if core_meta:
                with zipfile.ZipFile(a.root/(str(chosen['id'])+'.zip')) as z:files={n:z.read(n) for n in z.namelist()}
            else:files=dict(extra_originals if kind.startswith('extra') else originals)
            if mutate:
                change=mutate(files);details=change if isinstance(change,dict) else {}
            if not kind.startswith('extra') and kind!='manifest':refresh(files)
            rewrite(changed,files,duplicate=next(iter(files)) if kind.endswith('duplicate') else None,symlink=kind=='extra-symlink')
        if kind!='raw-zip':
            m=meta_for(document,chosen['id']);body=changed.read_bytes();m.update(size_in_bytes=len(body),digest='sha256:'+sha(body))
    elif mutate:
        change=mutate(document);details=change if isinstance(change,dict) else {}
    for name,value in document.items():
        if name=='artifacts.json':value['total_count']=len(value['artifacts'])
        if name=='jobs.json':value['total_count']=len(value['jobs'])
        (folder/name).write_text(json.dumps(value)+'\n')
    for m in metadata:
        destination=folder/(str(m['id'])+'.zip')
        if not destination.exists():destination.symlink_to((a.root/(str(m['id'])+'.zip')).resolve())
    environment=dict(os.environ)
    if git_spec:
        stub=folder/'tools';stub.mkdir();real_git=shutil.which('git');assert real_git
        code='''#!INTERPRETER
import os,subprocess,sys
real=REAL
if sys.argv[1:]==['show',SPEC]:
 b=bytearray(subprocess.check_output([real,*sys.argv[1:]]));b[0]^=1;sys.stdout.buffer.write(b)
else:os.execv(real,[real,*sys.argv[1:]])
'''.replace('INTERPRETER',sys.executable).replace('REAL',repr(real_git)).replace('SPEC',repr(git_spec))
        (stub/'git').write_text(code);(stub/'git').chmod(0o700)
        environment['PATH']=str(stub)+os.pathsep+environment['PATH'];details['git_data_query']=git_spec
    report=scratch/'reports'/(label+'.json');argv=[sys.executable,str(reader),'--root',str(folder),'--repo',str(a.repo),'--out',str(report),'--expected-head',HEAD,'--expected-run',str(RUN)]
    start=time.monotonic();proc=subprocess.run(argv,capture_output=True,text=True,timeout=300,env=environment)
    (folder/'reader.stdout').write_text(proc.stdout);(folder/'reader.stderr').write_text(proc.stderr)
    frames=[int(n) for n in re.findall(r'File "'+re.escape(str(reader))+r'", line (\d+)',proc.stderr)]
    wanted=number(expected)
    marker=expected if expected_exception=='AssertionError' and expected.startswith(('READER_GUARD_','COMBINED_','PARSER_')) else None
    expected_tail=[wanted]+([number('data=lambda n:json.loads(files[n])')] if lambda_tail else [])
    exception_tail=proc.stderr.rstrip().splitlines()[-1] if proc.stderr.rstrip() else ''
    exact_key=missing_member is None or exception_tail=='KeyError: '+repr(missing_member)
    row=dict(case=label,expected_reader_line=wanted,expected_reader_frame_tail=expected_tail,actual_reader_frames=frames,reader_exit=proc.returncode,report_absent=not report.exists(),seconds=time.monotonic()-start,details=details,reader_sha256=sha(reader.read_bytes()),passed=proc.returncode!=0 and not report.exists() and bool(frames) and frames[-len(expected_tail):]==expected_tail and exact_key and (marker is None or marker in proc.stderr) and (exception_tail==expected_exception or exception_tail.startswith(expected_exception+':')))
    if changed:row.update(mutated_archive_sha256=sha(changed.read_bytes()),mutated_archive_bytes=changed.stat().st_size)
    rows.append(row);(scratch/'controls.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(row),flush=True)
    assert row['passed'],label
    # I preserve the mutation recipe, metadata, exact archive hash and stderr;
    # my original provider archives stay untouched. I discard only this derived ZIP.
    if changed:changed.unlink()

def edit_json(name,edit):
    def apply(files):
        value=jload(files,name);edit(value);jput(files,name,value);return dict(member=name)
    return apply
# I corrupt coherent parser members after refreshing both member and provider digests.
check('parser-wrapper-bytes','PARSER_WRAPPER_BYTES',lambda f:f.__setitem__('parser-admission-wrapper.py',f['parser-admission-wrapper.py']+b'\n# control\n'),kind='core')
check('parser-admission-parent','PARSER_SOURCE_ADMISSION',edit_json('parser-admission.json',lambda d:d.__setitem__('parent','0'*40)),kind='core')
check('parser-admission-path','PARSER_SOURCE_ADMISSION',edit_json('parser-admission.json',lambda d:d.__setitem__('only_extra_product_path','src/env.c')),kind='core')
check('parser-admission-source-changes','PARSER_SOURCE_ADMISSION',edit_json('parser-admission.json',lambda d:d['source_changes'].append('src/module_builder.c')),kind='core')
check('parser-wrapper-missing','PARSER_WRAPPER_BYTES',lambda f:f.pop('parser-admission-wrapper.py'),kind='core',expected_exception='KeyError',missing_member='parser-admission-wrapper.py')
check('parser-admission-missing','PARSER_SOURCE_ADMISSION',lambda f:f.pop('parser-admission.json'),kind='core',expected_exception='KeyError',lambda_tail=True,missing_member='parser-admission.json')
check('seventh-qualification',"assert len(jobs)==6 and len(metadata)==6",lambda d:d['artifacts.json']['artifacts'].append(dict(target,id=999000001,name='combined-private-reads-extra-'+HEAD)))
check('extra-job',"assert len(jobs)==6 and len(metadata)==6",lambda d:d['jobs.json']['jobs'].append(dict(d['jobs.json']['jobs'][0],id=999000002,name='extra-job')))
check('duplicate-artifact-id',"assert len({row['id'] for row in artifact_document['artifacts']})",lambda d:meta_for(d,extra['id']).__setitem__('id',target['id']))
check('duplicate-artifact-name',"assert len({row['name'] for row in artifact_document['artifacts']})",lambda d:meta_for(d,extra['id']).__setitem__('name',next(m['name'] for m in metadata if m not in qualification and m['id']!=extra['id'])))
check('fifth-capsule','COMBINED_EXTRA_ARTIFACT_NAMESPACE',lambda d:d['artifacts.json']['artifacts'].append(dict(extra,id=999000003,name='capture-assembler-names-Linux-X64-000000000000')))
check('unknown-capsule-name','COMBINED_EXTRA_ARTIFACT_NAMESPACE',lambda d:meta_for(d,extra['id']).__setitem__('name','unrecognized-control'))
for label,key,value in [('capsule-wrong-run','id',RUN+1),('capsule-wrong-head','head_sha','2'*40)]:
    check(label,"EXACT:assert meta['workflow_run']['id']==RUN and meta['workflow_run']['head_sha']==HEAD and not meta['expired']",lambda d,k=key,v=value:meta_for(d,extra['id'])['workflow_run'].__setitem__(k,v))
check('capsule-expired',"EXACT:assert meta['workflow_run']['id']==RUN and meta['workflow_run']['head_sha']==HEAD and not meta['expired']",lambda d:meta_for(d,extra['id']).__setitem__('expired',True))
check('capsule-size',"EXACT:assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest']",lambda d:meta_for(d,extra['id']).__setitem__('size_in_bytes',extra['size_in_bytes']+1))
check('capsule-digest',"EXACT:assert len(raw)==meta['size_in_bytes'] and 'sha256:'+sha(raw)==meta['digest']",lambda d:meta_for(d,extra['id']).__setitem__('digest','sha256:'+'0'*64))
check('capsule-crc',"assert archive.testzip() is None and len(archive.namelist())",kind='extra-crc')
check('capsule-duplicate',"assert archive.testzip() is None and len(archive.namelist())",kind='extra-duplicate')
check('capsule-traversal',"assert all(not Path(n).is_absolute() and '..' not in Path(n).parts and '\\\\' not in n for n in archive.namelist())",lambda f:f.__setitem__('../outside',b'control'),kind='extra-member')
check('capsule-symlink',"assert all(not info.is_dir() and stat.S_IFMT(info.external_attr>>16) in [0,stat.S_IFREG] for info in archive.infolist())",kind='extra-symlink')
for path in ['scripts/ci_combined_private_reads.py','scripts/ci_selfhosted_compound_audit.py','.github/workflows/combined-private-reads.yml','Makefile.gnu']:
    check('pinned-'+Path(path).name,'COMBINED_PINNED_INPUT',git_spec=HEAD+':'+path)
check('baseline-make-prefix','make_old==base_make',git_spec='95e13b7962f7daf619a637ac060d21f222baa65c:Makefile.gnu')
check('provider-zip-byte','len(raw)==meta[\'size_in_bytes\'] and \'sha256:\'+sha(raw)==meta[\'digest\'],',kind='raw-zip')
check('qualification-crc','READER_GUARD_5991aefe3bc4',kind='core-crc')
check('qualification-duplicate','READER_GUARD_bae0e77423f6',kind='core-duplicate')
check('qualification-missing-member','assert set(files)==expected_members',lambda f:f.pop('fixture-results.json'),kind='core')
check('manifest-row','for name,row in manifest.items():assert row==dict',edit_json('artifacts.json',lambda d:d[next(iter(d))].__setitem__('sha256','0'*64)),kind='manifest')
check('member-without-manifest','for name,row in manifest.items():assert row==dict',lambda f:f.__setitem__('candidate-evaluator.bytes',f['candidate-evaluator.bytes']+b'X'),kind='manifest')
for unit in ['env','builtins_registry','eval']:
    name='candidate-'+unit+'.code'
    check('code-'+unit,'COMBINED_CODE_DIGEST',lambda f,n=name:f.__setitem__(n,bytes([f[n][0]^1])+f[n][1:]),kind='core')
def single_gate(files):
    files['private_only-env.code']=files['disabled-env.code'];d=jload(files,'three-gate-code-controls.json');d['code_sha256']['private_only']['env']=sha(files['private_only-env.code']);jput(files,'three-gate-code-controls.json',d)
check('single-gate-attribution','COMBINED_SINGLE_GATE',single_gate,kind='core')
def all_gate(files):
    files['candidate-env.code']=files['disabled-env.code'];d=jload(files,'three-gate-code-controls.json');d['code_sha256']['candidate']['env']=sha(files['candidate-env.code']);jput(files,'three-gate-code-controls.json',d)
check('all-gate-attribution','COMBINED_ALL_GATE',all_gate,kind='core')
def image(files):
    name='images/candidate/env.o';files[name]=files['images/disabled/env.o']
    for table in ['images-before.json','images-after.json']:
        d=jload(files,table)
        for row in d.values():
            if row['retained']==name:row['sha256']=sha(files[name])
        jput(files,table,d)
check('actual-env-object-replay','COMBINED_CODE_REPLAY',image,kind='core')
def evaluator(files):
    name='candidate-evaluator.bytes';files[name]=bytes([files[name][0]^1])+files[name][1:]
    d=jload(files,'production-object-controls.json');d['function_sha256']['candidate']=sha(files[name]);jput(files,'production-object-controls.json',d)
check('actual-evaluator-replay','namespace[\'function_bytes\'](files[\'images/\'+role+\'/eval.o\']',evaluator,kind='core')
check('gate-file',"assert files[role+'.mk']==",lambda f:f.__setitem__('candidate.mk',b'override CFLAGS += -DNANO_DISABLE_PRIVATE_VALUE_COPY\n'),kind='core')
def command(d):
    row=next(r for r in d if r['label']=='baseline-fixture-build');row['argv'][row['argv'].index('-j2')]='-j3'
check('command-argv',"argv,cwd,timeout=expected_commands[row['label']];assert row['argv']==argv",edit_json('commands.json',command),kind='core')
def flags(files):
    name='baseline-fixture-build.stdout';files[name]=files[name].replace(b'-O3',b'-O2')
    d=jload(files,'production-object-controls.json');table=d['compile_flags']['baseline']
    for group in ['production','fixtures']:
        for key,values in table[group].items():table[group][key]=['-O2' if v=='-O3' else v for v in values]
    jput(files,'production-object-controls.json',d)
check('compile-optimization-flag',"assert ('-O1' in values)==(mode=='san')",flags,kind='core')
check('leak-source','COMBINED_LEAK_SOURCE',lambda f:f.__setitem__('positive-leak.c',f['positive-leak.c'].replace(b'malloc(1337)',b'malloc(1338)')),kind='core',core_meta=sanitized)
def capture(files):
    d=jload(files,'eval-capture/capture.json');d['retained']+='-wrong';jput(files,'eval-capture/capture.json',d)
    v=jload(files,'validated-eval-capture.json');v['capture']=d;jput(files,'validated-eval-capture.json',v)
check('capture-retained-path',"assert capture['retained']==str(out/'eval-capture/test_eval')",capture,kind='core')
def source(d):
    row=d['candidate']['src/env.c'];row['sha256']='0'*64

def source_rows(files):
    for table in ['sources-before.json','sources-after.json']:
        d=jload(files,table);source(d);jput(files,table,d)
check('git-source-row',"assert row==({k:v for k,v in expected.items() if k!='git_blob'}",source_rows,kind='core')
def trace(files):
    name='candidate-test_prebound_record_supplement_trace.stdout';lines=files[name].splitlines(keepends=True)
    i=next(i for i,line in enumerate(lines) if line.startswith(b'[TRACE] '));del lines[i];files[name]=b''.join(lines)
check('supplement-trace-header','COMBINED_SUPPLEMENT_TRACE',trace,kind='core')
report=dict(run=RUN,head=HEAD,reader_sha256=sha(reader.read_bytes()),harness_sha256=sha(Path(__file__).read_bytes()),controls=rows,all_specific_refusals_pass=all(r['passed'] for r in rows),native_execution=False,scratch=str(scratch),positive_full_reader_required_separately=True)
with a.out.open('x') as output:output.write(json.dumps(report,indent=2)+'\n')
