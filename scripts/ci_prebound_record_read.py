"""I qualify reuse of a selected record receiver without release acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import shlex
import struct
import signal
import subprocess
import time
import traceback
import ci_selfhosted_compound_audit as guard

BASE='92311175f86b78a3c20f1a53af992f15e09556fb'
MARKER='# I compare actual receiver reads with counters absent and in separate observers.'
STRICT='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
LEAK_SOURCE='#include <stdlib.h>\n#include <pthread.h>\nstatic void *abandon(void *arg) { (void)arg; void *p=malloc(1337); if(!p) return (void*)1; ((volatile char*)p)[0]=1; return NULL; }\nint main(void) { pthread_t thread; void *status=(void*)1; if(pthread_create(&thread,NULL,abandon,NULL)||pthread_join(thread,&status)) return 2; return status ? 2 : 0; }\n'


def function_bytes(raw, darwin, name='eval_expression_impl'):
    """I extract one named function from its actual native object, without execution."""
    guard.native_image(raw,darwin)
    if not darwin:
        section_offset=struct.unpack_from('<Q',raw,40)[0]
        section_size,section_count=struct.unpack_from('<HH',raw,58)
        assert section_size==64 and section_offset+section_size*section_count<=len(raw)
        sections=[struct.unpack_from('<IIQQQQIIQQ',raw,section_offset+i*section_size) for i in range(section_count)]
        hits=[]
        for section in sections:
            if section[1]!=2:continue
            assert section[9]==24 and section[5]%24==0 and section[4]+section[5]<=len(raw)
            names=sections[section[6]];strings=raw[names[4]:names[4]+names[5]]
            for offset in range(section[4],section[4]+section[5],24):
                string,info,other,index,start,size=struct.unpack_from('<IBBHQQ',raw,offset)
                assert string<len(strings)
                symbol=strings[string:strings.index(b'\0',string)]
                if symbol!=name.encode() or info&15!=2:continue
                assert index<len(sections) and size>0
                text=sections[index];assert text[1]==1 and text[2]&4 and text[3]<=start and start+size<=text[3]+text[5]
                begin=text[4]+start-text[3]
                assert begin+size<=len(raw)
                hits.append(raw[begin:begin+size])
        assert len(hits)==1
        return hits[0]
    command_count,command_bytes=struct.unpack_from('<II',raw,16)
    assert 32+command_bytes<=len(raw)
    offset=32;sections=[];symbols=None
    for _ in range(command_count):
        command,size=struct.unpack_from('<II',raw,offset)
        assert size>=8 and offset+size<=32+command_bytes
        if command==0x19:
            count=struct.unpack_from('<I',raw,offset+64)[0]
            assert size==72+80*count
            for i in range(count):
                position=offset+72+i*80
                address,length,file_offset=struct.unpack_from('<QQI',raw,position+32)
                sections.append(dict(name=raw[position:position+16].split(b'\0')[0],address=address,size=length,offset=file_offset))
        if command==2:
            assert symbols is None
            symbols=struct.unpack_from('<IIII',raw,offset+8)
        offset+=size
    assert offset==32+command_bytes and symbols is not None
    symbol_offset,count,string_offset,string_size=symbols
    assert symbol_offset+count*16<=len(raw) and string_offset+string_size<=len(raw)
    strings=raw[string_offset:string_offset+string_size];rows=[]
    for i in range(count):
        string,kind,section,description,value=struct.unpack_from('<IBBHQ',raw,symbol_offset+i*16)
        assert string<len(strings)
        if kind&0xe0 or kind&0x0e!=0x0e:continue
        rows.append((strings[string:strings.index(b'\0',string)],section,value))
    hits=[r for r in rows if r[0]==('_'+name).encode()];assert len(hits)==1
    _,section,start=hits[0];assert 0<section<=len(sections)
    text=sections[section-1];assert text['name']==b'__text'
    end=min([value for _,index,value in rows if index==section and value>start]+[text['address']+text['size']])
    assert text['address']<=start<end<=text['address']+text['size']
    begin=text['offset']+start-text['address'];end=text['offset']+end-text['address']
    assert end<=len(raw)
    return raw[begin:end]


def prepare_cold_sources(roles, out, darwin):
    """I retain only the known assembler probe outputs before cold product builds."""
    retained = {}
    inventory = {}
    objects = {'cJSON.o', 'utf8.o', 'runtime/module_build_dir.o',
               'runtime/ffi_loader.o', 'test_module_generation_probe', 'build_bootstrap/schema.stamp'}
    allowed = objects | {name[:-2]+'.d' for name in objects if name.endswith('.o')} | {'test_module_generation_probe.d'}
    for role, source in roles.items():
        obj, binary = source/'obj', source/'bin'
        if role == 'candidate' and not darwin:
            assert obj.is_dir() and not obj.is_symlink()
            assert binary.is_dir() and not binary.is_symlink()
            entries = list(obj.rglob('*'))
            inventory[role] = {path.relative_to(obj).as_posix(): ('symlink' if path.is_symlink() else 'file' if path.is_file() else 'directory' if path.is_dir() else 'other') for path in entries}
            guard.save(out/'cold-filesystem-before.json', inventory)
            assert all(not path.is_symlink() for path in entries)
            assert all(path.is_file() or path.relative_to(obj).as_posix() in {'runtime', 'eval', 'build_bootstrap'} and path.is_dir() for path in entries)
            files = {path.relative_to(obj).as_posix(): path for path in entries if path.is_file()}
            assert objects <= files.keys() <= allowed, sorted(files)
            assert files['build_bootstrap/schema.stamp'].read_bytes() == b''
            assert {path.name for path in binary.iterdir()} == {'nano_as_capture.so'}
            provider = binary/'nano_as_capture.so'
            assert provider.is_file() and not provider.is_symlink()
            retained[role] = {'objects': {name: {'size': path.stat().st_size, 'sha256': guard.sha(path.read_bytes())} for name, path in files.items()},
                              'provider': {'size': provider.stat().st_size, 'sha256': guard.sha(provider.read_bytes())}}
            destination = out/'provisioned-obj'
            assert not os.path.lexists(destination)
            obj.rename(destination)
            assert all(guard.sha((destination/name).read_bytes()) == row['sha256'] for name, row in retained[role]['objects'].items())
        else:
            assert not os.path.lexists(binary)
        assert not any(os.path.lexists(source/name) for name in ['obj', 'lib', 'build', '.cache', '.nanoc_cache'])
    return retained


def qualify():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler',required=True)
    parser.add_argument('--profile',choices=['normal','san'],required=True)
    args=parser.parse_args()
    assert os.environ['RUNNER_ENVIRONMENT']=='github-hosted'
    assert os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS','10')=='10'
    assert not any(n in os.environ for n in ['NANO_SHADOW_ROOT_ONLY','NANO_SHADOW_TRACE','NANO_SHADOW_PHASE_TRACE','DYLD_INSERT_LIBRARIES'])
    root=Path.cwd().resolve();out=root/'.test_output/prebound-record-read';out.mkdir(parents=True,exist_ok=True)
    save=lambda n,v:guard.save(out/n,v)
    git=lambda d,*a:subprocess.check_output(['git',*a],cwd=d)
    head=git(root,'rev-parse','HEAD').decode().strip()
    roles={'baseline':root/'.test_output/prebound-baseline','candidate':root,'disabled':root/'.test_output/prebound-disabled'}
    expected={'baseline':BASE,'candidate':head,'disabled':head}
    baseline_make=(roles['baseline']/'Makefile.gnu').read_bytes()
    old,new=(root/'Makefile.gnu').read_bytes().split(MARKER.encode())
    assert old==baseline_make+b'\n'
    addon=out/'fixture.mk';addon.write_bytes(MARKER.encode()+new)
    disable=out/'disabled.mk';disable.write_text('override CFLAGS += -DNANO_DISABLE_PREBOUND_RECORD_READ\n')
    allowed={'tests/test_env_symbol_index.c','src/eval.c','tests/test_prebound_record_read.c','tests/test_prebound_record_product.c','scripts/ci_prebound_record_read.py','scripts/capture_private_value_shell.py','Makefile.gnu','docs/ROADMAP.md','.github/workflows/prebound-record-read.yml'}
    def tree(source,revision):
        return {row.split(b'\t',1)[1].decode():row.split(b'\t',1)[0].decode() for row in git(source,'ls-tree','-rz',revision).split(b'\0') if row}
    old_tree,new_tree=tree(roles['baseline'],BASE),tree(root,head)
    changed={n for n in old_tree.keys()|new_tree.keys() if old_tree.get(n)!=new_tree.get(n)}
    assert all(n in allowed or n.startswith('docs/evidence/prebound-record-read-1298-20261203/') for n in changed),sorted(changed)
    save('source-boundary.json',dict(baseline=BASE,candidate=head,changed=sorted(changed),allowed=sorted(allowed)))
    original_index_fixture=git(roles['baseline'],'show',BASE+':tests/test_env_symbol_index.c')
    original_release=b'    env_release_array(&reclaim, array.as.array_val);\n    free(reclaim.freed);'
    repaired_release=b'    env_release_array(&reclaim, array.as.array_val);\n    free(reclaim.pending);\n    free(reclaim.freed);'
    assert original_index_fixture.count(original_release)==1
    repaired_index_fixture=(root/'tests/test_env_symbol_index.c').read_bytes()
    assert repaired_index_fixture==original_index_fixture.replace(original_release,repaired_release)
    save('symbol-index-fixture-cleanup.json',dict(original_sha256=guard.sha(original_index_fixture),repaired_sha256=guard.sha(repaired_index_fixture),only_missing_pending_free_added=True,all_original_assertions_preserved=True,issue=1339))
    fixture_paths=['tests/test_prebound_record_read.c','tests/test_prebound_record_product.c']
    fixture_sources={}
    for name in fixture_paths:
        fixture=root/name
        assert name not in old_tree
        assert fixture.is_file() and not fixture.is_symlink()
        body=fixture.read_bytes();fixture_sources[name]=dict(size=len(body),sha256=guard.sha(body))
        destination=roles['baseline']/name
        assert not os.path.lexists(destination)
        with destination.open('xb') as output:output.write(body)
        assert destination.read_bytes()==body
    save('fixture-overlays.json',dict(baseline_originals_absent=True,exclusive_creation=True,fixtures=fixture_sources))
    def source_guards():
        answer={}
        for role,source in roles.items():
            guard.PRODUCT=expected[role]
            assert git(source,'rev-parse','HEAD').decode().strip()==expected[role]
            values=guard.source_guard(source)
            for name in fixture_paths:
                body=(source/name).read_bytes()
                values[name]=dict(size=len(body),sha256=guard.sha(body))
            answer[role]=values
        return answer
    sources=source_guards();save('sources-before.json',sources)
    darwin=platform.system()=='Darwin'
    provisioning=prepare_cold_sources(roles,out,darwin)
    save('cold-build-admission.json',dict(retained_provisioning=provisioning,no_product_objects_reused=True))
    for source in roles.values():
        assert git(source,'diff','--exit-code','HEAD')==b''
    compiler=Path(shutil.which(args.compiler)).resolve(strict=True)
    selected={n:Path(shutil.which(n)).resolve(strict=True) for n in ['make','python3','nm','as','ld']}
    selected['compiler']=compiler
    if provisioning:selected['capture-provider']=root/'bin/nano_as_capture.so'
    selected['disassembler']=Path(shutil.which('otool' if darwin else 'objdump')).resolve(strict=True)
    if darwin:
        selected['sdk-settings']=Path(os.environ['SDKROOT'])/'SDKSettings.json'
        config=json.loads((root/'.test_output/retirement/capture-toolchain.json').read_text())
        save('capture-provisioning.json',config)
        selected.update({'capture-'+n:Path(row['path']).resolve(strict=True) for n,row in config['tools'].items()})
    if darwin and args.profile=='san':
        resource=Path(subprocess.check_output([compiler,'-print-resource-dir'],text=True,timeout=30).strip())
        selected['asan-runtime']=(resource/'lib/darwin/libclang_rt.asan_osx_dynamic.dylib').resolve(strict=True)
    def tool_guard():return {n:dict(path=str(p),size=p.stat().st_size,sha256=guard.sha(p.read_bytes())) for n,p in selected.items()}
    advertised={}
    for name in ['cc1','as','ld','collect2']:
        argv=[str(compiler),'-print-prog-name='+name]
        queried=subprocess.run(argv,capture_output=True,text=True,timeout=30)
        value=queried.stdout.strip()
        resolved=Path(value) if value and Path(value).is_absolute() else (Path(shutil.which(value)) if value and shutil.which(value) else None)
        advertised[name]=dict(argv=argv,exit_code=queried.returncode,stdout=queried.stdout,stderr=queried.stderr,resolved=None if resolved is None else str(resolved))
        if queried.returncode==0 and resolved is not None and resolved.is_file():selected['advertised-'+name]=resolved.resolve(strict=True)
    save('advertised-driver-tools.json',advertised)
    tools=tool_guard();save('tools-before.json',tools)
    for n,p in selected.items():
        (out/'selected-tools').mkdir(exist_ok=True);shutil.copyfile(p,out/'selected-tools'/n)
    recipe_tools=out/'recipe-tools';recipe_tools.mkdir()
    (recipe_tools/'python3').symlink_to(selected['python3'])
    save('recipe-python.json',dict(link=str(recipe_tools/'python3'),target=str(selected['python3']),sha256=guard.sha(selected['python3'].read_bytes())))
    environment=dict(os.environ,CC=str(compiler),PATH=str(recipe_tools)+os.pathsep+os.environ['PATH'],NANO_PRIVATE_COPY_CAPTURE_ROOT=str(out/'eval-capture'))
    if args.profile=='san':environment.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:abort_on_error=1',LSAN_OPTIONS='detect_leaks=1:exitcode=23',UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    save('environment.json',{n:environment.get(n) for n in ['ASAN_OPTIONS','LSAN_OPTIONS','UBSAN_OPTIONS','CC','SDKROOT','DEVELOPER_DIR','NANO_SHADOW_TIMEOUT_SECONDS','NANO_SHADOW_ROOT_ONLY']})
    commands=[];images={};result=dict(product=head,baseline=BASE,profile=args.profile,compiler=str(compiler),passed=False,qualification=False,release_accepted=False,measured_benefit_accepted=False,adopted=False,complete_spawned_tool_or_sdk_closure=False)
    def run(label,argv,source=root,seconds=600,success=True,env=None):
        admission=out/(label+'-admission');admission.mkdir();guard.admission(source,admission)
        argv=list(map(str,argv));row=dict(label=label,argv=argv,cwd=str(source),timeout_seconds=seconds,terminal=False)
        commands.append(row);save('commands.json',commands);start=time.monotonic()
        p=None;timed_out=False
        try:
            with (out/(label+'.stdout')).open('wb') as stdout,(out/(label+'.stderr')).open('wb') as stderr:
                p=subprocess.Popen(argv,cwd=source,env=env or environment,stdout=stdout,stderr=stderr,start_new_session=True)
                try:p.wait(timeout=seconds)
                except subprocess.TimeoutExpired:timed_out=True
        finally:
            if p is not None:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait(timeout=10)
                row.update(terminal=True,exit_code=p.returncode,timed_out=timed_out,elapsed_seconds=time.monotonic()-start);save('commands.json',commands)
        assert not timed_out,label
        if success:assert p.returncode==0,label
        return row
    def retain(role,path,label):
        body=path.read_bytes();guard.native_image(body,darwin)
        destination=out/'images'/role/label;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(body)
        images[str(path)]=dict(retained=str(destination.relative_to(out)),sha256=guard.sha(body))
        save('images-before.json',images)
    def make(role):
        command=[selected['make'],'-f','Makefile.gnu','-j2','CC='+str(compiler)]
        if role=='baseline':command+=['-f',addon]
        if role=='disabled':command+=['-f',disable]
        if args.profile=='san':command+=['CFLAGS='+STRICT,'LDFLAGS=-fsanitize=address,undefined -lm -lcrypto']
        return command
    try:
        run('compiler-version',[compiler,'--version'],seconds=30)
        if args.profile=='san':
            (out/'positive-leak.c').write_text(LEAK_SOURCE)
            run('positive-leak-build',[compiler,'-std=c99','-O0','-g','-pthread','-fsanitize=address,undefined','-fno-sanitize-recover=all',out/'positive-leak.c','-o',out/'positive-leak'],seconds=60)
            retain('probe',out/'positive-leak','positive-leak')
            row=run('positive-leak-run',[out/'positive-leak'],seconds=60,success=False)
            assert row['exit_code'] in [1,23,-signal.SIGABRT]
            diagnostic=(out/'positive-leak-run.stderr').read_bytes()
            assert b'LeakSanitizer: detected memory leaks' in diagnostic and b'Direct leak of 1337 byte(s)' in diagnostic
            result['positive_leak_detected']=True
        results={};production_functions={};compile_flags={}
        flavors=['semantic','counts','trace','trace_counts']
        suffixes={'semantic':'','counts':'_counts','trace':'_trace','trace_counts':'_trace_counts'}
        def normalized_output(body):
            lines=[]
            for line in body.decode().splitlines():
                if line.startswith('{"lookup_case":'):continue
                lines.append(re.sub(r'^\[TRACE\] [^\n]+ VAR_READ ', '[TRACE] CLOCK VAR_READ ',line))
            return '\n'.join(lines)
        for role,source in roles.items():
            run(role+'-fixture-build',make(role)+['obj/test_prebound_record_read'+suffixes[f] for f in flavors]+['obj/test_prebound_record_product'],source)
            retain(role,source/'obj/eval.o','eval.o')
            role_results={}
            for flavor in flavors:
                path=source/('obj/test_prebound_record_read'+suffixes[flavor])
                retain(role,path,'fixture-'+flavor)
                run(role+'-fixture-'+flavor,[path],source,60)
                stdout=(out/(role+'-fixture-'+flavor+'.stdout')).read_bytes()
                stderr=(out/(role+'-fixture-'+flavor+'.stderr')).read_bytes()
                rows=[json.loads(line) for line in stdout.decode().splitlines() if line.startswith('{')]
                cases=[row for row in rows if 'case' in row]
                counts=[row for row in rows if 'lookup_case' in row]
                assert len(cases)==(45 if flavor.startswith('trace') else 27)
                assert stdout.decode().splitlines()[-1]=='I preserve my prebound receiver values, flags, traces and wrapper state.'
                if 'counts' in flavor:
                    assert len(counts)==len(cases) and all(row['reuse_enabled']==int(role=='candidate') for row in counts)
                    assert [row['lookup_case'] for row in counts]==[row['case'] for row in cases]
                    for row in counts:
                        reused_case=row['lookup_case'] in ['plain-number','null-owner','symbol-vector-growth','new-shadow-binding','receiver-flags','owned-string-field','copied-callable-field','record-field','nested-projection']
                        if reused_case:assert row['lookups']==(1 if role=='candidate' else 2) and row['reads']==1
                else:assert not counts
                run(role+'-symbols-'+flavor,[selected['nm'],path],source,30)
                symbols=(out/(role+'-symbols-'+flavor+'.stdout')).read_bytes()
                assert (b'__asan_init' in symbols)==(args.profile=='san')
                if args.profile=='san':assert b'__ubsan_' in symbols
                if flavor=='semantic':assert b'counted_lookup' not in symbols and b'observed_trace' not in symbols
                role_results[flavor]=dict(cases=cases,counts=counts,normalized_stdout=normalized_output(stdout),stderr_sha256=guard.sha(stderr))
            product=source/'obj/test_prebound_record_product'
            retain(role,product,'production-linked-semantic')
            run(role+'-production-linked-semantic',[product],source,60)
            assert (out/(role+'-production-linked-semantic.stdout')).read_text().splitlines()[-1]=='I preserve checked record reads and ordinary copies through production eval.o.'
            results[role]=role_results
            assert role_results['semantic']['normalized_stdout']==role_results['counts']['normalized_stdout']
            assert role_results['trace']['normalized_stdout']==role_results['trace_counts']['normalized_stdout']
            disassembly=[selected['disassembler'],'-tvV',source/'obj/eval.o'] if darwin else [selected['disassembler'],'-dr','--disassemble=eval_expression_impl',source/'obj/eval.o']
            run(role+'-evaluator-assembly',disassembly,source,30)
            production_functions[role]=function_bytes((source/'obj/eval.o').read_bytes(),darwin)
            (out/(role+'-evaluator.bytes')).write_bytes(production_functions[role])
            run(role+'-production-symbols',[selected['nm'],'-u',source/'obj/eval.o'],source,30)
            symbols=(out/(role+'-production-symbols.stdout')).read_bytes()
            assert (b'__asan_' in symbols)==(args.profile=='san')
            if args.profile=='san':assert b'__ubsan_' in symbols
            flags={}
            for line in (out/(role+'-fixture-build.stdout')).read_text().splitlines():
                if not line.startswith(str(compiler)+' '):continue
                tokens=shlex.split(line)
                if '-c' in tokens and tokens[tokens.index('-c')+1]=='src/eval.c':
                    assert 'production' not in flags;flags['production']=tokens[1:tokens.index('-c')]
                if any(p in tokens for p in fixture_paths) and '-c' not in tokens:
                    binary=Path(tokens[tokens.index('-o')+1]).name
                    assert binary not in flags;flags[binary]=tokens[1:tokens.index('-o')]
            assert len(flags)==6
            def normal(values):return [v for v in values if v not in ['-MMD','-MP','-UNDEBUG','-DNANO_INTERPRETER','-DNANO_PREBOUND_DIAGNOSTIC']]
            assert all(normal(v)==normal(flags['production']) for v in flags.values())
            assert ('-DNANO_DISABLE_PREBOUND_RECORD_READ' in flags['production'])==(role=='disabled')
            compile_flags[role]=flags
        assert production_functions['candidate']!=production_functions['disabled']
        save('production-object-controls.json',dict(function_sha256={n:guard.sha(raw) for n,raw in production_functions.items()},candidate_differs_from_disabled=True,baseline_byte_equality_required=False,baseline_difference_reason='I retain source assertion line locations; adding source lines can change their embedded diagnostic constants even with reuse disabled.',unrelocated_function_bytes_only=True,compile_flags=compile_flags,production_object_sanitizer_symbols_checked=True))
        for flavor in flavors:
            assert len({results[r][flavor]['normalized_stdout'] for r in roles})==1
            assert len({results[r][flavor]['stderr_sha256'] for r in roles})==1
        save('fixture-results.json',results)
        result['fixture_case_counts']={r:{f:len(row['cases']) for f,row in values.items()} for r,values in results.items()}
        run('original-resolution-and-evaluator',make('candidate')+['SHELL='+str(root/'scripts/capture_private_value_shell.py')]+['test-journal-resource-storage', 'test-env-borrowed-values', 'test-eval-record-binding-ownership', 'test-eval-value-journal', 'test-eval-hashmap-ownership', 'test-env-shared-values', 'test-eval-result-lifetime', 'test-eval-cross-environment-lifetime', 'test-eval-fresh-record-returns', 'test-eval-record-call-origins', 'test-eval-fresh-record-arguments', 'test-eval-callable-lifetimes', 'test-eval-callable-record-escape', 'test-eval-callable-expression-ownership', 'test-eval-assignment-tracing', 'test-env-string-binding-hint', 'test-checker-owned-contexts', 'test-eval', 'test-parser-spread-ownership', 'test-module-rejection-rollback', 'test-eval-carrier-collection-scratch', 'test-env-record-storage', 'test-record-name-copy', 'test-packed-record-copy', 'test-env-symbol-index', 'test-eval-builtin-resolution', 'bin/nanoc_c', 'nano_virt', 'nano_vm'],seconds=600)
        output=(out/'original-resolution-and-evaluator.stdout').read_text()
        assert 'All eval tests passed!' in output
        capture=json.loads((out/'eval-capture/capture.json').read_text())
        shell=root/'scripts/capture_private_value_shell.py'
        assert guard.sha(shell.read_bytes())=='54db2e475fb74970cc16d10e55a0a94e14c6d72d26410745f9f9ae36b67ef5f7'
        assert capture['schema']==1 and capture['captured_before_execution'] and capture['shell_argv'][-1]=='./tests/test_eval'
        assert capture['source']==str(root/'tests/test_eval') and capture['retained']==str(out/'eval-capture/test_eval')
        assert capture['sha256']==guard.sha((out/'eval-capture/test_eval').read_bytes())
        assert capture['bytes']==(out/'eval-capture/test_eval').stat().st_size
        save('validated-eval-capture.json',dict(capture=capture,shell_sha256=guard.sha(shell.read_bytes())))
        retain('candidate',out/'eval-capture/test_eval','actual-test-eval')
        for name,path in [('builtin-resolution',root/'obj/test_eval_builtin_resolution'),('nanoc_c',root/'bin/nanoc_c'),('nano_virt',root/'bin/nano_virt'),('nano_vm',root/'bin/nano_vm')]:retain('candidate',path,name)
        for route in ['source-native','bytecode']:
            env=dict(environment,NANOLANG_ARRAY_ALIAS_COMPILERS=str(root/('bin/nanoc_c' if route=='source-native' else 'bin/nano_virt')))
            if route=='source-native':env['NANOLANG_ARRAY_ALIAS_ROUTE']='source-native'
            else:env.pop('NANOLANG_ARRAY_ALIAS_ROUTE',None)
            run('original-alias-priority-'+route,[selected['python3'],'-m','unittest','tests.test_array_builtin_aliases','tests.test_array_declaration_priority','-v'],seconds=600,env=env)
            stderr=(out/('original-alias-priority-'+route+'.stderr')).read_text()
            assert re.search(r'Ran 11 tests in [^\n]+\n\nOK\s*$',stderr)
        result['passed']=True
    except BaseException as error:
        result.update(error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        guard_errors=[]
        def finish_guard(name,before,reader):
            try:
                after=reader();save(name+'-after.json',after)
                return before==after
            except BaseException as error:
                guard_errors.append(dict(kind=name,error=repr(error),traceback=traceback.format_exc()))
                return False
        result.update(terminal=True,sources_match=finish_guard('sources',sources,source_guards),tools_match=finish_guard('tools',tools,tool_guard),images_match=finish_guard('images',images,lambda:{name:dict(row,sha256=guard.sha(Path(name).read_bytes())) for name,row in images.items()}),guard_errors=guard_errors)
        result['passed']=result['passed'] and all(result[n] for n in ['sources_match','tools_match','images_match'])
        save('result.json',result)
        save('artifacts.json',{str(p.relative_to(out)):dict(size=p.stat().st_size,sha256=guard.sha(p.read_bytes())) for p in out.rglob('*') if p.is_file() and not p.is_symlink() and p.name!='artifacts.json'})
    assert result['passed']


def main():
    out=Path.cwd().resolve()/'.test_output/prebound-record-read';out.mkdir(parents=True,exist_ok=True)
    terminal=dict(terminal=False,passed=False,qualification=False,release_accepted=False)
    def terminated(signum,frame):
        raise RuntimeError('I stopped my owned observation on SIGTERM.')
    signal.signal(signal.SIGTERM,terminated)
    if (out/'result.json').exists():
        error='I require a fresh evidence directory; I preserve the previous packet.'
        guard.save(out/('refusal-'+str(time.monotonic_ns())+'.json'),dict(terminal=True,passed=False,qualification=False,release_accepted=False,error=error,existing_result_sha256=guard.sha((out/'result.json').read_bytes()),previous_packet_untouched=True))
        raise RuntimeError(error)
    try:
        qualify()
        terminal['passed']=True
    except BaseException as error:
        terminal.update(error=repr(error),traceback=traceback.format_exc())
        if not (out/'result.json').exists():
            guard.save(out/'result.json',dict(terminal,terminal=True,phase='preflight-refusal'))
        raise
    finally:
        terminal['terminal']=True
        alias=out/'recipe-tools/python3'
        if alias.is_symlink():
            alias.unlink();alias.parent.rmdir()
        guard.save(out/'controller-terminal.json',terminal)
        guard.save(out/'artifacts.json',{str(p.relative_to(out)):dict(size=p.stat().st_size,sha256=guard.sha(p.read_bytes())) for p in out.rglob('*') if p.is_file() and not p.is_symlink() and p.name!='artifacts.json'})

if __name__=='__main__':main()
