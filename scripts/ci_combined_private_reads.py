"""I qualify my combined private record experiment without release acceptance."""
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

BASE='95e13b7962f7daf619a637ac060d21f222baa65c'
MARKER='# I qualify my combined private record experiment without changing existing recipes.'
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


def executable_code(raw, darwin):
    """I retain actual executable sections, excluding debug paths and symbol tables."""
    guard.native_image(raw, darwin)
    parts=[]
    if not darwin:
        offset=struct.unpack_from('<Q',raw,40)[0]
        size,count,names_index=struct.unpack_from('<HHH',raw,58)
        assert size==64 and count>0 and names_index<count and offset+size*count<=len(raw)
        sections=[struct.unpack_from('<IIQQQQIIQQ',raw,offset+i*size) for i in range(count)]
        names=sections[names_index];assert names[1]==3 and names[4]+names[5]<=len(raw)
        strings=raw[names[4]:names[4]+names[5]]
        for section in sections:
            if not section[2]&4:continue
            assert section[1]==1 and section[4]+section[5]<=len(raw) and section[0]<len(strings)
            name=strings[section[0]:strings.index(b'\0',section[0])]
            parts.append((name,raw[section[4]:section[4]+section[5]]))
    else:
        count,size=struct.unpack_from('<II',raw,16);offset=32
        assert offset+size<=len(raw)
        for _ in range(count):
            command,length=struct.unpack_from('<II',raw,offset)
            assert length>=8 and offset+length<=32+size
            if command==0x19:
                n=struct.unpack_from('<I',raw,offset+64)[0];assert length==72+80*n
                for i in range(n):
                    position=offset+72+80*i
                    flags=struct.unpack_from('<I',raw,position+64)[0]
                    if not flags&0x80000400:continue
                    name=raw[position:position+16].split(b'\0')[0]
                    _,length_bytes,begin=struct.unpack_from('<QQI',raw,position+32)
                    assert begin+length_bytes<=len(raw)
                    parts.append((name,raw[begin:begin+length_bytes]))
            offset+=length
        assert offset==32+size
    assert parts and any(body for _,body in parts)
    assert len({name for name,_ in parts})==len(parts)
    return b''.join(struct.pack('<IQ',len(name),len(body))+name+body for name,body in parts)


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
    root=Path.cwd().resolve();out=root/'.test_output/combined-private-reads';out.mkdir(parents=True,exist_ok=True)
    save=lambda n,v:guard.save(out/n,v)
    git=lambda d,*a:subprocess.check_output(['git',*a],cwd=d)
    head=git(root,'rev-parse','HEAD').decode().strip()
    roles={'baseline':root/'.test_output/combined-baseline','candidate':root,'disabled':root/'.test_output/combined-disabled'}
    if platform.system()=='Linux' and args.compiler=='gcc' and args.profile=='normal':
        for role in ['private_only','filter_only','receiver_only']:
            roles[role]=root/('.test_output/combined-'+role)
    expected={role:BASE if role=='baseline' else head for role in roles}
    gates=['NANO_DISABLE_PRIVATE_VALUE_COPY','NANO_DISABLE_ARRAY_OPERATION_FILTER','NANO_DISABLE_PREBOUND_RECORD_READ']
    enabled={'baseline':(False,False,False),'candidate':(True,True,True),'disabled':(False,False,False),
             'private_only':(True,False,False),'filter_only':(False,True,False),'receiver_only':(False,False,True)}
    role_make={}
    for role in roles:
        if role=='baseline':continue
        path=out/(role+'.mk')
        path.write_text('override CFLAGS += '+ ' '.join('-D'+gate for gate,on in zip(gates,enabled[role]) if not on)+'\n')
        role_make[role]=path
    baseline_make=(roles['baseline']/'Makefile.gnu').read_bytes()
    old,new=(root/'Makefile.gnu').read_bytes().split(MARKER.encode())
    assert old==baseline_make+b'\n'
    addon=out/'fixture.mk';addon.write_bytes(MARKER.encode()+new)

    fixture_paths=['tests/'+name+'.c' for name in [
        'test_private_value_copy','test_builtin_array_operation_filter','test_prebound_record_read',
        'test_prebound_record_product','test_private_value_copy_supplement','test_private_value_product',
        'test_prebound_record_supplement','test_combined_record_callbacks']]
    allowed=set(fixture_paths)|{'src/env.c','src/builtins_registry.c','src/eval.c',
        'scripts/ci_combined_private_reads.py','scripts/capture_private_value_shell.py',
        'Makefile.gnu','docs/ROADMAP.md','.github/workflows/combined-private-reads.yml'}
    def tree(source,revision):
        return {row.split(b'\t',1)[1].decode():row.split(b'\t',1)[0].decode() for row in git(source,'ls-tree','-rz',revision).split(b'\0') if row}
    old_tree,new_tree=tree(roles['baseline'],BASE),tree(root,head)
    changed={n for n in old_tree.keys()|new_tree.keys() if old_tree.get(n)!=new_tree.get(n)}
    assert all(n in allowed or n.startswith('docs/evidence/combined-private-reads-1298-20261203/') for n in changed),sorted(changed)
    save('source-boundary.json',dict(baseline=BASE,candidate=head,changed=sorted(changed),allowed=sorted(allowed)))
    original_index_fixture=git(roles['baseline'],'show',BASE+':tests/test_env_symbol_index.c')
    assert guard.sha(original_index_fixture)=='44c01e08baa9d147f1378b5349591e8024dd9407beda636e5fd6297c1c0656da'
    assert (root/'tests/test_env_symbol_index.c').read_bytes()==original_index_fixture
    save('symbol-index-fixture-cleanup.json',dict(baseline_already_repaired=True,no_overlay=True,sha256=guard.sha(original_index_fixture)))
    selected_runtime={'src/env.c':'24e2235c1165586ac924341c3959b550db53802362e667feae3e217e61582bb2',
        'src/builtins_registry.c':'f24341226d10b33610399967adc0860384ba8e538b2faff5cc38a6051c25dfdd',
        'src/eval.c':'559826bd6e9acfbe65242da00c1e846c9e44a54b6bbe5a92084f9437d59d3245'}
    assert {n for n in changed if n.startswith('src/')}==set(selected_runtime)
    for name,digest in selected_runtime.items(): assert guard.sha((root/name).read_bytes())==digest
    assert guard.sha((root/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc'
    original_fixtures={'tests/test_private_value_copy.c': '46dd7a269cc10f9a94b66132102f5f7a9d8b8bb79791752971605fc598b8e61a', 'tests/test_builtin_array_operation_filter.c': 'b8355b483bfc8715c34690de53435a72b472ead44fef1959778025a24a9a3579', 'tests/test_prebound_record_read.c': '00eec6c0415023adb9e5b9564df1b9ae0e701d582954e83320fe31cf1a9e70ab', 'tests/test_prebound_record_product.c': 'e08e0f1efab9a5d05b9eaa6f80475c492f84f0073a2ec57985d2e7ea26f40563'}
    for name,digest in original_fixtures.items():assert guard.sha((root/name).read_bytes())==digest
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
        if role in role_make:command+=['-f',role_make[role]]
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
        results={};production_functions={};compile_flags={};supplemental={};object_code={}
        flavors=['semantic','counts','trace','trace_counts']
        suffixes={'semantic':'','counts':'_counts','trace':'_trace','trace_counts':'_trace_counts'}
        def normalized_output(body):
            lines=[]
            for line in body.decode().splitlines():
                if line.startswith('{"lookup_case":'):continue
                lines.append(re.sub(r'^\[TRACE\] [^\n]+ VAR_READ ', '[TRACE] CLOCK VAR_READ ',line))
            return '\n'.join(lines)
        for role,source in roles.items():
            run(role+'-fixture-build',make(role)+['obj/test_prebound_record_read'+suffixes[f] for f in flavors]+['obj/test_prebound_record_product','obj/test_private_value_copy','obj/test_builtin_array_operation_filter','obj/test_private_value_copy_supplement','obj/test_private_value_product','obj/test_combined_record_callbacks']+['obj/test_prebound_record_supplement'+suffixes[f] for f in flavors],source)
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
                    assert len(counts)==len(cases) and all(row['reuse_enabled']==int(enabled[role][2]) for row in counts)
                    assert [row['lookup_case'] for row in counts]==[row['case'] for row in cases]
                    for row in counts:
                        reused_case=row['lookup_case'] in ['plain-number','null-owner','symbol-vector-growth','new-shadow-binding','receiver-flags','owned-string-field','copied-callable-field','record-field','nested-projection']
                        if reused_case:assert row['lookups']==(1 if enabled[role][2] else 2) and row['reads']==1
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
            supplemental[role]={}
            for name in ['test_private_value_copy','test_private_value_copy_supplement',
                         'test_private_value_product','test_builtin_array_operation_filter',
                         'test_combined_record_callbacks']:
                path=source/'obj'/name;retain(role,path,name)
                label=role+'-'+name;run(label,[path],source,60)
                output=(out/(label+'.stdout')).read_text();error=(out/(label+'.stderr')).read_bytes()
                rows=[json.loads(line) for line in output.splitlines() if line.startswith('{')]
                if name=='test_private_value_copy':
                    on=int(enabled[role][0]); assert rows==[
                        dict(raw_flag_cases=16,value_copy_calls=16*on),
                        dict(managed_alias_export_cases=1,value_copy_calls=on),
                        dict(public_zero_large_carrier_cases=5,value_copy_calls=0),
                        dict(nested_fallback_cases=2,outer_copy_calls=on,inner_copy_calls=on),
                        dict(protected_value_spans=16,value_copy_calls=16*on),
                        dict(heap_exact_spans=16,value_copy_calls=16*on),dict(private_value_copy=on)]
                    assert output.splitlines()[-1]=='I preserve private Value snapshots and all managed ownership boundaries.'
                elif name=='test_private_value_copy_supplement':
                    assert rows==[dict(mixed_same_arena_cases=2,unpublished_nested_per_case=1,bulk_per_case=int(enabled[role][0]))]
                elif name=='test_builtin_array_operation_filter':
                    assert len(rows)==1 and rows[0]['filtered']==int(enabled[role][1])
                    assert rows[0]['rejected_initials']==252 and rows[0]['cases']>1000000
                    assert rows[0]['boundary_cases']>12000 and rows[0]['registry_names']>0
                    assert output.splitlines()[-1]=='I preserve all six array spellings and canonical pointer boundaries.'
                elif name=='test_private_value_product':
                    assert output.splitlines()[-1]=='I preserve mixed same-arena snapshots through production env.o.'
                else:
                    assert output.splitlines()[-1]=='I compose scalar callbacks and managed record reads through production objects.'
                run(label+'-symbols',[selected['nm'],path],source,30)
                symbols=(out/(label+'-symbols.stdout')).read_bytes()
                assert (b'__asan_init' in symbols)==(args.profile=='san')
                if args.profile=='san':assert b'__ubsan_' in symbols
                # Counters differ by gate; the fixture asserts their exact values.
                # I compare every remaining row, line and diagnostic independently.
                stable=[]
                for line in output.splitlines():
                    if line.startswith('{'):
                        row=json.loads(line)
                        row={k:v for k,v in row.items() if k not in {'value_copy_calls','outer_copy_calls',
                            'inner_copy_calls','private_value_copy','bulk_per_case','filtered'}}
                        stable.append(json.dumps(row,sort_keys=True))
                    else:stable.append(line)
                supplemental[role][name]=dict(rows=rows,normalized_stdout='\n'.join(stable),stderr_sha256=guard.sha(error))
            for flavor in flavors:
                name='test_prebound_record_supplement'+suffixes[flavor]
                path=source/'obj'/name;retain(role,path,name)
                label=role+'-'+name;run(label,[path],source,60)
                output=(out/(label+'.stdout')).read_bytes();error=(out/(label+'.stderr')).read_bytes()
                rows=[json.loads(line) for line in output.decode().splitlines() if line.startswith('{')]
                cases=[r for r in rows if 'case' in r];counts=[r for r in rows if 'lookup_case' in r]
                assert len(cases)==(32 if flavor.startswith('trace') else 16)
                assert output.decode().splitlines()[-1]=='I preserve my VOID, declared-name and checked-global carrier boundaries.'
                if 'counts' in flavor:
                    assert len(counts)==len(cases)
                    assert [r['lookup_case'] for r in counts]==[r['case'] for r in cases]
                    for row in counts:
                        assert row['reuse_enabled']==int(enabled[role][2]) and row['reads']==1
                        assert row['lookups']==(0 if row['lookup_case'].startswith('checked-') else 2)
                else:assert not counts
                run(label+'-symbols',[selected['nm'],path],source,30)
                symbols=(out/(label+'-symbols.stdout')).read_bytes()
                assert (b'__asan_init' in symbols)==(args.profile=='san')
                if args.profile=='san':assert b'__ubsan_' in symbols
                if flavor in ['semantic','trace']:assert b'counted_lookup' not in symbols and b'observed_trace' not in symbols
                supplemental[role]['receiver-'+flavor]=dict(cases=cases,counts=counts,normalized_stdout=normalized_output(output),stderr_sha256=guard.sha(error))
            assert supplemental[role]['receiver-semantic']['normalized_stdout']==supplemental[role]['receiver-counts']['normalized_stdout']
            assert supplemental[role]['receiver-trace']['normalized_stdout']==supplemental[role]['receiver-trace_counts']['normalized_stdout']
            object_code[role]={}
            for unit in ['env','builtins_registry','eval']:
                path=source/'obj'/(unit+'.o');retain(role,path,unit+'.o')
                code=executable_code(path.read_bytes(),darwin)
                (out/(role+'-'+unit+'.code')).write_bytes(code);object_code[role][unit]=code
                assembly=[selected['disassembler'],'-tvV',path] if darwin else [selected['disassembler'],'-dr',path]
                run(role+'-'+unit+'-assembly',assembly,source,30)
                run(role+'-'+unit+'-symbols',[selected['nm'],'-u',path],source,30)
                symbols=(out/(role+'-'+unit+'-symbols.stdout')).read_bytes()
                assert (b'__asan_' in symbols)==(args.profile=='san')
                if args.profile=='san':assert b'__ubsan_' in symbols
                assert b'counted_lookup' not in symbols and b'observed_trace' not in symbols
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
            flags={};production={}
            for line in (out/(role+'-fixture-build.stdout')).read_text().splitlines():
                if not line.startswith(str(compiler)+' '):continue
                tokens=shlex.split(line)
                if '-c' in tokens and tokens[tokens.index('-c')+1] in ['src/env.c','src/builtins_registry.c','src/eval.c']:
                    unit=tokens[tokens.index('-c')+1];assert unit not in production
                    production[unit]=tokens[1:tokens.index('-c')]
                if any(p in tokens for p in fixture_paths) and '-c' not in tokens:
                    binary=Path(tokens[tokens.index('-o')+1]).name
                    assert binary not in flags;flags[binary]=tokens[1:tokens.index('-o')]
            assert len(flags)==14 and set(production)=={'src/env.c','src/builtins_registry.c','src/eval.c'}
            def normal(values):
                return [v for v in values if v not in ['-MMD','-MP','-UNDEBUG','-DNANO_INTERPRETER',
                    '-DNANO_PREBOUND_DIAGNOSTIC','-ffp-contract=off','-fno-fast-math']]
            assert all(normal(v)==normal(production['src/eval.c']) for v in list(flags.values())+list(production.values()))
            for unit,values in production.items():
                expected_disabled=set() if role=='baseline' else {'-D'+gate for gate,on in zip(gates,enabled[role]) if not on}
                assert {v for v in values if v.startswith('-DNANO_DISABLE_')}==expected_disabled
            # I permit only my existing evaluator arithmetic flags to differ.
            assert all(v not in production['src/env.c'] and v not in production['src/builtins_registry.c'] for v in ['-ffp-contract=off','-fno-fast-math'])
            compile_flags[role]=dict(production=production,fixtures=flags,enabled=enabled[role])
        assert production_functions['candidate']!=production_functions['disabled']
        save('production-object-controls.json',dict(function_sha256={n:guard.sha(raw) for n,raw in production_functions.items()},candidate_differs_from_disabled=True,baseline_byte_equality_required=False,baseline_difference_reason='I retain source assertion line locations; adding source lines can change their embedded diagnostic constants even with reuse disabled.',unrelocated_function_bytes_only=True,compile_flags=compile_flags,production_object_sanitizer_symbols_checked=True))
        for unit in ['env','builtins_registry','eval']:
            assert object_code['candidate'][unit]!=object_code['disabled'][unit]
        if 'private_only' in roles:
            for role,changed_unit in [('private_only','env'),('filter_only','builtins_registry'),('receiver_only','eval')]:
                for unit in ['env','builtins_registry','eval']:
                    assert object_code[role][unit]==object_code['candidate' if unit==changed_unit else 'disabled'][unit]
        save('three-gate-code-controls.json',dict(code_sha256={r:{n:guard.sha(b) for n,b in units.items()} for r,units in object_code.items()},
            all_three_candidate_objects_differ_from_disabled=True,gcc_single_gate_attribution_checked='private_only' in roles,
            executable_sections_only=True,relocations_not_applied=True,baseline_byte_equality_required=False,
            reason='I compare gates on identical source; baseline source assertion line constants may differ.'))
        for name in supplemental['candidate']:
            assert len({supplemental[r][name]['normalized_stdout'] for r in roles})==1,name
            assert len({supplemental[r][name]['stderr_sha256'] for r in roles})==1,name
        save('supplemental-results.json',supplemental)
        for flavor in flavors:
            assert len({results[r][flavor]['normalized_stdout'] for r in roles})==1
            assert len({results[r][flavor]['stderr_sha256'] for r in roles})==1
        save('fixture-results.json',results)
        result['fixture_case_counts']={r:{f:len(row['cases']) for f,row in values.items()} for r,values in results.items()}
        shell=root/'scripts/capture_private_value_shell.py'
        assert shell.is_file() and not shell.is_symlink()
        assert guard.sha(shell.read_bytes())=='54db2e475fb74970cc16d10e55a0a94e14c6d72d26410745f9f9ae36b67ef5f7'
        save('capture-shell-admission.json',dict(path=str(shell),sha256=guard.sha(shell.read_bytes()),admitted_before_execution=True,not_symlink=True))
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
    out=Path.cwd().resolve()/'.test_output/combined-private-reads';out.mkdir(parents=True,exist_ok=True)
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
