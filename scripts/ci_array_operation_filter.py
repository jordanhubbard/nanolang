"""I qualify exact array-name filtering without granting release acceptance."""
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

BASE='c01f192b35ae33a84182469234cd248a7cbfcc11'
MARKER='# I qualify exact array-operation names without changing original recipes.'
STRICT='-Wall -Wextra -Werror -std=c99 -g -O1 -fPIC -Isrc -D_GNU_SOURCE -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
LEAK_SOURCE='#include <stdlib.h>\n#include <pthread.h>\nstatic void *abandon(void *arg) { (void)arg; void *p=malloc(1337); if(!p) return (void*)1; ((volatile char*)p)[0]=1; return NULL; }\nint main(void) { pthread_t thread; void *status=(void*)1; if(pthread_create(&thread,NULL,abandon,NULL)||pthread_join(thread,&status)) return 2; return status ? 2 : 0; }\n'


def function_bytes(raw, darwin, name='builtin_is_array_operation'):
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


def qualify():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler',required=True)
    parser.add_argument('--profile',choices=['normal','san'],required=True)
    args=parser.parse_args()
    assert os.environ['RUNNER_ENVIRONMENT']=='github-hosted'
    assert os.environ.get('NANO_SHADOW_TIMEOUT_SECONDS','10')=='10'
    assert not any(n in os.environ for n in ['NANO_SHADOW_ROOT_ONLY','NANO_SHADOW_TRACE','NANO_SHADOW_PHASE_TRACE','DYLD_INSERT_LIBRARIES'])
    root=Path.cwd().resolve();out=root/'.test_output/array-operation-filter';out.mkdir(parents=True,exist_ok=True)
    save=lambda n,v:guard.save(out/n,v)
    git=lambda d,*a:subprocess.check_output(['git',*a],cwd=d)
    head=git(root,'rev-parse','HEAD').decode().strip()
    roles={'baseline':root/'.test_output/array-filter-baseline','candidate':root,'disabled':root/'.test_output/array-filter-disabled'}
    expected={'baseline':BASE,'candidate':head,'disabled':head}
    baseline_make=(roles['baseline']/'Makefile.gnu').read_bytes()
    old,new=(root/'Makefile.gnu').read_bytes().split(MARKER.encode())
    assert old==baseline_make+b'\n'
    addon=out/'fixture.mk';addon.write_bytes(MARKER.encode()+new)
    disable=out/'disabled.mk';disable.write_text('override CFLAGS += -DNANO_DISABLE_ARRAY_OPERATION_FILTER\n')
    allowed={'src/builtins_registry.c','tests/test_builtin_array_operation_filter.c','scripts/ci_array_operation_filter.py','scripts/capture_private_value_shell.py','Makefile.gnu','docs/ROADMAP.md','.github/workflows/array-operation-filter.yml'}
    def tree(source,revision):
        return {row.split(b'\t',1)[1].decode():row.split(b'\t',1)[0].decode() for row in git(source,'ls-tree','-rz',revision).split(b'\0') if row}
    old_tree,new_tree=tree(roles['baseline'],BASE),tree(root,head)
    changed={n for n in old_tree.keys()|new_tree.keys() if old_tree.get(n)!=new_tree.get(n)}
    assert all(n in allowed or n.startswith('docs/evidence/array-operation-filter-1298-20261203/') for n in changed),sorted(changed)
    save('source-boundary.json',dict(baseline=BASE,candidate=head,changed=sorted(changed),allowed=sorted(allowed)))
    fixture=root/'tests/test_builtin_array_operation_filter.c'
    shutil.copyfile(fixture,roles['baseline']/'tests/test_builtin_array_operation_filter.c')
    def source_guards():
        answer={}
        for role,source in roles.items():
            guard.PRODUCT=expected[role]
            assert git(source,'rev-parse','HEAD').decode().strip()==expected[role]
            values=guard.source_guard(source)
            values['tests/test_builtin_array_operation_filter.c']=dict(size=fixture.stat().st_size,sha256=guard.sha((source/'tests/test_builtin_array_operation_filter.c').read_bytes()))
            answer[role]=values
        return answer
    sources=source_guards();save('sources-before.json',sources)
    for source in roles.values():assert not (source/'obj/builtins_registry.o').exists()
    compiler=Path(shutil.which(args.compiler)).resolve(strict=True)
    selected={n:Path(shutil.which(n)).resolve(strict=True) for n in ['make','python3','nm','as','ld']}
    selected['compiler']=compiler
    darwin=platform.system()=='Darwin'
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
        results={};production_functions={};production_assembly={};compile_flags={}
        for role,source in roles.items():
            run(role+'-fixture-build',make(role)+['obj/test_builtin_array_operation_filter'],source)
            binary=source/'obj/test_builtin_array_operation_filter'
            retain(role,binary,'fixture')
            retain(role,source/'obj/builtins_registry.o','builtins_registry.o')
            retain(role,source/'obj/test_builtin_array_filter_counter.o','counter.o')
            run(role+'-fixture',[binary],source,60)
            lines=(out/(role+'-fixture.stdout')).read_text().splitlines()
            assert len(lines)==2 and lines[1]=='I preserve all six array spellings and canonical pointer boundaries.'
            row=json.loads(lines[0]);assert row['filtered']==int(role=='candidate') and row['rejected_initials']==252
            assert row['cases']>1000000 and row['boundary_cases']>12000 and row['registry_names']>0
            results[role]=row
            run(role+'-symbols',[selected['nm'],'-u',binary],source,30)
            symbols=(out/(role+'-symbols.stdout')).read_bytes()
            assert (b'__asan_init' in symbols)==(args.profile=='san')
            if args.profile=='san':assert b'__ubsan_' in symbols
            disassembly=[selected['disassembler'],'-tvV',source/'obj/builtins_registry.o'] if darwin else [selected['disassembler'],'-dr','--disassemble=builtin_is_array_operation',source/'obj/builtins_registry.o']
            run(role+'-classifier-assembly',disassembly,source,30)
            assembly=(out/(role+'-classifier-assembly.stdout')).read_text()
            production_assembly[role]=assembly
            production_functions[role]=function_bytes((source/'obj/builtins_registry.o').read_bytes(),darwin)
            (out/(role+'-classifier.bytes')).write_bytes(production_functions[role])
            run(role+'-production-symbols',[selected['nm'],'-u',source/'obj/builtins_registry.o'],source,30)
            production_symbols=(out/(role+'-production-symbols.stdout')).read_bytes()
            assert (b'__asan_' in production_symbols)==(args.profile=='san')
            if args.profile=='san':assert b'__ubsan_' in production_symbols
            flags={}
            for line in (out/(role+'-fixture-build.stdout')).read_text().splitlines():
                if not line.startswith(str(compiler)+' '):continue
                tokens=shlex.split(line)
                if '-c' not in tokens:continue
                operand=tokens[tokens.index('-c')+1]
                if operand not in ['src/builtins_registry.c','tests/test_builtin_array_operation_filter.c']:continue
                prefix=tokens[1:tokens.index('-c')]
                assert operand not in flags
                flags[operand]=prefix
            assert set(flags)=={'src/builtins_registry.c','tests/test_builtin_array_operation_filter.c'}
            normalized_flags={name:[v for v in values if v not in ['-MMD','-MP','-UNDEBUG','-DNANO_ARRAY_FILTER_COUNTER_OBJECT']] for name,values in flags.items()}
            assert normalized_flags['src/builtins_registry.c']==normalized_flags['tests/test_builtin_array_operation_filter.c']
            assert ('-DNANO_DISABLE_ARRAY_OPERATION_FILTER' in flags['src/builtins_registry.c'])==(role=='disabled')
            compile_flags[role]=dict(actual=flags,normalized=normalized_flags)
        assert production_functions['baseline']==production_functions['disabled']
        assert production_functions['candidate']!=production_functions['disabled']
        candidate_asm=production_assembly['candidate'].split('_builtin_is_array_operation:' if darwin else '<builtin_is_array_operation>:',1)[1]
        assert re.search(r'\bldrb\b',candidate_asm) if darwin else re.search(r'\b(?:movzb[lq]?|cmpb)\b',candidate_asm)
        save('production-object-controls.json',dict(function_sha256={n:guard.sha(raw) for n,raw in production_functions.items()},baseline_equals_disabled=True,candidate_differs=True,unrelocated_function_bytes_only=True,assembly_byte_load_regex_matched=True,assembly_regex_is_not_mode_proof=True,compile_flags=compile_flags,production_object_sanitizer_symbols_checked=True))
        normalized=[{k:v for k,v in row.items() if k!='filtered'} for row in results.values()]
        assert normalized[0]==normalized[1]==normalized[2]
        result['fixture_results']=results
        run('original-resolution-and-evaluator',make('candidate')+['SHELL='+str(root/'scripts/capture_private_value_shell.py'),'test-eval-builtin-resolution','test-eval','nanoc_c','nano_virt','nano_vm'],seconds=600)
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
    out=Path.cwd().resolve()/'.test_output/array-operation-filter';out.mkdir(parents=True,exist_ok=True)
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
