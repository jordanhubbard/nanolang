"""I check held topology/record/protocol data and exact additive-source inverses."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


a=load('held_data_body','check_native_held_writer.py');n=a.n;h=n.held_writer;d=h.detached
legacy=load('held_build_models','check_native_controller.py')
source_checks=load('held_reviewed_source_checks','held_source_checks.py')
integration_inverse=load('held_data_control_integration_inverse','control_source_inverse.py')
results=[]


def record(name,left,right):
    if left!=right:raise RuntimeError((name,left,right))
    results.append(dict(name=name,passed=True))


def refuses(name,action,error_type=(ValueError,RuntimeError,OSError,TypeError),reason=None):
    try:action()
    except error_type as error:
        if reason is not None and reason not in str(error):raise
    else:raise RuntimeError('I lost refusal '+name)
    results.append(dict(name=name,passed=True))


def fn(raw,name):
    node=next(node for node in ast.parse(raw).body if isinstance(node,ast.FunctionDef) and node.name==name)
    return ''.join(raw.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def source_inverses():
    before=(BASE/'identity.before-held.py.txt').read_text();current=(BASE/'identity.py').read_text()
    old=fn(before,'_query_parent');new=fn(current,'_query_parent');header=fn(current,'query_header')
    block=old[old.index('    for label, value'):old.index('    parent, parent_bracket = process_read')]
    record('raw query header shares exact original checks',header[header.index('    for label, value'):header.index('    return before, after, whole_start, whole_end, path_bytes')],block)
    restored=current.replace(header+'\n\n','',1).replace(new,old,1)
    record('entire identity source inverse',restored,before)
    before=(BASE/'controller-io.before-held.py.txt').read_text();current=(BASE/'controller_io.py').read_text()
    old=fn(before,'collect_query');private=fn(current,'_collect_query')
    original="    wait_for(pump,lambda:pump.done(label),deadline_ns,watched=[*watched,label],allow_stderr=allow_stderr)\n"
    branch='''    if cleanup_drain:
        with pump.failure_drain():
            wait_for(pump,lambda:pump.done(label),deadline_ns,watched=[*watched,label],allow_stderr=allow_stderr)
    else:
        wait_for(pump,lambda:pump.done(label),deadline_ns,watched=[*watched,label],allow_stderr=allow_stderr)
'''
    inverse=private.replace('def _collect_query(','def collect_query(',1).replace('watched=(),allow_stderr=(),cleanup_drain=False):','watched=(),allow_stderr=()):',1).replace(branch,original)
    record('default query collector whole-function inverse',inverse,old)
    record('prior collector module prefix remains exact',current[:current.index('def _collect_query(')],before[:before.index('def collect_query(')])
    before=(BASE/'native-controller.before-held.py.txt').read_text();current=integration_inverse.restore_native((BASE/'native_controller.py').read_text())
    old=fn(before,'build_helpers');private=fn(current,'_build_helpers_for')
    inverse=private.replace('def _build_helpers_for(','def build_helpers(',1).replace('*,observer,names):','*,observer):',1)
    inverse=inverse.replace("    require(names in (('query_identity','owned_fixture'),('owned_held_writer',)),'an unknown native helper plan')\n",'')
    inverse=inverse.replace('for name in names:',"for name in ('query_identity','owned_fixture'):")
    record('original default two-helper body inverse',inverse,old)
    restored=source_checks.native_prefix(current,source_checks.pins())
    restored=restored.replace(fn(current,'build_helpers')+'\n\n','',1).replace(fn(current,'build_held_writer')+'\n\n','',1)
    restored=restored.replace(private,old,1)
    restored=restored.replace("held_writer=load('native_held_writer','held_writer.py')\n",'',1)
    restored=restored.replace("RUNTIME_FILES=('held_writer.py','detached_identity.py','owned_held_writer.c',","RUNTIME_FILES=(",1)
    restored=restored.replace("'forced-sampler-contract-binding.json','forced-sampler-contract.md',\n        'held-writer-contract-binding.json','held-writer-contract.md','held-writer-clarifications.md','held-writer-tick-clarification.md'}", "'forced-sampler-contract-binding.json','forced-sampler-contract.md'}",1)
    restored=restored.replace(",'held-writer-contract-binding.json'",'')
    restored=restored.replace("        helpers.update(build_held_writer(source,toolchain,output/'held-helper',observer=observer))\n",'',1)
    record('entire native controller source inverse',restored,before)
    c=(BASE/'owned_held_writer.c').read_text()
    record('reviewed C token identity and actual order',source_checks.check_c(c,source_checks.pins())['reviewed_c_tokens_checked'],True)
    record('held exit bracket advances under a finite read bound',
        'attempt < 1024' in c and 'if (after > before) return after;' in c and
        c.index("read_byte(STDIN_FILENO, 'x')")<c.index('uint64_t after = later_ns(before);'),True)
    writer=c[c.index('static void writer_run('):c.index('static void stop_owned_child(')]
    record('emergency alarm precedes writer acknowledgment',writer.index('alarm(15)')<writer.index("write_byte(ack, 'g')"),True)
    record('held writer has no session/group mutation or exec',not any(token+'(' in c for token in ('setsid','setpgid','exec','execv','execve','execl','execlp','execvp')),True)
    record('child closes unused pipes and stdin before protocol',
        'close(command[1]); close(ack[0]); close(STDIN_FILENO);\n        writer_run(command[0], ack[1]);' in c,True)
    record('writer closes internal descriptors after acknowledgment',
        writer.index("write_byte(ack, 'g')")<writer.index('close(command);')<writer.index('close(ack);')<writer.index('pause()'),True)
    paths={path.name for path in n.observer_paths()}
    binding=json.loads((BASE/'held-writer-contract-binding.json').read_text())
    required={'held_writer.py','detached_identity.py','owned_held_writer.c','identity.py','native_controller.py','controller_io.py',
        'held-writer-contract.md','held-writer-contract-binding.json',binding['approved_review'],binding['approved_invocation'],*binding['files']}
    record('complete held executed/design/inverse input closure listed',required<=paths,True)
    record('actual complete held/tick design binding verifies',h.verify_binding()['native_execution_approved'],False)


def build_model(root):
    fixture_root=root/'tool-model';fixture_root.mkdir();fixture=legacy.tool_fixture(fixture_root)
    original_snapshot=n.product.tool_snapshot
    def snapshot(path):return original_snapshot(fixture.sample if path==Path('/usr/bin/sample') else path)
    calls=[]
    class Compiler(a.w.legacy.SimulatedPopen):
        def __init__(self,argv,**kwargs):
            super().__init__(argv,**kwargs);calls.append(list(argv))
            if '--version' in argv:self.write('stdout',fixture.record['version'].encode())
            elif '-print-resource-dir' in argv:self.write('stdout',(str(fixture.resource)+'\n').encode())
            else:
                source=next(Path(value) for value in argv if value.endswith('.c'))
                Path(argv[argv.index('-MF')+1]).write_text('owned-helper: '+str(source)+' '+str(fixture.sdk/'header.h')+' '+str(fixture.resource/'resource.h')+'\n')
                if '-o' in argv:legacy.executable(Path(argv[argv.index('-o')+1]),bytes(a.r.fixture()))
            self.finish()
    with patch.dict(n.os.environ,fixture.environment,clear=True),patch.object(n.shutil,'which',lambda name,**kwargs:fixture.paths.get(name)),\
         patch.object(n.product,'tool_snapshot',snapshot),patch.object(n.capture.subprocess,'Popen',Compiler),\
         patch.object(n.capture,'get_process_group',lambda pid:pid),\
         patch.object(n.capture,'signal_group',lambda pid,sig:a.w.legacy.SimulatedPopen.instances[pid].kill()):
        tools=n.Toolchain(fixture.source)
        result=n.build_held_writer(fixture.source,tools,root/'built',observer=n.snapshots(n.observer_paths()))
        labels={json.loads(path.read_text())['processes'][0]['label'] for path in (root/'built').glob('*/manifest.json')}
        record('new helper build traverses real owner/Popen label validation',labels,
            {'compiler-version','compiler-resources','owned-held-writer-dependencies','owned-held-writer-build'})
        row=result['owned_held_writer'];record('new helper source/header/resource closure',len(row['dependencies']),3)
        record('new helper build preserves strict target flags',all(flag in row['argv'] for flag in ('-arch','arm64','-Werror','-MD','--no-default-config')),True)
        record('new helper synthetic image bytes bind',row['image']['sha256'],n.sha(Path(row['path']).read_bytes()))
        payload=dict(images={name:('model '+name).encode() for name in ('nanoc_c','nano_virt','nano_vm','nvm2c','nanoisa','nano_aot_runtime.o')},
            hosts={'modules/model/.nano-gen-'+str(i)+'/libmodel.dylib':('host'+str(i)).encode() for i in range(6)},generated_index=b'{"model":true}\n',
            source_tree=b'modeled source tree\n',bootstrap=dict(model_only=True),custody=dict(model_only=True))
        fixture.source.read_provider=lambda *args:payload
        def admission(root,output):(output/'admission.json').write_text('{"model":true}\n')
        fixture.source.binding=SimpleNamespace(guard=SimpleNamespace(admission=admission))
        with patch.object(n.admission,'SourceAdmission',lambda *args:fixture.source):
            prepared=n.prepare(archive='unused-model-archive',metadata={},job={},output=fixture.source.root/'prepared')
        record('prepare merges all three helpers before retention',set(prepared['helpers']),{'query_identity','owned_fixture','owned_held_writer'})
        record('merged held helper bytes retained',any('owned_held_writer' in key for key in prepared['retained']['roles']),True)
        record('positive prepare remains only a modeled source flow',prepared['native_controls_qualified'],False)


def main():
    source_inverses()
    guard,data,manifest,queries=a.run_case()
    pre=h.identity.parse_query(queries[0][1]);dp=h.identity.parse_query(queries[1][1]);gens={'parent':guard['parent_generation'],'child':guard['writer_generation']}
    dc=data['detached_context'];ac=guard['absence_attempts'][0]['context'];ap=h.identity.parse_query(queries[2][1])
    record('detached parent/writer live baseline',d.decode_detached(dp,dc,gens)['writer_state'],'live')
    record('strict post-reap absence baseline',d.decode_after_cleanup(ap,ac,gens)['state'],'absent')
    for role in ('parent','child'):
        for path,value in [('first_bsd.result',135),('second_bsd.expected_size',135),('usage.errno',5),('path.errno',5),('first_bsd.pid',True)]:
            bad=copy.deepcopy(ap);target=bad[role];keys=path.split('.')
            for key in keys[:-1]:target=target[key]
            target[keys[-1]]=value
            refuses('strict absence refuses '+role+' '+path,lambda:d.decode_after_cleanup(bad,ac,gens))
    for path,value in [('parent.first_bsd.status',2),('parent.second_bsd.start_seconds',7),('child.first_bsd.ppid',guard['parent_pid']),
                       ('child.usage.start_absolute',7),('helper_ppid',1),('state_constants.SZOMB',4)]:
        bad=copy.deepcopy(dp);target=bad;keys=path.split('.')
        for key in keys[:-1]:target=target[key]
        target[keys[-1]]=value;refuses('detached topology refuses '+path,lambda:d.decode_detached(bad,dc,gens))
    badc=dict(dc,helper_returncode=2);refuses('detached helper returncode rederived',lambda:d.decode_detached(dp,badc,gens),reason='helper returncode')
    packet=copy.deepcopy(ap);a.zombie(packet['child']);refuses('mixed zombie/ESRCH packet remains terminal',
        lambda:d.decode_after_cleanup(packet,ac,gens),reason='unproved detached ESRCH absence')
    with tempfile.TemporaryDirectory(prefix='held-data-') as temp:
        root=Path(temp).resolve();build_model(root)
        binding=json.loads((BASE/'held-writer-contract-binding.json').read_text())
        names=['held-writer-contract-binding.json',*binding['files'],binding['approved_review'],binding['approved_invocation']]
        for damaged in names:
            folder=root/('binding-'+str(len(results)));folder.mkdir()
            for name in names:shutil.copyfile(BASE/name,folder/name)
            p=folder/damaged;p.write_bytes(p.read_bytes()+b' ')
            refuses('held binding refuses changed '+damaged,lambda:h.verify_binding(folder))
        indirect=root/'indirect';indirect.symlink_to(root,target_is_directory=True)
        with patch.object(n.owner,'OwnedPump',side_effect=AssertionError('created owner before path admission')) as probe:
            refuses('held indirect output refuses before owner',lambda:n.held_writer_control({},indirect/'new'),reason='indirect or reused held-control output')
            record('invalid held path creates no owner',probe.call_count,0)
    all_results=a.results+results
    print(json.dumps(dict(kind='held_writer_data_build_inverse_controls',count=len(all_results),controls=all_results,
        source_provider_resource_tool_admission_mocked_for_prepare=True,compiler_output_synthetic=True,real_pipe_owner_IO=True,
        native_execution=False,native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
