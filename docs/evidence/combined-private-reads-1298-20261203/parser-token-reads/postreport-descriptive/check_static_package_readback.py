"""I reread static package evidence without importing any observer source."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[4]
COUNT=0


def check(value):
    global COUNT
    if not value:raise RuntimeError('I refuse my static package evidence readback.')
    COUNT+=1


def sha(raw):return hashlib.sha256(raw).hexdigest()


def read(name):return (BASE/name).read_bytes()


def document(name):return json.loads(read(name))


def main():
    policy=document('bundle-closure-policy.json');manifest=document('static-package-manifest.json');report=document('static-package-report.json')
    before=read('bundle-closure-before.observer_bootstrap.py.txt');after=read('observer_bootstrap.py');delta=document('bundle-closure-source-delta.json')
    rel=str((BASE/'observer_bootstrap.py').relative_to(ROOT))
    check(subprocess.check_output(['git','show','1adaa864d48952f54f138cc82e8651aa9f41a78a:'+rel],cwd=ROOT)==before)
    check(sha(before)==delta['before_sha256'] and sha(after)==delta['after_sha256'])
    restored=after
    for row in reversed(delta['replacements']):
        check(restored.count(row['after'].encode())==1);restored=restored.replace(row['after'].encode(),row['before'].encode(),1)
    check(restored==before and len(delta['replacements'])==2)
    check(sha(before)==document('bundle-closure-original-audit.json')['bootstrap_sha256'])
    check(report['kind']=='static_package_inventory_only' and report['files']==96 and report['code_roles']==31 and report['classified_call_sites']==357)
    check(len(manifest['files'])==96 and len(manifest['python_files'])==31)
    check(manifest['entry']=='native_controller.py' and type(manifest['schema']) is int and manifest['schema']==1)
    check(sha(read('static-package-manifest.json'))==report['manifest_sha256'] and len(read('static-package-manifest.json'))==report['manifest_bytes'])
    check(set(manifest['files'])==set(policy['files']))
    for key,row in policy['files'].items():
        raw=read(key)
        check(type(raw) is bytes and len(raw)==row['bytes'] and sha(raw)==row['sha256'])
        check(manifest['files'][key]==dict(bytes=len(raw),sha256=sha(raw)))
        check((key in manifest['python_files'])==(row['role']=='code'))
    # I independently reconstruct the current declared observer_paths contract as data.
    tree=ast.parse(read('native_controller.py'))
    runtime=ast.literal_eval(next(node.value for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RUNTIME_FILES' for t in node.targets)))
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='observer_paths')
    union=next(node.value for node in function.body if isinstance(node,ast.Assign))
    names=set(runtime)|ast.literal_eval(union.right)
    bindings=('sample-identity-design-binding.json','exit-origin-design-binding.json','sample-status-contract-binding.json','alarm-control-contract-binding.json','forced-sampler-contract-binding.json','held-writer-contract-binding.json')
    for name in bindings:
        value=document(name)
        for key in ('approved_review','approved_invocation'):
            if key in value:
                names.add(value[key]);check(sha(read(value[key]))==value[key+'_sha256'])
        if name in bindings[2:]:
            for key,digest in value['files'].items():names.add(key);check(sha(read(key))==digest)
    check(names<=set(manifest['files']))
    expected=set(document('bootstrap-entry-before-import-audit.json')['files'])|{'main_git_context.py','observer_entry.py','observer_run.py','observer_bootstrap.py','helper_dependencies.py','helper_build_argv.py','helper_command_deadline.py','helper_capture_policy.py'}
    check(set(manifest['files'])==expected)
    check({'helper_dependencies.py','helper_build_argv.py','helper_command_deadline.py','helper_capture_policy.py'}<=set(manifest['python_files']))
    check(not {'observer_entry.py','observer_bootstrap.py'}&set(manifest['python_files']))
    check(report['total_bytes']==sum(row['bytes'] for row in manifest['files'].values()))
    check(report['boundaries']==policy['boundaries'] and len(report['boundaries'])==9)
    for row in report['boundaries']:check(row['closed'] is False)
    for key in ('complete_dynamic_read_closure_established','whole_main_approved','native_execution','release_accepted'):check(report[key] is False)
    outputs=[];replay=document('static-package-replay.json')
    for mode in replay['runs']:
        raw=read(mode['stdout']);result=json.loads(raw);outputs.append({key:value for key,value in result.items() if key!='runtime'})
        check(result['runtime']['python_version']==mode['python_version'] and result['runtime']['optimized']==int(mode['optimized']) and result['runtime']['isolated']==1)
        check(result['checker_sha256']==sha(read('check_static_package_inventory.py')))
        check(result['exec_digests']==replay['runs'][0]['exec_digests']==mode['exec_digests'])
        check(mode['exit_code']==0 and read(mode['stderr'])==b'')
        check(mode['stdout_sha256']==sha(raw))
        check(result['checks']==len(result['passed']) and len(set(result['passed']))==len(result['passed']))
        for name in manifest['python_files']:check('current actual scanner '+name in result['passed'])
        check(result['report']==report and result['manifest_sha256']==report['manifest_sha256'])
        check(result['policy_sha256']==sha(read('bundle-closure-policy.json')))
        for key in ('current_observer_imported','loader_executed','native_execution','whole_main_approved','release_accepted'):check(result[key] is False)
        for label in ('sole original refusal exact diagnostic','same six unchanged AST digests','exact old failing key at264',
            'file count exact512','file count513','file bytes exact16MiB','file bytes one over','total bytes exact128MiB','total bytes one over',
            'inventory new unclassified call','inventory moved classified source','inventory orphan code'):
            check(label in result['passed'])
    check(len(outputs)==4 and all(row==outputs[0] for row in outputs))
    check({(row['python_version'],row['optimized']) for row in replay['runs']}=={('3.15.2',False),('3.15.2',True),('3.12.3',False),('3.12.3',True)})
    for kind in ('bundle-closure-design','bundle-closure-implementation-labels'):
        invocation=document(kind+'-invocation.json');review=document(kind+'-review.json')
        check(invocation['exit_code']==0 and invocation['timed_out'] is False and invocation['sources_unchanged'] is True)
        check(invocation['source_before_sha256']==invocation['source_after_sha256'])
        check(review['structured_output']['verdict']=='approve')
        check(invocation['prompt_sha256']==sha(read(kind+'-prompt.txt')))
        for path,digest in invocation['source_after_sha256'].items():
            raw=(ROOT/path).read_bytes()
            if kind=='bundle-closure-design' and Path(path).name=='observer_bootstrap.py':raw=before
            check(sha(raw)==digest)
    check(document('bundle-closure-implementation-review.json')['structured_output']['verdict']=='reject')
    for name in ('build_observer_inventory.py','check_static_package_inventory.py','bundle-closure-policy.json'):
        archive=read('bundle-closure-before-review.'+name+'.txt')
        key=str((BASE/name).relative_to(ROOT))
        check(sha(archive)==document('bundle-closure-implementation-invocation.json')['source_before_sha256'][key])
    for kind,prefix in (('bundle-closure-implementation-revised','bundle-closure-before-primitive-followup.'),('bundle-closure-implementation-final','bundle-closure-before-portable-followup.')):
        check(document(kind+'-review.json')['structured_output']['verdict']=='reject')
        for name in ('build_observer_inventory.py','check_static_package_inventory.py','bundle-closure-policy.json','check_static_package_readback.py'):
            key=str((BASE/name).relative_to(ROOT));check(sha(read(prefix+name+'.txt'))==document(kind+'-invocation.json')['source_before_sha256'][key])
    check(sha(read('bundle-closure-primitive-followup.md'))==document('bundle-closure-implementation-labels-invocation.json')['source_before_sha256'][str((BASE/'bundle-closure-primitive-followup.md').relative_to(ROOT))])
    portable=document('bundle-closure-implementation-portable-invocation.json')
    check(document('bundle-closure-implementation-portable-review.json')['structured_output']['verdict']=='approve' and portable['sources_unchanged'] is True)
    for name in ('check_static_package_inventory.py','check_static_package_readback.py'):
        check(sha(read('bundle-closure-before-nested-fix.'+name+'.txt'))==portable['source_after_sha256'][str((BASE/name).relative_to(ROOT))])
    failure=json.loads(read('static-package-first-failure.static-package-replay.json.txt'))['runs']
    check(len(failure)==1 and failure[0]['exit_code']==1 and failure[0]['python_version']=='3.15.2')
    check(b'all primitive exclusions exercised' in read('static-package-first-failure.static-package-315.stderr.txt.txt'))
    nested=document('bundle-closure-implementation-nested-invocation.json')
    check(document('bundle-closure-implementation-nested-review.json')['structured_output']['verdict']=='approve' and nested['sources_unchanged'] is True)
    for name in ('check_static_package_inventory.py','check_static_package_readback.py'):
        check(sha(read('bundle-closure-before-label-fix.'+name+'.txt'))==nested['source_after_sha256'][str((BASE/name).relative_to(ROOT))])
    check(sha((ROOT/'src/module_builder.c').read_bytes())=='bb1485f6d941ee5357b8cb76c249e4bd6cbfca4545d6934048915c703c3325cc')
    return dict(kind='static_package_evidence_readback',checks=COUNT,passed=True,
        manifest_sha256=report['manifest_sha256'],observer_imported=False,native_execution=False,whole_main_approved=False,release_accepted=False)


if __name__=='__main__':print(json.dumps(main(),indent=2,sort_keys=True))
