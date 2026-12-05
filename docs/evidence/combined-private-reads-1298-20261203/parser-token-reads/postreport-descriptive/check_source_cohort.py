"""I model original source admission; only my explicit provider case reads Git-bound data."""
import contextlib
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock,patch

BASE=Path(__file__).resolve().parent
CATALOG_SHA='32d5042253e52b271429289bf7c4cf87cb3e68d567fa7d011edb05c0daefc02a'
PROVIDER_DIRECTORY=Path('/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/parser-caller-original-run-47308684183')
ENV=dict(GITHUB_ACTIONS='true',GITHUB_REPOSITORY='jordanhubbard/nanolang',GITHUB_RUN_ID='123',
         GITHUB_RUN_ATTEMPT='1',GITHUB_JOB='source_cohort_model',GITHUB_SHA='a'*40)
HOST=dict(system='Darwin',machine='arm64',kernel_release='modeled',kernel_version='modeled',macos_version='modeled')
TREE=b'I model the previously independently bound original tree bytes.\n'
results=[]

def check(name,value):
    if not value:raise RuntimeError('I fail my source-cohort control: '+name)
    results.append(dict(name=name,passed=True))

def load(raw=None):
    filename=BASE/'native_admission.py'
    if raw is None:
        spec=importlib.util.spec_from_file_location('source_cohort_admission',filename)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
    module=SimpleNamespace(__name__='authored_source_cohort_old_variant',__file__=str(filename))
    exec(compile(raw,str(filename),mode='exec',optimize=0),module.__dict__)
    return module

class ModelPath:
    def __init__(self,value):self.value=str(value)
    def __str__(self):return self.value
    def __eq__(self,other):return type(other) is ModelPath and self.value==other.value
    def __truediv__(self,name):return ModelPath(self.value+'/'+name)
    def resolve(self,strict=False):return self
    def read_bytes(self):
        if self.value.endswith('/scripts/ci_current_emitter_cpu.py'):return b'modeled trusted controller source'
        if self.value.endswith('/scripts/ci_selfhosted_compound_audit.py'):return b'modeled trusted guard source'
        raise RuntimeError('I refuse an unexpected modeled source read.')

@contextlib.contextmanager
def model(module,rows):
    guard=SimpleNamespace(source_guard=Mock(return_value=copy.deepcopy(rows)))
    binding=SimpleNamespace(guard=guard,read=Mock(return_value={'modeled_provider':True}))
    factory=Mock(return_value=binding)
    def git(root,*args):
        if args==('rev-parse','HEAD'):return module.PRODUCT.encode()+b'\n'
        if args==('ls-tree','-r',module.PRODUCT):return TREE
        raise RuntimeError('I refuse an unexpected modeled Git query.')
    root=ModelPath('/Users/runner/work/nanolang/nanolang')
    with contextlib.ExitStack() as stack:
        for target,name,value in [(module,'Path',ModelPath),(module,'ROOT',root),
            (module,'host_identity',Mock(return_value=dict(HOST))),
            (module.platform,'system',Mock(return_value='Darwin')),
            (module.platform,'machine',Mock(return_value='arm64')),
            (module.provider,'ProviderBinding',factory),(module,'git',Mock(side_effect=git)),
            (subprocess,'Popen',Mock(side_effect=RuntimeError('I forbid a source-model process.')))]:
            stack.enter_context(patch.object(target,name,value))
        stack.enter_context(patch.dict(os.environ,ENV,clear=True))
        state=SimpleNamespace(root=root,guard=guard,binding=binding,factory=factory,module=module,launch=subprocess.Popen)
        yield state
        check('modeled constructor launches no process',state.launch.call_count==0)

def refused(module,rows,label):
    with model(module,rows) as state,patch.object(module.SourceAdmission,'evidence') as evidence,patch.object(module.SourceAdmission,'unchanged') as unchanged:
        caught=None
        try:module.SourceAdmission(state.root,dict(ENV))
        except module.AdmissionRefusal as error:caught=error
        check(label+' exact cohort refusal',type(caught) is module.AdmissionRefusal and str(caught)=='I refuse an incomplete original source snapshot.')
        check(label+' full guard ran once',state.guard.source_guard.call_count==1 and len(state.guard.source_guard.return_value)==len(rows))
        check(label+' two fixed Git reads',state.module.git.call_count==2)
        check(label+' no subsequent publication or recheck',not evidence.called and not unchanged.called and not state.binding.read.called)

def admitted(module,rows,label):
    with model(module,rows) as state:
        obj=module.SourceAdmission(state.root,dict(ENV))
        check(label+' all actual catalog records retained',obj.sources==rows and len(obj.sources)==len(rows))
        check(label+' constructor full guard once',state.guard.source_guard.call_count==1)
        check(label+' frozen guard command adapter installed',type(state.guard.subprocess) is module.guard_commands.PinnedCommands)
        check(label+' exact modeled tree retained',obj.tree==TREE and obj.source_tree_sha256==hashlib.sha256(TREE).hexdigest())
        receipt=obj.unchanged()
        check(label+' unchanged rechecks actual record set',state.guard.source_guard.call_count==2 and receipt['sources']==rows)
        check(label+' unchanged rechecks fixed Git head/tree',state.module.git.call_count==4)
        check(label+' custody is not host attestation',receipt['job_identity_is_not_host_attestation'] is True)
        for flag in ('tools_SDK_admitted','provider_restored','native_controls_qualified','native_execution_approved',
                     'descriptive_raw_report_valid','original_gate_passed','adopted','release_accepted'):
            check(label+' keeps '+flag+' false',receipt[flag] is False)
        obj.read_provider('modeled_archive',{}, {})
        check(label+' read forwards full cohort unchanged',state.binding.read.call_args.args[3]==rows and state.binding.read.call_args.kwargs=={'expected_source_tree':TREE})
        check(label+' provider bracket full guard four calls',state.guard.source_guard.call_count==4)
        def unchanged_refusal(reason):
            caught=None
            try:obj.unchanged()
            except module.AdmissionRefusal as error:caught=error
            check(label+' '+reason+' exact refusal',type(caught) is module.AdmissionRefusal and str(caught)=='I refuse '+reason+'.')
        guard_before=state.guard.source_guard.call_count;git_before=state.module.git.call_count
        state.module.host_identity.return_value=dict(HOST,macos_version='changed-model')
        unchanged_refusal('changed native OS custody')
        check(label+' host change stops before Git/source guard',state.module.git.call_count==git_before and state.guard.source_guard.call_count==guard_before)
        state.module.host_identity.return_value=dict(HOST)
        with patch.dict(os.environ,{'SOURCE_COHORT_MODEL_CHANGE':'1'}):
            unchanged_refusal('changed job or environment custody')
        check(label+' environment change stops before Git/source guard',state.module.git.call_count==git_before and state.guard.source_guard.call_count==guard_before)
        normal_git=state.module.git.side_effect
        state.module.git.side_effect=lambda root,*args:b'foreign-model-head\n'
        unchanged_refusal('changed original product Git custody')
        check(label+' wrong HEAD invokes no source guard',state.module.git.call_count==git_before+1 and state.guard.source_guard.call_count==guard_before)
        state.module.git.side_effect=lambda root,*args:module.PRODUCT.encode()+b'\n' if args==('rev-parse','HEAD') else b'foreign-model-tree'
        unchanged_refusal('changed original product Git custody')
        check(label+' wrong tree invokes no source guard',state.module.git.call_count==git_before+3 and state.guard.source_guard.call_count==guard_before)
        state.module.git.side_effect=normal_git
        # I independently mutate one valid record after successful construction.
        changed=copy.deepcopy(rows);name=next(iter(changed));changed[name]['sha256']='0'*64
        state.guard.source_guard.return_value=changed;caught=None
        try:obj.unchanged()
        except module.AdmissionRefusal as error:caught=error
        check(label+' changed source record still refuses',type(caught) is module.AdmissionRefusal and str(caught)=='I refuse changed original source bytes.')

def real_provider(module,rows):
    # I execute only trusted checkout Python. I never execute ZIP members.
    root=BASE
    while not (root/'.git').exists():root=root.parent
    controller=(root/'scripts/ci_current_emitter_cpu.py').read_bytes()
    guard=(root/'scripts/ci_selfhosted_compound_audit.py').read_bytes()
    binding=module.provider.ProviderBinding(controller,guard)
    archive=PROVIDER_DIRECTORY/'15830416017.zip'
    metadata=json.loads((PROVIDER_DIRECTORY/'darwin-bootstrap.artifact.json').read_bytes())
    job=json.loads((PROVIDER_DIRECTORY/'darwin-bootstrap.job.json').read_bytes())
    authority=json.loads((BASE/'reader-source-authority.json').read_bytes())
    tree=Path(authority['source_tree_retained_private_path']).read_bytes()
    check('real provider expected tree byte pin',len(tree)==118559218 and hashlib.sha256(tree).hexdigest()==authority['source_tree_sha256'])
    with patch.object(subprocess,'Popen',side_effect=RuntimeError('I forbid a provider-data process.')) as launch:
        result=binding.read(archive,metadata,job,rows,expected_source_tree=tree)
    check('real provider launches no process',launch.call_count==0)
    check('real provider accepts complete5465superset',len(rows)==5465 and len(result['bootstrap']['sources'])==1395)
    check('real provider retains six images and six hosts',len(result['images'])==len(result['hosts'])==6)
    check('real provider raw tree equality',result['source_tree']==tree)
    check('real provider generated index custody',hashlib.sha256(result['generated_index']).hexdigest()==result['bootstrap']['sources']['modules/index.json'])
    check('real provider failed original outcome preserved',job['conclusion']=='failure' and result['custody']['original_gate_passed'] is False)
    check('real provider no native/release acceptance',result['custody']['native_execution_not_checked'] is True and result['custody']['release_accepted'] is False)

def main():
    module=load()
    if not __debug__:
        with patch.object(module,'git') as git:
            caught=None
            try:module.SourceAdmission(module.ROOT,dict(ENV))
            except module.AdmissionRefusal as error:caught=error
            check('optimized admission still refuses',type(caught) is module.AdmissionRefusal and str(caught)=='I refuse optimized native source admission.')
            check('optimized refusal before any Git',git.call_count==0)
    else:
        raw=(BASE/'reader-source-catalog.json').read_bytes();check('actual catalog externally pinned',hashlib.sha256(raw).hexdigest()==CATALOG_SHA)
        catalog=json.loads(raw)['sources'];rows={name:{key:row[key] for key in ('git_blob','sha256','size')} for name,row in catalog.items()}
        bootstrap=json.loads((BASE/'reader-source-provider-sources.json').read_bytes());subset={name:rows[name] for name in bootstrap if name!='modules/index.json'}
        check('actual distinct source cohorts',len(rows)==5465 and len(subset)==1394 and set(subset)<set(rows))
        old_raw=(BASE/'source-cohort-before-native_admission.py.txt').read_bytes();new_raw=(BASE/'native_admission.py').read_bytes()
        check('pre-fix source exact committed c743 bytes',hashlib.sha256(old_raw).hexdigest()=='b93b15cff0bb710608f15c38034b4a2c11a7604f4271142c09ce42af26f3bf87')
        needle=b"        require(bool(self.tree) and len(self.sources)==1394,'an incomplete original source snapshot')"
        check('one old count site',old_raw.count(needle)==1)
        expected=old_raw.replace(needle,b'        # I guard all5465non-evidence files;1394is only my provider bootstrap subset.\n'+needle.replace(b'==1394',b'==5465'))
        check('exact one-literal-plus-comment runtime delta',new_raw==expected)
        old=load(old_raw)
        refused(old,rows,'old source complete5465')
        admitted(old,subset,'old source bootstrap1394')
        admitted(module,rows,'corrected complete5465')
        refused(module,subset,'corrected bootstrap1394')
        reduced=dict(rows);del reduced[next(iter(reduced))]
        enlarged=dict(rows);enlarged['source-cohort.synthetic-model-row']=dict(next(iter(rows.values())))
        check('count mutations change exactly one record',len(reduced)==5464 and len(enlarged)==5466 and set(rows)-set(reduced)=={next(iter(rows))} and set(enlarged)-set(rows)=={'source-cohort.synthetic-model-row'})
        refused(module,reduced,'corrected missing5464');refused(module,enlarged,'corrected extra5466')
        real_provider(module,rows)
    print(json.dumps(dict(kind='original_source_cohort_source_data_controls',count=len(results),controls=results,
        source_guard_and_native_OS_Git_queries_modeled=True,actual_original_provider_data_read=__debug__,
        native_positive_path_executed=False,native_product_or_helper_execution=False,
        independent_full_reader_checked=False,release_accepted=False),indent=2))

if __name__=='__main__':main()
