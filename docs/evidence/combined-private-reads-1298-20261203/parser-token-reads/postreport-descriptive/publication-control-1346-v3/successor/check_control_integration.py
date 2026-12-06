"""I qualify sticky failure priority, preflight and exact integration source data."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


n=load('control_integration_runtime','native_controller.py')
inverse=load('control_integration_exact_source','control_source_inverse.py')
results=[]


def check(name,value):
    if not value:raise RuntimeError('I lost '+name)
    results.append(dict(name=name,passed=True))


def refuses(name,action,*,error=(ValueError,RuntimeError,SyntaxError),reason=None):
    try:action()
    except error as caught:
        if reason is not None and reason not in str(caught):raise
    else:raise RuntimeError('I lost refusal '+name)
    results.append(dict(name=name,passed=True))


def failure_priority():
    class Unpolled:
        def poll(self):raise AssertionError('I polled from failure classification')
        def wait(self):raise AssertionError('I reaped from failure classification')
    row=dict(process=Unpolled(),pid=881,argv=['/usr/bin/sample','882','1','10','-file','/model/sample.txt'],
        terminal_ns=None,returncode=None,setup_error=None,channels={name:dict(end=None,first_read_zero_ns=None,eof_processing_complete_ns=None) for name in ('stdout','stderr')})
    pump=SimpleNamespace(children={'sample':row},_owner_closed=False,_pending_signal=None,final_manifest=None)
    original=RuntimeError('I retain my original failure.')
    existing=n.owner.UnclosedOwnership(pump,original)
    check('existing strong subtype keeps identity and captures sampler facts',
        n._sampler_control_error(pump,existing,n.ForcedSamplerUnresolved,stage='primary') is existing and
        existing.sampler_at_failure['terminal_ns'] is None)
    fatal=n._sampler_control_error(pump,original,n.ForcedSamplerUnresolved,stage='primary')
    check('first primary creates exact fatal subtype',type(fatal) is n.ForcedSamplerUnresolved)
    check('first primary keeps original object and owner',fatal.primary is original and fatal.owner is pump)
    row['terminal_ns']=100;row['returncode']=-9
    for state in row['channels'].values():state.update(end='eof',first_read_zero_ns=98,eof_processing_complete_ns=99)
    check('primary snapshot survives later cleanup',fatal.sampler_at_failure['terminal_ns'] is None and
        all(state['end'] is None for state in fatal.sampler_at_failure['channels'].values()))
    for _ in range(20):check('sticky bounded secondary keeps same fatal',n._retain_control_error(fatal,OSError('x'*10000)) is fatal)
    check('secondary errors capped at sixteen',len(fatal.secondary_control_errors)==16)
    check('dropped secondary count remains visible',fatal.dropped_secondary_control_errors==4)
    replacement=KeyboardInterrupt('I retain a later interruption.')
    check('replacement retains exact original primary',n._retain_control_error(original,replacement) is replacement and replacement.replaced_primary is original)
    check('secondary text capped with marker',all(len(text)<=4096 and text.endswith('[truncated]') for text in fatal.secondary_control_errors))
    pump._pending_signal=signal.SIGTERM;pump.final_manifest=dict(model_only=True)
    cleanup=dict(manifest_path='/model/manifest.json',forensic_path='/model/forensic.json')
    for closed in (False,True):
        pump._owner_closed=closed
        try:n._raise_control_error(pump,fatal,cleanup,n.ForcedSamplerUnresolved)
        except n.ForcedSamplerUnresolved as error:
            check('final priority retains same subtype/object '+str(closed),error is fatal)
            check('final priority refreshes actual manifest '+str(closed),error.manifest is pump.final_manifest and error.native_control_manifest is pump.final_manifest)
            check('final priority retains late signal '+str(closed),error.pending_control_signal==signal.SIGTERM)
        else:raise RuntimeError('I lost sticky fatal priority')
    interrupted=n.owner.ControllerInterrupted(signal.SIGTERM);pump._pending_signal=signal.SIGINT;pump._owner_closed=True
    try:n._raise_control_error(pump,interrupted,cleanup,n.ForcedSamplerUnresolved)
    except n.owner.ControllerInterrupted as error:check('differing pending signal retained on original interruption',error is interrupted and error.signum==signal.SIGTERM and error.pending_control_signal==signal.SIGINT)
    else:raise RuntimeError('I lost the original interruption')
    no_process=SimpleNamespace(children={'sample':dict(process=None)})
    check('missing Popen is not live sampler ownership',n._sampler_control_error(no_process,original,n.ForcedSamplerUnresolved,stage='primary') is original)
    row['channels']['stdout']['end']='read_failed'
    check('postcleanup missing EOF fatal without previous primary',type(n._sampler_control_error(pump,None,n.ForcedSamplerUnresolved,stage='after-finalization')) is n.ForcedSamplerUnresolved)
    row['channels']['stdout']['end']='eof'
    for name,change in {
        'terminal':lambda r:r.update(terminal_ns=None),
        'nonEOF':lambda r:r['channels']['stdout'].update(end='read_failed'),
        'zero read':lambda r:r['channels']['stdout'].update(first_read_zero_ns=None),
        'finalizer':lambda r:r['channels']['stdout'].update(eof_processing_complete_ns=None),
        'stored setup error':lambda r:r.update(setup_error='I retain setup failure.'),
        'missing channel':lambda r:r['channels'].pop('stderr')}.items():
        bad=copy.deepcopy(row);change(bad);modeled=SimpleNamespace(children={'sample':bad},final_manifest=None)
        check('each unresolved fact independently fatal '+name,
            type(n._sampler_control_error(modeled,original,n.ForcedSamplerUnresolved,stage='primary')) is n.ForcedSamplerUnresolved)
    big=RuntimeError('x'*10000);bounded=n.ControlUnresolved(pump,big);text=str(bounded).split(' Primary: ',1)[1]
    check('primary rendering bounded with marker',len(text)<=4096 and text.endswith('[truncated]') and bounded.primary is big)
    malformed=copy.deepcopy(row);del malformed['channels']['stdout']['first_read_zero_ns']
    malformed_owner=SimpleNamespace(children={'sample':malformed},final_manifest=None)
    classified=n._sampler_control_error(malformed_owner,original,n.ForcedSamplerUnresolved,stage='primary')
    check('malformed row cannot escape classification or lose primary',type(classified) is n.ForcedSamplerUnresolved and classified.primary is original and classified.sampler_classification_failed is True and type(classified.sampler_classification_error) is KeyError)
    class BrokenRepr(RuntimeError):
        def __repr__(self):raise RuntimeError('I model failed error rendering')
    fresh=n.ControlUnresolved(pump,original);n._retain_control_error(fresh,BrokenRepr())
    check('failed rendering preserves exact primary',fresh.primary is original and '<unprintable>' in fresh.secondary_control_errors[0])


def policies_and_paths():
    valid=dict(event='owned-ready',kind='nonfatal',nonfatal_fixture=True)
    check('known nonfatal ready policy',n._nonfatal_fixture_policy(valid)['known_nonfatal_fixture_policy'])
    for key,value in [('kind','live'),('nonfatal_fixture',False),('nonfatal_fixture',1),('nonfatal_fixture','true'),('event','other')]:
        bad=dict(valid);bad[key]=value
        refuses('nonfatal ready policy refuses '+key+repr(value),lambda:n._nonfatal_fixture_policy(bad),error=n.product.identity.Refusal)
    with tempfile.TemporaryDirectory(prefix='control-integration-paths-') as tmp:
        root=Path(tmp).resolve();link=root/'indirect';link.symlink_to(root,target_is_directory=True);existing=root/'existing';existing.mkdir()
        for name,call in [('live',lambda p:n.live_fixture_control({},p)),('identity',lambda p:n.identity_fixture_control({},p,kind='nonfatal')),('alarm',lambda p:n.alarm_fixture_control({},p)),('forced',lambda p:n.forced_fixture_control({},p))]:
            with patch.object(n,'prepared_unchanged',side_effect=AssertionError('I reached context before output preflight')) as prep,patch.object(n.owner,'OwnedPump',side_effect=AssertionError('I reached owner before output preflight')) as owner:
                for path in [Path('relative'),link/'new',existing]:refuses('fresh realpath preflight '+name+' '+path.name,lambda:call(path),error=n.admission.AdmissionRefusal)
                refuses('nonexistent parent preflight '+name,lambda:call(root/'missing'/'new'),error=FileNotFoundError)
                check('missing parent was not created '+name,not (root/'missing').exists())
                check('invalid output starts no context or owner '+name,prep.call_count==owner.call_count==0)


def source_correspondence():
    current=(BASE/'native_controller.py').read_text();delta=json.loads((BASE/'control-integration-source-delta.json').read_bytes())
    before=(BASE/'control-integration-before-native.py.txt').read_text()
    check('complete exact source inverse',inverse.restore_native(current)==before)
    prior_operations=[
    {
        "name": "observer_paths",
        "node_type": "FunctionDef",
        "before_sha256": "a5fd96cef25771ce99437e249f007a433bdb4bb891c709bbf175b2ed48e3a61b",
        "after_sha256": "73213c762896f52c366f3853d54aabf9263a489425e1aaea3132fadbc2fe9d00"
    },
    {
        "name": "live_fixture_control",
        "node_type": "FunctionDef",
        "before_sha256": "6ea74a3824d47058f8912bb47fbbae066b10fcec80391f4d718e229e0bfb807a",
        "after_sha256": "b99493c3dd90a8871dd97635b2f0b0d4aefe5e44c26892686f0ce1f0552a1d0c"
    },
    {
        "name": "ControlUnresolved",
        "node_type": "ClassDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "608fe9cd8b47f8f7248a8492e45756243219a567404f86026bdb971994886703"
    },
    {
        "name": "LiveSamplerUnresolved",
        "node_type": "ClassDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "5955f750e0133fdd2ad9276325d96d28b28b77f066f21148835f0dd43eb0a5a4"
    },
    {
        "name": "AlarmSamplerUnresolved",
        "node_type": "ClassDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "23cfc7fd6f3cc23982b9878b0a0741b3a7c537437409d4b28dcef9ad18d4634b"
    },
    {
        "name": "_control_error_text",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "cab70b31039e5a9c14b28e087ae94c174f4211816bdec54fcc37a0461a65b747"
    },
    {
        "name": "_retain_control_error",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "d84563e8bdf1d5577a60db6997ce8e0a257cb5b19c7c3fa319e3a61b1e4964e0"
    },
    {
        "name": "_sampler_control_error",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "7edd1d300294e8e9748687f66519da5bd97560b742ddc869f61faa15ee2b4d2f"
    },
    {
        "name": "_raise_control_error",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "ea68b5086a272bb73bcdf151acbc96fc2c9e7bde40785d2bf7464a7528f3b859"
    },
    {
        "name": "_control_output",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "9c8395441260bd97c1228eb8cb62acdf355ca3afbb28ea78e18e8ab622ae2157"
    },
    {
        "name": "_created_control_output",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "fe5e772961e8d1341de43aa18e10e660809b1b11152875c215f7972e696fffda"
    },
    {
        "name": "_nonfatal_fixture_policy",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "281ac431d8abc8e9d3788a0d2aa7b0268274c9d28b9d72e37f9d6a3be06ed175"
    },
    {
        "name": "_sampler_report_argv",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "e8483434ae7284f93b40ea7600102ce2d1b9931bb75a31be0a6753fe89dd35d4"
    },
    {
        "name": "_identity_packet_facts",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "f0110cad738c13d393b6b052afeb79899441d4f8a198d2f9e4622b05bc8aa1ba"
    },
    {
        "name": "_identity_retained_queries",
        "node_type": "FunctionDef",
        "before_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "after_sha256": "2f11f058a7b2aecee7cf4c259efef852705922d9d0ae64adbf6b5045e8272e9a"
    },
    {
        "name": "identity_fixture_control",
        "node_type": "FunctionDef",
        "before_sha256": "c2640407f47699dacc53bb6a43cab6305ef5a6987f7ed94f9b5562ee17f46b5a",
        "after_sha256": "11b689a09cdd4eec39477b29611b4d1ef22b1daa425d4f0ecaf2a26a6a52e874"
    },
    {
        "name": "alarm_fixture_control",
        "node_type": "FunctionDef",
        "before_sha256": "a8216489a7012353a6f09636b493571a0d6092a1a9ea3ea78279a0a4daf1c11e",
        "after_sha256": "e845004f4f2b6f59676d30e6e8fc2144d0db876360aad1196364513adbeda79f"
    },
    {
        "name": "ForcedSamplerUnresolved",
        "node_type": "ClassDef",
        "before_sha256": "ead54dd9f97c8a25e44933b459b1f70df0c86e23162b265e616551c663b5b959",
        "after_sha256": "fc3012fcb555af3e0073328d1b53047444c6f7292c29b1e245c774ea1ea0d259"
    },
    {
        "name": "forced_fixture_control",
        "node_type": "FunctionDef",
        "before_sha256": "49b320d5a86c0400ad32ef496c455841900d1deecca9684181a6fe891776e7a4",
        "after_sha256": "86d55c55974393fa5e0f4034641debbaa04db5aa5aea89f51ffb389ae5b431d8"
    },
    {
        "name": "held_writer_control",
        "node_type": "FunctionDef",
        "before_sha256": "643e41143e23ff9d36c5066e7986d6f58f729410042166becf7f9214a2b0a2f4",
        "after_sha256": "d095601085932ade2fa1f6d725c1bf0371653b68d3d4700ced3d142f6894c5b1"
    }
]
    check('advisory source delta keeps exact baseline identity',(delta['baseline_commit'],delta['baseline_git_blob'],delta['before_sha256'])==('fc4dd1f4835349e99a0c061885cd44cdff8f9746','dad946ffdbef3b617e025efcc37a5aba70251d42','664752bbf48b1a6c273cb3dad39415b939c1e989e9ca43ff3b280a39a167966d'))
    check('advisory source delta keeps all20operation names/order',[o['name'] for o in delta['operations']]==[o['name'] for o in prior_operations])
    for operation,prior in zip(delta['operations'],prior_operations):
        check('advisory source delta keeps prior kind '+operation['name'],operation['node_type']==prior['node_type'])
        check('advisory source delta keeps all prior before bytes '+operation['name'],inverse.sha(operation['before'].encode())==prior['before_sha256'])
        if operation['name']!='observer_paths':
            check('advisory source delta keeps unrelated after bytes '+operation['name'],inverse.sha(operation['after'].encode())==prior['after_sha256'])

    check('all new source proof inputs retained',{'control_source_inverse.py','control-integration-source-delta.json','control-integration-source-pins.json','control-integration-before-native.py.txt','death-sampler.before-forced.py.txt'}<={p.name for p in n.observer_paths()})
    check('death-source proof input exists',(BASE/'death-sampler.before-forced.py.txt').is_file())
    refuses('unreviewed current source refuses inverse',lambda:inverse.restore_native(current+'unreviewed=1\n'))
    for name,change in {
        'wrong after digest':lambda v:v.update(after_sha256='0'*64),
        'changed named span':lambda v:v['operations'][0].update(after=v['operations'][0]['after']+'# changed\n'),
        'wrong AST name':lambda v:v['operations'][0].update(name='not_a_definition'),
        'wrong AST kind':lambda v:v['operations'][0].update(node_type='ClassDef'),
        'duplicate edit':lambda v:v['operations'].append(copy.deepcopy(v['operations'][-1])),
        'changed old body':lambda v:next(o for o in v['operations'] if o['before']).update(before='def unrelated(): pass\n'),
        'wrong baseline blob':lambda v:v.update(baseline_git_blob='0'*40)}.items():
        bad=copy.deepcopy(delta);change(bad);refuses('exact delta refuses '+name,lambda:inverse.restore_native(current,delta=bad))
    for name,changed in [('unrelated appended code',current+'unrelated=1\n'),('duplicate named definition',current+'def live_fixture_control(): pass\n')]:
        bad=copy.deepcopy(delta);bad['after_sha256']=hashlib.sha256(changed.encode()).hexdigest()
        refuses('isolated forged-after digest cannot hide '+name,lambda:inverse.restore_native(changed,delta=bad))
    old_gate=load('integration_old_held_gate_probe','check_held_gates.py')
    with patch.object(old_gate.integration_inverse,'restore_native',lambda raw:raw):
        refuses('old held byte pin still fails on unreconstructed new source',old_gate.static_sources,reason='reviewed token and byte source pins agree')
    old_data=load('integration_old_held_inverse_probe','check_held_data.py')
    with patch.object(old_data.integration_inverse,'restore_native',lambda raw:raw):
        refuses('old held tail pin remains live on unreconstructed current source',old_data.source_inverses,reason='changed reviewed held tail')
    def restore_only_held_tail(raw):
        unused,start,end,block=inverse.definition_block(raw,'held_writer_control')
        legacy=inverse.definition_block(before,'held_writer_control')[3]
        return raw[:start]+legacy+raw[end:]
    with patch.object(old_data.integration_inverse,'restore_native',restore_only_held_tail):
        try:old_data.source_inverses()
        except RuntimeError as error:check('old held entire-file inverse assertion remains live',error.args[0][0]=='entire native controller source inverse')
        else:raise RuntimeError('I bypassed the old whole-file assertion')


def main():
    failure_priority();policies_and_paths();source_correspondence()
    print(json.dumps(dict(kind='control_integration_priority_source_policy_data',count=len(results),controls=results,
        helper_unit_owners_are_modeled=True,source_negative_cases_deliberately_replace_after_digest=True,
        old_assertion_probes_deliberately_bypass_inverse_to_require_failure=True,native_execution=False,
        native_controls_qualified=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
