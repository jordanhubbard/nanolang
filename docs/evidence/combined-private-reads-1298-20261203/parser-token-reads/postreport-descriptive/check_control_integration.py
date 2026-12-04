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
    check('all new source proof inputs retained',{'control_source_inverse.py','control-integration-source-delta.json','control-integration-source-pins.json','control-integration-before-native.py.txt'}<={p.name for p in n.observer_paths()})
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
