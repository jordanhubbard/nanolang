"""I exercise actual control tails over real pipes and fully simulated processes."""
import ast
import copy
import hashlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parent
results=[];cases=[]
TARGETS={'live':'live_fixture_control','wrong-parent':'identity_fixture_control','nonfatal':'identity_fixture_control',
    'alarm':'alarm_fixture_control','forced':'forced_fixture_control','held-writer':'held_writer_control'}
MODELS={'live':'check_native_live_control.py','wrong-parent':'check_native_identity_controls.py','nonfatal':'check_native_identity_controls.py',
    'alarm':'check_native_alarm_control.py','forced':'check_native_forced_control.py','held-writer':'check_native_held_writer.py'}


def check(name,value):
    if not value:raise RuntimeError('I fail my control-tail case: '+name)
    results.append(dict(name=name,passed=True))


def load(name,file,*,text_source=False):
    if text_source:spec=importlib.util.spec_from_loader(name,importlib.machinery.SourceFileLoader(name,str(BASE/file)))
    else:spec=importlib.util.spec_from_file_location(name,BASE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class Observed(BaseException):pass


def run(label,mode='closed',failure=None,*,historical=False):
    m=load('tail_model_'+label.replace('-','_'),MODELS[label])
    if historical:m.n=load('tail_old_native','native-controller.before-control-tail.py.txt',text_source=True)
    original_patch=m.patch;native=getattr(m.n,TARGETS[label]);real_finish=m.n.product.finish_owned;concrete=m.n.owner.OwnedPump
    state=dict(final_prepared=[],calls=0,result=None,error=None,owner=None)
    def object_patch(target,name,*args,**kwargs):
        if target is m.n.product and name=='finish_owned':
            callback=args[0]
            def finish(owner,parent,packet):
                state['owner']=owner;state['cleanup']=packet
                if mode=='unclosed':return owner.capture_forensics('I model an unclosed finalizer return.')
                value=callback(owner,parent,packet)
                if mode=='pending':owner._receive(signal.SIGTERM,None)
                return value
            args=(finish,*args[1:])
        elif target is m.n and name=='prepared_unchanged':
            callback=args[0]
            def prepared(context):
                state['calls']+=1;owner=state['owner']
                if owner is not None:
                    sample=owner.children.get('sample');process=None if sample is None else sample['process']
                    state['final_prepared'].append(dict(owner_closed=owner._owner_closed,pending=owner._pending_signal,
                        concrete_owner=type(owner) is concrete,sample_terminal_ns=None if sample is None else sample['terminal_ns'],
                        sample_live=False if process is None else process.returncode is None))
                return callback(context)
            args=(prepared,*args[1:])
        return original_patch.object(target,name,*args,**kwargs)
    def capture(*args,**kwargs):
        try:state['result']=native(*args,**kwargs)
        except BaseException as error:
            state['error']=error;owner=state['owner']
            state['custody_before_extra_cleanup']=dict(
                actual_owner=owner is not None and type(owner) is concrete,
                manifest_same=getattr(error,'native_control_manifest',object())==owner.final_manifest if owner is not None else False,
                cleanup_present=hasattr(error,'native_control_cleanup'),
                owner_reference=getattr(error,'owner',None) is owner,
                closed=owner._owner_closed if owner is not None else None)
            if failure is not None:raise
            # I retire only simulated owners while all signal/Popen mocks remain installed.
            if owner is not None and not owner._owner_closed:real_finish(owner,None,copy.deepcopy(state['cleanup']))
            if owner is not None and not owner._owner_closed:raise RuntimeError('I retain an unclosed simulated fixture.')
            raise Observed from error
        return state['result']
    m.patch=SimpleNamespace(object=object_patch,multiple=original_patch.multiple,dict=original_patch.dict)
    try:
        with patch.object(subprocess,'Popen',side_effect=AssertionError('I forbid an actual launch.')),patch.object(m.n,TARGETS[label],capture):
            try:
                kwargs={} if failure is None else dict(failure=failure)
                if label in ('wrong-parent','nonfatal'):m.run_case(label,**kwargs)
                else:m.run_case(**kwargs)
            except Observed:pass
    finally:m.patch=original_patch
    tag=label+' '+mode+' '+str(failure)+' '+('before' if historical else 'after')
    check('one initial prepared call '+tag,state['calls']>=1)
    check('owner concrete and finally closed '+tag,type(state['owner']) is concrete and state['owner']._owner_closed)
    check('existing model assertions remain passing '+tag,all(r['passed'] is True for r in m.results))
    if historical:
        check('historical forbidden call reproduced '+tag,len(state['final_prepared'])==1 and state['final_prepared'][0]['owner_closed'] is False and state['final_prepared'][0]['sample_live'])
        check('historical exact strong type '+tag,type(state['error']) is m.n.LiveSamplerUnresolved)
    elif mode=='closed' and failure is None:
        check('healthy final prepared check retained '+tag,len(state['final_prepared'])==1 and state['final_prepared'][0]['owner_closed'] and state['final_prepared'][0]['pending'] is None)
        check('healthy result retained '+tag,type(state['result']) is dict and state['error'] is None)
        body=json.dumps(state['result'],allow_nan=False).encode();json.loads(body,object_pairs_hook=m.n.product.phase.unique_object)
        runner=load('tail_shape_run','observer_run.py');obj=runner.FixedRun.__new__(runner.FixedRun);obj._core=m.n
        obj._prepared=obj._normalize(state['result']['prepared_context']);obj._control_result(label,state['result'])
        check('actual model-return shape accepted by run validator '+tag,bool(body))
    else:
        check('aborted final prepared check suppressed '+tag,state['final_prepared']==[] and state['calls']==1)
        check('aborted result absent '+tag,state['result'] is None and state['error'] is not None)
        custody=state['custody_before_extra_cleanup']
        check('actual error custody retained '+tag,custody['actual_owner'] and custody['manifest_same'] and custody['cleanup_present'])
        if failure is not None:
            check('prior strong sampler exact type '+tag,type(state['error']) is m.n.LiveSamplerUnresolved)
            check('prior strong actual owner '+tag,custody['owner_reference'])
            if failure=='cancel-mid':
                check('original cancellation exact type '+tag,type(state['error'].primary) is m.n.owner.ControllerInterrupted and state['error'].primary.signum==signal.SIGTERM)
            else:check('original primary exact text '+tag,str(state['error'].primary)=='I model live sampler primary.')
        elif mode=='unclosed':
            expected=m.n.owner.UnclosedOwnership if label=='held-writer' else m.n.ControlUnresolved
            check('unclosed no-primary exact type '+tag,type(state['error']) is expected)
            check('unclosed actual owner retained '+tag,custody['owner_reference'] and custody['closed'] is False)
        else:
            check('pending exact cancellation '+tag,type(state['error']) is m.n.owner.ControllerInterrupted and state['error'].signum==signal.SIGTERM)
            check('pending owner already closed '+tag,custody['closed'] is True)
    cases.append(dict(label=label,mode=mode,failure=failure,historical=historical,existing_assertions=len(m.results),final_prepared_calls=len(state['final_prepared']),
        error_type=None if state['error'] is None else type(state['error']).__name__,actual_control_body_executed=True,simulated_owner_closed=True))


def audit():
    source=(BASE/'native_controller.py').read_text();tree=ast.parse(source);rows=[]
    expected=ast.dump(ast.parse('primary is None and pump._owner_closed and pump._pending_signal is None',mode='eval').body,include_attributes=False)
    for function in tree.body:
        if not isinstance(function,ast.FunctionDef) or function.name not in set(TARGETS.values()):continue
        found=[]
        for block in ast.walk(function):
            if not isinstance(block,ast.Try):continue
            for i,node in enumerate(block.body[:-1]):
                if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='finish_owned':found.append(block.body[i+1])
        check('unique post-finalizer guard '+function.name,len(found)==1 and isinstance(found[0],ast.If))
        check('exact cached-state guard '+function.name,ast.dump(found[0].test,include_attributes=False)==expected)
        queries=[n for n in ast.walk(found[0]) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='prepared_unchanged']
        check('final query inside guard '+function.name,len(queries)==1)
        rows.append(function.name)
    check('all five functions audited',set(rows)==set(TARGETS.values()))


def main():
    audit();run('live','unclosed','primary-mid',historical=True)
    for label in TARGETS:
        for mode in ('closed','unclosed','pending'):run(label,mode)
    for mode in ('closed','unclosed'):
        for failure in ('primary-mid','cancel-mid'):run('live',mode,failure)
    print(json.dumps(dict(kind='control_tail_actual_function_pipe_models',count=len(results),controls=results,cases=cases,
        native_controller_sha256=hashlib.sha256((BASE/'native_controller.py').read_bytes()).hexdigest(),
        pre_edit_native_sha256=hashlib.sha256((BASE/'native-controller.before-control-tail.py.txt').read_bytes()).hexdigest(),
        prepared_context_stubbed=True,real_control_data_and_readers_executed=True,all_processes_queues_signals_modeled=True,
        actual_Git_or_native_execution=False,whole_main_approved=False,release_accepted=False),indent=2))


if __name__=='__main__':main()
