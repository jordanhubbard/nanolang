"""I reproduce a live-tail source dispatch over simulated owners; no native runs."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('actual_live_tail_existing_model',BASE/'check_native_live_control.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
original=m.patch;observed=[];state={};ConcreteOwner=m.n.owner.OwnedPump


def object_patch(target,name,*args,**kwargs):
    if target is m.n.product and name=='finish_owned':
        def unclosed(pump,parent,packet):
            state['owner']=pump
            # I model the documented finalizer return with unresolved ownership.
            # Existing model cleanup later retires only simulated processes.
            return pump.capture_forensics('I model failed cleanup with an unclosed owner.')
        args=(unclosed,*args[1:])
    elif target is m.n and name=='prepared_unchanged':
        callback=args[0]
        def prepared(context):
            owner=state.get('owner')
            if owner is not None:
                sample=owner.children['sample']
                observed.append(dict(owner_closed=owner._owner_closed,sample_terminal_ns=sample['terminal_ns'],
                    sample_returncode=sample['process'].returncode,actual_concrete_owner=type(owner) is ConcreteOwner,
                    sample_writers=sorted(sample['process'].writers)))
            return callback(context)
        args=(prepared,*args[1:])
    return original.object(target,name,*args,**kwargs)


try:
    m.patch=SimpleNamespace(object=object_patch)
    m.run_case(failure='primary-mid')
finally:m.patch=original

if len(observed)!=1 or observed[0]['owner_closed'] is not False or observed[0]['sample_terminal_ns'] is not None or not observed[0]['actual_concrete_owner']:
    raise RuntimeError(('I failed to reproduce my unclosed live-tail source dispatch.',observed,[(r['name'],r['passed']) for r in m.results]))
if not state['owner']._owner_closed:raise RuntimeError('I left my simulated model owner unclosed.')
print(json.dumps(dict(kind='actual_live_tail_source_model_reproduction',source_sha256=hashlib.sha256((BASE/'native_controller.py').read_bytes()).hexdigest(),
    actual_live_control_function_executed=True,finalizer_return_modeled=True,prepared_source_guard_stubbed=True,
    observed_final_prepared_calls=observed,existing_primary_mid_assertions=m.results,simulated_owner_closed_after_fixture=True,
    actual_processes_or_native_helpers=False,actual_Git_executed=False,native_reproduction=False,repair_required_before_native_use=True),indent=2))
