"""I supplement frozen composition controls without changing the public reader API."""
import ast,contextlib,dataclasses,hashlib,json,os
from pathlib import Path
from unittest.mock import patch
B=Path(__file__).resolve().parent
if os.statvfs(B).f_favail<=1000:raise RuntimeError('I require evidence inodes.')
source=(B/'check_command_composition.py').read_text();marker='def refuse(';assert source.count(marker)==1
# This is trusted current control source, never a retained provider/observer artifact.
ns={'__file__':str(B/'check_command_composition.py')};exec(compile(source[:source.index(marker)],'<trusted-composition-baseline-controls>','exec'),ns)
m=ns['m'];a=ns['args'][0];baseline=ns['results'][0];checks=ns['checks'];check=ns['check'];children=dict(baseline.components)
def refuse(label,fn):
    error=None
    try:fn()
    except Exception as raised:error=raised
    check(label+' private refusal',type(error) is m.CompositionRefusal and error.args==('I refuse my preparation reader composition.',) and error.__cause__ is None and error.__context__ is None and error.__suppress_context__ is False)
GATES=(('inputs',m.inputs,'verify'),('helper_resolutions',m.helper_resolutions,'verify'),('helper_commands',m.helper_commands,'verify'),('restoration',m.admission,'verify_restore'),('resources',m.admission,'verify_resources'),('provider',m.provider,'verify'),('source',m.source,'verify_original'))
@contextlib.contextmanager
def wiring(child):
    calls=[]
    with contextlib.ExitStack() as stack:
        for name,module,method in GATES:
            def call(*passed,name=name):calls.append(name);return child if name=='helper_commands' else children[name]
            stack.enter_context(patch.object(module,method,side_effect=call))
        yield calls
for slot in (7,8,9):
    changed=list(a);pairs=list(changed[slot]);pair=list(pairs[0]);pair[1]+=b' ';pairs[0]=tuple(pair);changed[slot]=tuple(pairs);helper_refused=[];parent_kinds=[];real_helper=m.helper_commands.verify;real_typed=m._typed
    def helper(*passed):
        try:return real_helper(*passed)
        except m.helper_commands.HelperCommandRefusal:helper_refused.append(True);raise
    def typed(value,kind,names):parent_kinds.append(kind);return real_typed(value,kind,names)
    with patch.object(m.helper_commands,'verify',side_effect=helper) as actual,patch.object(m,'_typed',side_effect=typed),patch.object(m.admission,'verify_resources',side_effect=RuntimeError('late resource')) as resources,patch.object(m.provider,'verify',side_effect=RuntimeError('late provider')) as provider,patch.object(m.source,'verify_original',side_effect=RuntimeError('late source')) as original:
        refuse('raw group attributed to actual helper '+str(slot),lambda changed=changed:m.verify(*changed));check('actual helper refusal stops later parent gates '+str(slot),actual.call_count==1 and helper_refused==[True] and parent_kinds==[m.inputs.Result,m.helper_resolutions.Result] and resources.call_count==provider.call_count==original.call_count==0)
# Restoration calls delegated inside strict inputs are expected; no later parent restoration Result is reached.
c=children['helper_commands']
for label,parts in (('reversed',tuple(reversed(c.components))),('wrong-name',(('wrong',c.components[0][1]),c.components[1])),('single',c.components[:1]),('triple',c.components+c.components[:1])):
    with wiring(dataclasses.replace(c,components=parts)) as calls:refuse('nested component group '+label,lambda:m.verify(*a));check('nested group stops before restoration '+label,len(calls)==3)
policy=m.inputs.capture_policy;derived=(len(policy.COMMAND_KEYS),2*len(policy.COMMAND_KEYS),len(policy.GROUPS),len(m.inputs.HELPERS));check('composition literals equal trusted policy descriptors',derived==(10,20,2,3) and 4*derived[0]+derived[2]+derived[3]==45)
# Canonical equality intentionally does not distinguish these private forged container types.
parts=list(c.components);name,nested=parts[0];parts[0]=(name,dataclasses.replace(nested,dependency_resolution_paths=list(nested.dependency_resolution_paths)))
with wiring(dataclasses.replace(c,components=tuple(parts))) as calls:
    result=m.verify(*a);check('private tuple/list projection equivalence documented',result.partial_composition and len(calls)==7 and type(dict(dict(result.components)['helper_commands'].components)['inputs'].dependency_resolution_paths) is list)
print(json.dumps(dict(kind='current_helper_preparation_composition_advisory_controls',count=len(checks),checks=checks,source_sha256=hashlib.sha256((B/'reader_preparation.py').read_bytes()).hexdigest(),both_original_producer_variants=True,actual_pure_baselines_called=True,private_tuple_list_canonical_equivalence_observed=True,public_cached_result_or_skip_argument=False,artifact_code_executed=False,actual_FD_qualification=False,native_execution=False,release_accepted=False),sort_keys=True))
