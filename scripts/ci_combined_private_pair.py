"""I retain my frozen matched-factory protocol while selecting all three gates."""
import ast
import hashlib
import json
from pathlib import Path
import struct
import sys
import types

PRODUCT='6da08eace402a19ebac72a3ea5d5fe3260b1d6a4'
FROZEN_SHA256='292b49bbf177c042f6476588db149802c205b6862fa739ca34663a912a1965a6'
GUARD_SHA256='889be5cbbe7fcbdfd05a40dac7076f6f88413f5c253c3f5e205d41972391259b'
DATA_READER_SHA256='3ad9a4ae81dac29ce2898ce304108fbb871e9d6b5e7aac1e98249aaaaeff8f3a'
CHANGES=[
    ('I measure my actual C-seed factory with and without private Value copying.',
     'I measure my actual C-seed factory with all three combined gates enabled or disabled.'),
    ("PRODUCT = '08e38a2a83a6981ababd0f587c5d19676a07e0c6'", "PRODUCT = '"+PRODUCT+"'"),
    ("'.test_output/private-pair-disabled'", "'.test_output/combined-pair-disabled'"),
    ("'.test_output/private-value-pair'", "'.test_output/combined-private-pair'"),
    ("disabled.write_text('override CFLAGS += -DNANO_DISABLE_PRIVATE_VALUE_COPY\\n')",
     "disabled.write_text('override CFLAGS += -DNANO_DISABLE_PRIVATE_VALUE_COPY -DNANO_DISABLE_ARRAY_OPERATION_FILTER -DNANO_DISABLE_PREBOUND_RECORD_READ\\n')"),
]
PRE_SAMPLE="""        state['failing_label'] = 'production-gates'
        save()
        verify_combined_gate_objects(sources, out, image)
        state['failing_label'] = None
        save()
"""
MARKER='        for index, role in enumerate(ORDER):\n'
sha=lambda body:hashlib.sha256(body).hexdigest()

def prepared_source(original):
    assert sha(original.encode())==FROZEN_SHA256
    source=original
    for before,after in CHANGES:
        assert source.count(before)==1,before
        source=source.replace(before,after)
    assert source.count(MARKER)==1 and PRE_SAMPLE not in source
    source=source.replace(MARKER,PRE_SAMPLE+MARKER)
    restored=source.replace(PRE_SAMPLE,'')
    for before,after in reversed(CHANGES):
        assert restored.count(after)==1,after
        restored=restored.replace(after,before)
    assert restored==original
    tree=ast.parse(original);selected=ast.parse(source)
    count=lambda t:sum(isinstance(n,ast.Assert) for n in ast.walk(t))
    assert count(tree)==count(selected)
    orders=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ORDER' for t in n.targets)]
    assert len(orders)==1 and ast.literal_eval(orders[0].value)==['enabled','disabled','disabled','enabled','enabled','disabled']
    return source,dict(frozen_sha256=FROZEN_SHA256,applied_sha256=sha(source.encode()),
        original_assertions=count(tree),applied_assertions=count(selected),exact_original_restored=True,
        only_addition_before_original_order=PRE_SAMPLE,selector_changes=CHANGES,
        original_factory_seconds=300,original_shadow_seconds=10,factory_samples_per_role=3,
        native_execution_by_preparation=False,measured_benefit_accepted=False)

def verify_combined_gate_objects(sources,out,image):
    """I compare ordinary code before the unchanged first factory invocation."""
    import ci_selfhosted_compound_audit as guard
    expected=Path(__file__).with_name('ci_selfhosted_compound_audit.py')
    assert Path(guard.__file__).resolve()==expected.resolve() and sha(expected.read_bytes())==GUARD_SHA256
    source=(sources['enabled']/'scripts/ci_combined_private_reads.py').read_bytes()
    assert sha(source)==DATA_READER_SHA256
    tree=ast.parse(source.decode())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='executable_code']
    assert len(functions)==1
    namespace={'guard':guard,'struct':struct}
    exec(compile(ast.Module(body=functions,type_ignores=[]),'pinned-native-data-reader','exec'),namespace)
    codes={};record=dict(data_parser_sha256=DATA_READER_SHA256,native_parser_kind='pinned reviewed-Git data replay',
        object_kind='ordinary production objects, no counters',objects={},all_three_code_gates_differ=False,
        factory_invocations_by_this_check=0)
    for role,root in sources.items():
        codes[role]={};record['objects'][role]={}
        for unit in ['env','builtins_registry','eval']:
            name='obj/'+unit+'.o';retained=out/'images'/role/(unit+'.o')
            digest=image(root,name,retained)
            raw=(root/name).read_bytes();code=namespace['executable_code'](raw,True)
            assert sha(raw)==digest
            (out/(role+'-'+unit+'.code')).write_bytes(code)
            codes[role][unit]=code
            record['objects'][role][unit]=dict(object_sha256=digest,code_sha256=sha(code),retained=str(retained.relative_to(out)))
    (out/'combined-production-gates.json').write_text(json.dumps(record,indent=2)+'\n')
    assert set(codes)=={'enabled','disabled'}
    assert all(codes['enabled'][unit]!=codes['disabled'][unit] for unit in ['env','builtins_registry','eval'])
    record['all_three_code_gates_differ']=True
    (out/'combined-production-gates.json').write_text(json.dumps(record,indent=2)+'\n')

def main():
    directory=Path(__file__).resolve().parent
    guard=directory/'ci_selfhosted_compound_audit.py'
    frozen=directory/'frozen-private-value-pair.py'
    assert guard.is_file() and not guard.is_symlink() and sha(guard.read_bytes())==GUARD_SHA256
    assert frozen.is_file() and not frozen.is_symlink()
    source,controls=prepared_source(frozen.read_text())
    out=Path.cwd()/'.test_output/combined-private-pair';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists()
    (out/'protocol-selection.json').write_text(json.dumps(controls,indent=2)+'\n')
    (out/'applied-pair-controller.py').write_text(source)
    scope={'__name__':'__main__','__file__':str(frozen),'verify_combined_gate_objects':verify_combined_gate_objects}
    exec(compile(source,str(frozen),'exec'),scope)

if __name__=='__main__':main()
