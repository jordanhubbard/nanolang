"""I preserve my finite fixture AST schema across three measured interpreters."""
import ast
import copy
import difflib
import hashlib
import json
from pathlib import Path
import struct
import sys

B=Path(__file__).resolve().parent
SCHEMA={'Add': [], 'And': [], 'Assign': ['targets', 'value', 'type_comment'], 'Attribute': ['value', 'attr', 'ctx'], 'BinOp': ['left', 'op', 'right'], 'BitAnd': [], 'BoolOp': ['op', 'values'], 'Call': ['func', 'args', 'keywords'], 'ClassDef': ['name', 'bases', 'keywords', 'body', 'decorator_list', 'type_params'], 'Compare': ['left', 'ops', 'comparators'], 'Constant': ['value', 'kind'], 'Dict': ['keys', 'values'], 'DictComp': ['key', 'value', 'generators'], 'Div': [], 'Eq': [], 'ExceptHandler': ['type', 'name', 'body'], 'Expr': ['value'], 'For': ['target', 'iter', 'body', 'orelse', 'type_comment'], 'FunctionDef': ['name', 'args', 'body', 'decorator_list', 'returns', 'type_comment', 'type_params'], 'GeneratorExp': ['elt', 'generators'], 'Global': ['names'], 'GtE': [], 'If': ['test', 'body', 'orelse'], 'IfExp': ['test', 'body', 'orelse'], 'Import': ['names', 'is_lazy'], 'ImportFrom': ['module', 'names', 'level', 'is_lazy'], 'In': [], 'Is': [], 'Lambda': ['args', 'body'], 'List': ['elts', 'ctx'], 'ListComp': ['elt', 'generators'], 'Load': [], 'Lt': [], 'LtE': [], 'Module': ['body', 'type_ignores'], 'Mult': [], 'Name': ['id', 'ctx'], 'Not': [], 'NotEq': [], 'NotIn': [], 'Pass': [], 'Raise': ['exc', 'cause'], 'Return': ['value'], 'Set': ['elts'], 'SetComp': ['elt', 'generators'], 'Slice': ['lower', 'upper', 'step'], 'Starred': ['value', 'ctx'], 'Store': [], 'Subscript': ['value', 'slice', 'ctx'], 'Try': ['body', 'handlers', 'orelse', 'finalbody'], 'Tuple': ['elts', 'ctx'], 'USub': [], 'UnaryOp': ['op', 'operand'], 'With': ['items', 'body', 'type_comment'], 'alias': ['name', 'asname'], 'arg': ['arg', 'annotation', 'type_comment'], 'arguments': ['posonlyargs', 'args', 'vararg', 'kwonlyargs', 'kw_defaults', 'kwarg', 'defaults'], 'comprehension': ['target', 'iter', 'ifs', 'is_async'], 'keyword': ['arg', 'value'], 'withitem': ['context_expr', 'optional_vars']}
ANCHORS={'check_legacy_preparation_preservation.py': '209c206d97d9ba75a8f94883f3657789c71d93dea0564b17f4778c3e9528a5d9', 'check_native_controller.py': '92ebb9800e6258bc0d4ece7d27b7b873dbee073d16f5dc903f758114ef047ba8', 'legacy-preparation-before.check_native_controller.py.txt': 'c030246a7f2988ff341c9a150f50753cf30fe7ed2fb44f4fe6caf9799455a06a', 'legacy-preparation-harness-delta.json': '4d56100c7185ae8cf43359c6284162c3340444565c68f39a06afb81f3057a60c', 'legacy-preparation-ast-whitelist.json': 'be408333a52e618840ba0bf62d631ceb3ac5a753f9d24b6af94e3746a18c289d', 'legacy-preparation-current-inputs.json': 'f9ff2e3de770284c373f07245e06e6fcb9ac5b2959236781ed199b8930e77c0f'}

class Refusal(RuntimeError):
    def __init__(self,gate,message):
        self.gate=gate;self.message='I refuse my portable preservation: '+message+'.'
        super().__init__(self.message)

def need(value,gate,message):
    if not value:raise Refusal(gate,message)

def sha(raw):return hashlib.sha256(raw).hexdigest()
def packed(value):return struct.pack('>d',value).hex()

def fields(node):
    name=type(node).__name__
    need(name in SCHEMA,'schema','an unknown AST kind')
    expected=SCHEMA[name];actual=list(node._fields)
    alternatives=[expected]
    if name in ('Import','ImportFrom'):alternatives.append(expected[:-1])
    need(actual in alternatives,'schema','unknown or reordered AST fields')
    permitted=set(expected)|{'lineno','col_offset','end_lineno','end_col_offset'}
    need(set(vars(node))<=permitted,'schema','unknown AST attributes')
    return expected

def value(node,name):
    if name=='is_lazy' and isinstance(node,(ast.Import,ast.ImportFrom)):
        raw=getattr(node,name,0)
        need(type(raw) is int and raw in (0,1),'schema','an invalid lazy-import bit')
        return raw
    need(hasattr(node,name),'schema','a missing AST field')
    return getattr(node,name)

def canonical(item):
    if isinstance(item,ast.AST):return ['node',type(item).__name__,[[name,canonical(value(item,name))]for name in fields(item)]]
    if type(item) is list:return ['list',[canonical(n)for n in item]]
    if item is None:return ['none']
    if item is Ellipsis:return ['ellipsis']
    if type(item) is bool:return ['bool',item]
    if type(item) is int:return ['int',hex(item)]
    if type(item) is str:return ['str',item]
    if type(item) is bytes:return ['bytes',item.hex()]
    if type(item) is float:return ['float64',packed(item)]
    if type(item) is complex:return ['complex128',packed(item.real),packed(item.imag)]
    raise Refusal('schema','an unsupported scalar type')

def dump(item):return json.dumps(canonical(item),ensure_ascii=True,separators=(',',':'))
def digest(item):return sha(dump(item).encode('ascii'))
def key(item):
    if isinstance(item,(ast.FunctionDef,ast.ClassDef)):return (type(item).__name__,item.name)
    if isinstance(item,(ast.Import,ast.ImportFrom)):return dump(item)
    if isinstance(item,ast.Assign):return ('Assign',tuple(dump(n)for n in item.targets))
    if isinstance(item,ast.Expr) and isinstance(item.value,ast.Call):return ('ExprCall',dump(item.value.func))
    if isinstance(item,ast.AST):return type(item).__name__
    return dump(item)

def exact_delta(before,after,path=()):
    if dump(before)==dump(after):return []
    rows=[]
    if isinstance(before,ast.AST) and type(before) is type(after):
        for field in fields(before):rows+=exact_delta(value(before,field),value(after,field),path+(field,))
    elif type(before) is list and type(after) is list:
        matcher=difflib.SequenceMatcher(a=[key(n)for n in before],b=[key(n)for n in after],autojunk=False)
        for op,i,j,k,l in matcher.get_opcodes():
            if op=='equal':
                for old,new in zip(range(i,j),range(k,l)):rows+=exact_delta(before[old],after[new],path+(old,))
            else:rows.append(dict(path=list(path),old_range=[i,j],new_range=[k,l],before=dump(before[i:j]),after=dump(after[k:l])))
    else:rows.append(dict(path=list(path),before=dump(before),after=dump(after)))
    return rows

class Normalize(ast.NodeTransformer):
    def visit_Call(self,node):
        self.generic_visit(node)
        if dump(node.func)==dump(ast.parse('n.build_helpers',mode='eval').body):
            node.keywords=[k for k in node.keywords if not(k.arg is None and dump(k.value)==dump(ast.parse('helper_ledgers()',mode='eval').body))]
        if dump(node.func)==dump(ast.parse('n.owned_command',mode='eval').body):
            node.keywords=[k for k in node.keywords if not(k.arg=='custody' and dump(k.value)==dump(ast.Dict(keys=[],values=[])))]
        return node

def original_calls(tree):
    rows=sorted((n for n in ast.walk(tree)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id in ('check','equal')),key=lambda n:(n.lineno,n.col_offset))
    return [dump(Normalize().visit(copy.deepcopy(n)))for n in rows]

def sites(tree):
    rows=[];names={'n.build_helpers','n.build_held_writer','n.owned_command','n.retain_inputs'}
    for n in sorted((n for n in ast.walk(tree)if isinstance(n,ast.Call)and ast.unparse(n.func)in names),key=lambda n:(n.lineno,n.col_offset)):
        rows.append(dict(line=n.lineno,function=ast.unparse(n.func),call=dump(n),keywords=[dict(name=k.arg,value=dump(k.value))for k in n.keywords]))
    return rows

def source_seal(before,after,delta):
    for raw,label,filename in ((before,'before','legacy-preparation-before.check_native_controller.py.txt'),(after,'after','check_native_controller.py')):
        need(raw.decode()==delta[label] and sha(raw)==delta[label+'_sha256']==ANCHORS[filename],'source_seal','changed '+label+' source bytes or digest')

def delta_gate(before,after,white):need(exact_delta(before,after)==white['exact_ast_edits'],'exact_delta','an unmatched full-AST difference')
def calls_gate(before,after):need(original_calls(before)==original_calls(after) and len(original_calls(before))==83,'original_calls','changed original calls')
def definitions_gate(before,after):
    for name in ('check','equal','tool_fixture'):
        old=next((n for n in before.body if isinstance(n,ast.FunctionDef)and n.name==name),None)
        new=next((n for n in after.body if isinstance(n,ast.FunctionDef)and n.name==name),None)
        need(old is not None and new is not None and dump(old)==dump(new),'original_definitions','changed '+name+' definition')
def sites_gate(tree,white):need(sites(tree)==white['current_api_sites'] and len(sites(tree))==9,'api_sites','changed current API sites')
def ledger_gate(white):need(white['eight_ledger_names']==['resolution_values','resolution_storage','command_values','command_storage','command_attempts','resource_values','resource_storage','resource_attempts'],'ledger_names','changed ledger names')

def verify(before,after,delta,white):
    source_seal(before,after,delta);old,new=ast.parse(before),ast.parse(after)
    delta_gate(old,new,white);calls_gate(old,new);definitions_gate(old,new);sites_gate(new,white);ledger_gate(white)
    need(dump(old)==white['canonical_before'] and dump(new)==white['canonical_after'],'exact_delta','changed full canonical source trees')
    return old,new

def data_digest(value):return sha(json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode('ascii'))
def observations(old,new):return dict(before=digest(old),after=digest(new),edits=data_digest(exact_delta(old,new)),sites=data_digest([{k:v for k,v in row.items()if k!='line'}for row in sites(new)]),calls=data_digest(original_calls(new)))

def main():
    for name,wanted in ANCHORS.items():need(sha((B/name).read_bytes())==wanted,'source_seal','changed historical anchor '+name)
    delta=json.loads((B/'legacy-preparation-harness-delta.json').read_bytes());white=json.loads((B/'portable-preservation-whitelist.json').read_bytes())
    need(white['historical_anchors']==ANCHORS and white['schema']==SCHEMA,'source_seal','changed bridge anchors or schema')
    before=(B/'legacy-preparation-before.check_native_controller.py.txt').read_bytes();after=(B/'check_native_controller.py').read_bytes()
    old,new=verify(before,after,delta,white);base=observations(old,new)
    # Check pure unparse reconstruction before any weakened-source control.
    roundtrip=ast.parse(ast.unparse(new));round_observations=observations(old,roundtrip)
    need(base==round_observations,'roundtrip','changed unmodified round-trip structure')
    delta_gate(old,roundtrip,white);calls_gate(old,roundtrip);definitions_gate(old,roundtrip)
    # Source positions are deliberately excluded from AST equivalence. API lines
    # are separately byte-sealed and checked on the original tree, never unparse.
    controls=[]
    def refuses(label,gate,message,fn):
        expected='I refuse my portable preservation: '+message+'.'
        try:fn()
        except Refusal as error:
            need(error.gate==gate and str(error)==expected,'control','wrong cause for '+label)
            controls.append(dict(name=label,expected_gate=gate,observed_gate=error.gate,message=str(error)))
        else:raise Refusal('control','an accepted invalid '+label)
    refuses('changed raw bytes','source_seal','changed after source bytes or digest',lambda:source_seal(before,after+b'\n',delta))
    wrong_digest=copy.deepcopy(delta);wrong_digest['after_sha256']='0'*64
    refuses('changed source digest','source_seal','changed after source bytes or digest',lambda:source_seal(before,after,wrong_digest))
    for label in ('predicate','expected literal','removed else raise','responder body'):
        changed=copy.deepcopy(new)
        if label=='predicate':next(n for n in changed.body if isinstance(n,ast.FunctionDef)and n.name=='equal').body[0].test.ops=[ast.Eq()]
        elif label=='expected literal':next(n for n in ast.walk(changed)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='equal').args[-1]=ast.Constant('weakened expected value')
        elif label=='removed else raise':next(n for n in ast.walk(changed)if isinstance(n,ast.Try)and any(isinstance(x,ast.Raise)for x in n.orelse)).orelse=[]
        else:next(n for n in ast.walk(changed)if isinstance(n,ast.FunctionDef)and n.name=='compiler_data').body.append(ast.Expr(ast.Constant('altered original responder')))
        parsed=ast.parse(ast.unparse(ast.fix_missing_locations(changed)))
        refuses(label,'exact_delta','an unmatched full-AST difference',lambda:delta_gate(old,parsed,white))
    added=copy.deepcopy(new);next(n for n in added.body if isinstance(n,ast.FunctionDef)and n.name=='current_command').body.append(ast.Pass())
    refuses('added helper body','exact_delta','an unmatched full-AST difference',lambda:delta_gate(old,added,white))
    changed=copy.deepcopy(new);next(n for n in ast.walk(changed)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='check').args[0]=ast.Constant('changed original name')
    refuses('original calls only','original_calls','changed original calls',lambda:calls_gate(old,changed))
    changed=copy.deepcopy(new);next(n for n in changed.body if isinstance(n,ast.FunctionDef)and n.name=='check').body.append(ast.Pass())
    refuses('definition only','original_definitions','changed check definition',lambda:definitions_gate(old,changed))
    altered=copy.deepcopy(white);altered['current_api_sites'][0]['line']+=1
    refuses('API site only','api_sites','changed current API sites',lambda:sites_gate(new,altered))
    altered=copy.deepcopy(white);altered['eight_ledger_names'][0]='foreign'
    refuses('ledger list only','ledger_names','changed ledger names',lambda:ledger_gate(altered))
    class Unknown(ast.AST):_fields=()
    refuses('unknown kind','schema','an unknown AST kind',lambda:dump(Unknown()))
    bad=ast.Name(id='x',ctx=ast.Load());bad.extra=1
    refuses('unknown field','schema','unknown AST attributes',lambda:dump(bad))
    altered_fields=ast.Name(id='x',ctx=ast.Load());altered_fields._fields=('id','ctx','extra');altered_fields.extra=1
    refuses('unknown field schema','schema','unknown or reordered AST fields',lambda:dump(altered_fields))
    lazy=ast.parse('import x').body[0];base_lazy=dump(lazy);lazy.is_lazy=1
    need(dump(lazy)!=base_lazy,'scalar','a lost lazy-import bit')
    lazy.is_lazy=True
    refuses('bool lazy bit','schema','an invalid lazy-import bit',lambda:dump(lazy))
    # Typed values include signed/payload-distinct NaNs; no Python == quotient.
    floats=[struct.unpack('>d',bytes.fromhex(n))[0]for n in ('0000000000000000','8000000000000000','7ff0000000000000','fff0000000000000','7ff8000000000001','7ff8000000000002','fff8000000000001')]
    scalars=[None,[],True,1,b'x','x',1.0,1<<20000,'\ud800',Ellipsis,complex(1,-0.0),complex(1,0.0),*floats]
    encodings=[dump(n)for n in scalars]
    need(len(encodings)==len(set(encodings)),'scalar','merged typed scalar controls')
    a=ast.Constant(value='x',kind=None);z=ast.Constant(value='x',kind='u')
    need(dump(a)!=dump(z),'scalar','a lost Constant.kind')
    need(exact_delta(ast.parse('enabled = True'),ast.parse('enabled = 1'))!=[],'scalar','a bool/int delta collapse')
    # Every encountered scalar encoding is checked against its exact type/bit key.
    encountered={}
    def visit(item):
        if isinstance(item,ast.AST):
            for f in fields(item):visit(value(item,f))
        elif type(item) is list:
            for n in item:visit(n)
        else:
            encoded=dump(item);identity=(type(item).__name__,packed(item)if type(item)is float else repr(item))
            need(encoded not in encountered or encountered[encoded]==identity,'scalar','merged encountered scalar values');encountered[encoded]=identity
    visit(old);visit(new)
    print(json.dumps(dict(kind='portable_preparation_ast_preservation',runtime=dict(version='.'.join(map(str,sys.version_info[:3])),optimized=sys.flags.optimize,isolated=sys.flags.isolated),
        observations=base,roundtrip=round_observations,original_calls=83,exact_edits=len(white['exact_ast_edits']),api_sites=9,controls=controls,
        scalar_controls=len(scalars),encountered_scalar_encodings=len(encountered),lazy_bit_preserved=True,constant_kind_preserved=True,bool_int_delta_preserved=True,
        historical_anchors=ANCHORS,actual_target_imports=False,actual_native=False,whole_main_approved=False,release_accepted=False),sort_keys=True,indent=2))

if __name__=='__main__':main()
