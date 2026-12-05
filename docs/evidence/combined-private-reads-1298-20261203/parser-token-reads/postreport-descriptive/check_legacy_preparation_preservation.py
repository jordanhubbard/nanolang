"""I enforce exact full-AST edits and retain every original assertion."""
import ast
import copy
import difflib
import hashlib
import json
from pathlib import Path

B=Path(__file__).resolve().parent

def require(value,message):
    if not value:raise RuntimeError('I refuse my harness preservation: '+message)

def dump(node):return ast.dump(node,include_attributes=False)
def render(value):
    if isinstance(value,ast.AST):return dump(value)
    if isinstance(value,list):return [render(n) for n in value]
    return value

def key(value):
    if isinstance(value,(ast.FunctionDef,ast.ClassDef)):return (type(value).__name__,value.name)
    if isinstance(value,(ast.Import,ast.ImportFrom)):return dump(value)
    if isinstance(value,ast.Assign):return ('Assign',tuple(dump(n) for n in value.targets))
    if isinstance(value,ast.Expr) and isinstance(value.value,ast.Call):return ('ExprCall',dump(value.value.func))
    if isinstance(value,ast.AST):return type(value).__name__
    return repr(value)

def exact_delta(before,after,path=()):
    if render(before)==render(after):return []
    rows=[]
    if isinstance(before,ast.AST) and type(before) is type(after):
        for field in before._fields:rows+=exact_delta(getattr(before,field),getattr(after,field),path+(field,))
    elif isinstance(before,list) and isinstance(after,list):
        matcher=difflib.SequenceMatcher(a=[key(n) for n in before],b=[key(n) for n in after],autojunk=False)
        for op,i,j,k,l in matcher.get_opcodes():
            if op=='equal':
                for old,new in zip(range(i,j),range(k,l)):rows+=exact_delta(before[old],after[new],path+(old,))
            else:rows.append(dict(path=list(path),old_range=[i,j],new_range=[k,l],before=render(before[i:j]),after=render(after[k:l])))
    else:rows.append(dict(path=list(path),before=render(before),after=render(after)))
    return rows

class Normalize(ast.NodeTransformer):
    def visit_Call(self,node):
        self.generic_visit(node)
        if dump(node.func)==dump(ast.parse('n.build_helpers',mode='eval').body):
            node.keywords=[k for k in node.keywords if not (k.arg is None and dump(k.value)==dump(ast.parse('helper_ledgers()',mode='eval').body))]
        if dump(node.func)==dump(ast.parse('n.owned_command',mode='eval').body):
            node.keywords=[k for k in node.keywords if not (k.arg=='custody' and dump(k.value)==dump(ast.Dict(keys=[],values=[])))]
        return node

def original_calls(tree):
    rows=sorted((n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('check','equal')),key=lambda n:(n.lineno,n.col_offset))
    return [dump(Normalize().visit(copy.deepcopy(n))) for n in rows]

def verify(before,after,whitelist):
    a,b=ast.parse(before),ast.parse(after)
    require(exact_delta(a,b)==whitelist,'an unmatched full-AST difference')
    require(original_calls(a)==original_calls(b),'changed original check/equal argument, predicate, order or literal')
    for name in ('check','equal','tool_fixture'):
        require(dump(next(n for n in a.body if isinstance(n,ast.FunctionDef) and n.name==name))==dump(next(n for n in b.body if isinstance(n,ast.FunctionDef) and n.name==name)),'changed original '+name+' definition')
    return len(original_calls(a))

def sites(tree):
    rows=[]
    names={'n.build_helpers','n.build_held_writer','n.owned_command','n.retain_inputs'}
    for n in sorted((n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func) in names),key=lambda n:(n.lineno,n.col_offset)):
        rows.append(dict(line=n.lineno,function=ast.unparse(n.func),call=dump(n),keywords=[dict(name=k.arg,value=dump(k.value)) for k in n.keywords]))
    return rows

def main():
    delta=json.loads((B/'legacy-preparation-harness-delta.json').read_bytes());white=json.loads((B/'legacy-preparation-ast-whitelist.json').read_bytes())
    before=(B/delta['before_archive']).read_bytes();after=(B/delta['file']).read_bytes()
    for raw,name in ((before,'before'),(after,'after')):
        require(raw.decode()==delta[name] and hashlib.sha256(raw).hexdigest()==delta[name+'_sha256'],'changed sealed '+name+' delta')
    count=verify(before,after,white['exact_ast_edits']);tree=ast.parse(after)
    require(sites(tree)==white['current_api_sites'],'changed current API sites')
    require(white['eight_ledger_names']==['resolution_values','resolution_storage','command_values','command_storage','command_attempts','resource_values','resource_storage','resource_attempts'],'changed ledger contract')
    controls=[]
    for label in ('predicate','expected literal','removed else raise','responder body'):
        changed=copy.deepcopy(tree)
        if label=='predicate':
            fn=next(n for n in changed.body if isinstance(n,ast.FunctionDef) and n.name=='equal');fn.body[0].test.ops=[ast.Eq()]
        elif label=='expected literal':
            call=next(n for n in ast.walk(changed) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='equal');call.args[-1]=ast.Constant('weakened expected value')
        elif label=='removed else raise':
            guard=next(n for n in ast.walk(changed) if isinstance(n,ast.Try) and any(isinstance(x,ast.Raise) for x in n.orelse));guard.orelse=[]
        else:
            fn=next(n for n in ast.walk(changed) if isinstance(n,ast.FunctionDef) and n.name=='compiler_data');fn.body.append(ast.Expr(ast.Constant('altered original responder')))
        try:verify(before,ast.unparse(ast.fix_missing_locations(changed)),white['exact_ast_edits'])
        except RuntimeError:controls.append(label)
        else:raise RuntimeError('I accepted my changed '+label+'.')
    print(json.dumps(dict(kind='original_preparation_assertion_preservation',call_count=count,full_ast_exact_edits=len(white['exact_ast_edits']),current_api_sites=len(white['current_api_sites']),negative_controls_refused=controls,
        before_sha256=delta['before_sha256'],after_sha256=delta['after_sha256'],exact_delta_sealed=True),indent=2))

if __name__=='__main__':main()
