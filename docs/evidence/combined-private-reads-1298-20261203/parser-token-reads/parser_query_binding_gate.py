"""I independently derive my bounded parser-call sites and typed bindings as data."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,re,subprocess
@dataclass(frozen=True)
class Token:
    value:str
    start:int
    end:int
    kind:str

PATTERN=re.compile(r'(?P<space>\s+)|(?P<line>\#[^\n]*|//[^\n]*)|(?P<block>/\*[\s\S]*?\*/)|(?P<fstring>f")|(?P<char>\'(?:\\[^\n]|[^\'\\\n])\')|(?P<string>"(?:\\[\s\S]|[^"\\])*")|(?P<id>[A-Za-z_][A-Za-z_0-9]*)|(?P<number>[0-9]+(?:\.[0-9]+)?)|(?P<symbol>[^\s])')
PROTECTED={'parser_current','parser_is_at_end','parser_token_read_current','parser_token_read_at_end'}
WRAPPERS={'parser_current','parser_is_at_end'}

def lex(source):
    tokens=[];position=0
    for match in PATTERN.finditer(source):
        assert match.start()==position,('I refuse a lexical gap.',position)
        position=match.end();kind=match.lastgroup;value=match.group()
        if kind in ['space','line','block']:continue
        assert kind!='fstring','I refuse unsupported f-string interpolation before rewriting.'
        assert not(kind=='symbol' and value in ['"',"'"]),'I refuse an unclosed or unsupported literal.'
        assert not(kind=='symbol' and value=='/' and source.startswith('/*',match.start())),'I refuse an unclosed block comment.'
        tokens.append(Token(value,match.start(),match.end(),kind))
    assert position==len(source)
    return tokens

def structure(tokens):
    stack=[];braces=[];pairs={};scopes=[]
    for i,token in enumerate(tokens):
        scopes.append(tuple(braces));v=token.value
        if token.kind!='symbol':continue
        if v in ['(','[','{']:
            stack.append(i)
            if v=='{':braces.append(i)
        elif v in [')',']','}']:
            assert stack and tokens[stack[-1]].value=={')':'(',']':'[','}':'{'}[v],('I refuse unbalanced tokens.',i)
            start=stack.pop();pairs[start]=i;pairs[i]=start
            if v=='}':assert braces.pop()==start
    assert not stack
    return pairs,scopes

def declarations(tokens,pairs,scopes):
    functions=[];shadows=[];types=set();aliases=set();imports=[];globals_=[];exported=[];imported_names=[]
    nonbrace_depth=0
    for i,t in enumerate(tokens):
        if t.kind=='symbol' and t.value in ['(','[']:nonbrace_depth+=1
        elif t.kind=='symbol' and t.value in [')',']']:nonbrace_depth-=1
        assert nonbrace_depth>=0
        if scopes[i] or nonbrace_depth:continue
        v=t.value
        if v in ['import','from'] and i+1<len(tokens) and tokens[i+1].kind=='string':
            literal=tokens[i+1].value;assert '\\' not in literal
            imports.append(literal[1:-1])
            if v=='import' and i+3<len(tokens) and tokens[i+2].value=='as':assert tokens[i+3].kind=='id';aliases.add(tokens[i+3].value)
        if v=='import' and i+1<len(tokens) and tokens[i+1].kind!='string':
            assert i>=2 and tokens[i-2].value=='from' and tokens[i-1].kind=='string','I refuse an unsupported import declaration.'
            j=i+1
            while j<len(tokens) and tokens[j].value not in ['pub','pure','fn','extern','struct','enum','union','let','import','from','shadow']:
                if tokens[j].kind=='id' and tokens[j].value!='as':imported_names.append(tokens[j].value)
                if tokens[j].value=='as':assert j+1<len(tokens) and tokens[j+1].kind=='id';aliases.add(tokens[j+1].value)
                j+=1
        if v in ['struct','enum','union']:
            assert tokens[i+1].kind=='id';types.add(tokens[i+1].value)
            if i and tokens[i-1].value=='pub':exported.append((v,tokens[i+1].value))
        if v=='let':
            name=i+1+(tokens[i+1].value=='mut');assert tokens[name].kind=='id';globals_.append(tokens[name].value)
        if v=='fn' and i+2<len(tokens) and tokens[i+1].kind=='id':
            assert tokens[i+2].value=='(',('I refuse a generic/unsupported function header.',tokens[i+1].value)
            close=pairs[i+2];body=next(j for j in range(close+1,len(tokens)) if tokens[j].value=='{');end=pairs[body]
            public=i>0 and tokens[i-1].value=='pub';functions.append(dict(name=tokens[i+1].value,header=i,params=i+2,params_end=close,body=body,end=end,public=public))
            if public:exported.append(('fn',tokens[i+1].value))
        if v=='shadow':
            assert tokens[i+1].kind=='id' and tokens[i+2].value=='{';body=i+2;end=pairs[body];shadows.append(dict(name=tokens[i+1].value,start=t.start,end=tokens[end].end))
    return dict(functions=functions,shadows=shadows,types=types,aliases=aliases,imports=imports,globals=globals_,exported=exported,imported_names=imported_names)

def expression_end(tokens,start,pairs):
    token=tokens[start];v=token.value
    if v in ['(','[','{']:end=pairs[start]+1
    elif token.kind in ['id','number','string','char']:
        assert v not in ['if','match','unsafe','fn','for','while'],'I refuse an unsupported initializer.'
        end=start+1
        if end<len(tokens) and tokens[end].value=='{':end=pairs[end]+1
    else:raise AssertionError('I refuse an unsupported initializer prefix: '+v)
    while end+1<len(tokens) and tokens[end].value=='.' and tokens[end+1].kind=='id':end+=2
    assert end>=len(tokens) or tokens[end].value not in ['?','<'],'I refuse an unsupported initializer suffix.'
    return end

def analyze(source,foreign_types=(),foreign_aliases=(),foreign_names=()):
    tokens=lex(source);pairs,scopes=structure(tokens);decl=declarations(tokens,pairs,scopes)
    assert not(PROTECTED & (decl['types']|decl['aliases']|set(decl['globals'])|set(decl['imported_names'])|set(foreign_names))), 'I refuse a conflicting top-level/imported binding.'
    assert all(sum(f['name']==name for f in decl['functions'])==1 for name in PROTECTED),'I require the four existing wrapper/helper declarations once.'
    type_names=decl['types']|set(foreign_types);alias_names=decl['aliases']|set(foreign_aliases)
    sites=[];residual=[]
    for i,t in enumerate(tokens):
        if t.value!='(' or i+1>=len(tokens) or tokens[i+1].value not in WRAPPERS:continue
        end=pairs[i];span=(t.start,tokens[end].end);callee=tokens[i+1].value
        shadow=next((s for s in decl['shadows'] if s['start']<=span[0]<s['end']),None)
        function=next((f for f in decl['functions'] if f['body']<i<f['end']),None)
        reason=None
        if shadow:reason='shadow'
        elif not function:reason='outside-function'
        elif end!=i+3 or tokens[i+2].kind!='id':reason='dotted' if i+3<end and tokens[i+3].value=='.' else 'nested-or-other'
        elif '\n' in source[span[0]:span[1]] or '\r' in source[span[0]:span[1]]:reason='multiline'
        elif not re.fullmatch(r'\((?:parser_current|parser_is_at_end)[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*\)',source[span[0]:span[1]]):reason='other-whitespace'
        if reason:residual.append(dict(start=span[0],end=span[1],callee=callee,reason=reason));continue
        operand=tokens[i+2].value
        assert operand not in type_names|alias_names,('I refuse enum/struct/union/import-alias ambiguity.',operand)
        sites.append(dict(start=span[0],end=span[1],function=function['name'],function_body=function['body'],token_index=i,callee=callee,parser_variable=operand))
    for function in decl['functions']:
        selected=[s for s in sites if s['function']==function['name']]
        if not selected:continue
        operands={s['parser_variable'] for s in selected};bindings=[]
        # I inspect only actual outer parameters, not parameter names inside function types.
        nesting=0
        for i in range(function['params'],function['params_end']+1):
            v=tokens[i].value
            if v=='(':nesting+=1
            elif v==')':nesting-=1
            if nesting==1 and tokens[i].kind=='id' and i+1<len(tokens) and tokens[i+1].value==':':
                name=tokens[i].value;assert name not in PROTECTED,'I refuse a shadowing parameter.'
                if name in operands:
                    assert tokens[i+2].value=='Parser' and tokens[i+3].value in [',',')'],('I require an exact Parser parameter.',name)
                    bindings.append(dict(name=name,type='Parser',kind='parameter',declaration=tokens[i].start,active_from=tokens[function['body']].end,scope=(function['body'],)))
        for i in range(function['body']+1,function['end']):
            v=tokens[i].value
            assert not (tokens[i].kind=='id' and (v=='match' or (v=='fn' and tokens[i+1].value=='('))), 'I refuse match-pattern or anonymous-function bindings in selected bodies.'
            if v in ['for','fn','struct','enum','union'] and i+1<len(tokens) and tokens[i+1].kind=='id':
                name=tokens[i+1].value
                assert name not in PROTECTED,'I refuse a shadowing loop/local declaration.'
                assert name not in operands,'I refuse a loop/local-type/function operand binding in this bounded rewrite.'
            if v!='let':continue
            n=i+1+(tokens[i+1].value=='mut');assert tokens[n].kind=='id';name=tokens[n].value
            assert name not in PROTECTED,'I refuse a shadowing local binding.'
            if name not in operands:continue
            assert [t.value for t in tokens[n+1:n+4]]==[':','Parser','='],('I require every same-name local annotation to be exactly Parser.',function['name'],name)
            end=expression_end(tokens,n+4,pairs)
            bindings.append(dict(name=name,type='Parser',kind='let-mut' if n==i+2 else 'let',declaration=tokens[n].start,active_from=tokens[end-1].end,scope=scopes[n]))
        for site in selected:
            candidates=[b for b in bindings if b['name']==site['parser_variable'] and b['active_from']<=site['start'] and scopes[site['token_index']][:len(b['scope'])]==b['scope']]
            assert candidates,('I refuse a missing active Parser binding.',function['name'],site['parser_variable'],source.count('\n',0,site['start'])+1)
            chosen=max(candidates,key=lambda b:(len(b['scope']),b['active_from']))
            site['binding']=dict(chosen,scope=list(chosen['scope']),source_line=source.count('\n',0,chosen['declaration'])+1)
    # Top-level definitions and all imported/type names are recorded without changing source.
    return dict(tokens=len(tokens),functions=decl['functions'],shadows=decl['shadows'],types=sorted(decl['types']),aliases=sorted(decl['aliases']),exported=decl['exported'],sites=sites,residual=residual)

def imported_scope(repo,product,root_source):
    root_tokens=lex(root_source);pairs,scopes=structure(root_tokens);root=declarations(root_tokens,pairs,scopes);pending=list(root['imports']);seen={};types=set();aliases=set();names=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        candidates=[path for path in [name,'modules/'+name] if subprocess.run(['git','cat-file','-e',product+':'+path],cwd=repo,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0]
        assert len(candidates)==1,('I require one repository/module import path.',name,candidates)
        path=candidates[0]
        raw=subprocess.check_output(['git','show',product+':'+path],cwd=repo);text=raw.decode();t=lex(text);p,s=structure(t);d=declarations(t,p,s)
        seen[name]=hashlib.sha256(raw).hexdigest();types.update(d['types']);aliases.update(d['aliases']);names.update(d['globals']);names.update(d['imported_names']);names.update(f['name'] for f in d['functions']);names.update(d['types']);names.update(d['aliases']);pending.extend(d['imports'])
    return dict(files=seen,types=sorted(types),aliases=sorted(aliases),names=sorted(names))

if __name__=='__main__':
    repo=Path('/home/jkh/.worktrees/nanolang/parser-token-read-1298-20261204');product='0f6dd5c800aae08255eb2723ff558d79ebb0ed82';source=subprocess.check_output(['git','show',product+':src_nano/parser.nano'],cwd=repo).decode();assert hashlib.sha256(source.encode()).hexdigest()=='da61fa4621151d673f81a81c5b57d99a5a4c9a19dc91ba5a95a62d14c1cd4064'
    imports=imported_scope(repo,product,source);result=analyze(source,imports['types'],imports['aliases'],imports['names']);survey_path=Path(__file__).resolve().parent/'parser-query-caller-survey.json';survey_raw=survey_path.read_bytes();assert hashlib.sha256(survey_raw).hexdigest()=='02d2303e1a381b9d6f1209e43a4161c6d8dda8ff4bc29eac94cfeeb3cb4557fc';survey=json.loads(survey_raw)
    assert [(s['start'],s['end'],s['callee'],s['parser_variable'],s['function']) for s in result['sites']]==[(s['start'],s['end'],s['callee'],s['parser_variable'],s['function']) for s in survey['sites']]
    assert len(result['functions'])==len(result['shadows'])==279 and len(result['sites'])==357
    report=dict(source_product=product,source_sha256=hashlib.sha256(source.encode()).hexdigest(),independent_token_lexer_agrees_with_first_mask_scanner=True,sites=357,functions=len({s['function'] for s in result['sites']}),all_operands_active_exact_Parser_bindings=True,all_for_loop_and_local_type_operand_collisions_refused=True,wrapper_helper_shadowing_bindings_refused=True,enum_struct_union_import_alias_operand_ambiguity_refused=True,offset_unit='Unicode code points; UTF8 byte SHA/recovery remains required',data_token_count=result['tokens'],declarations_and_exports=result['exported'],import_scope=imports,residual_counts={reason:sum(s['reason']==reason for s in result['residual']) for reason in sorted({s['reason'] for s in result['residual']})},residual=result['residual'],binding_sites=result['sites'],source_modified=False,native_execution=False)
    (Path(__file__).resolve().parent/'parser-query-binding-proof.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['binding_sites','residual','import_scope','declarations_and_exports']}))
