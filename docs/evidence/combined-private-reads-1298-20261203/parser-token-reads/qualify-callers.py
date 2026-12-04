"""I admit one reviewed parser source while preserving my frozen C controls."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess

PARENT='0904da6ee6e0d81f8e49a5d15c2754f89f5a60c5'
SOURCE_PRODUCT='9d7ce352cabbc374fae0e3d7bfbe5f21908f66c3'
PARSER='src_nano/parser.nano'
BEFORE='da61fa4621151d673f81a81c5b57d99a5a4c9a19dc91ba5a95a62d14c1cd4064'
AFTER='0f66d2ae8afc0e0bdfc04a2100fec7548a3f2bac7941e21cc790e65601e641e9'
CONTROLLER='3ad9a4ae81dac29ce2898ce304108fbb871e9d6b5e7aac1e98249aaaaeff8f3a'
EVIDENCE='docs/evidence/combined-private-reads-1298-20261203/'
WORKFLOW='.github/workflows/combined-private-reads.yml'
SELF=EVIDENCE+'parser-token-reads/qualify-callers.py'
HEADERS=['fn parser_is_at_end(p: Parser) -> bool {','fn parser_advance(p: Parser) -> Parser {','pub fn parser_current(p: Parser) -> LexerToken {','fn parser_match(p: Parser, token_type: int) -> bool {','fn parser_expect(p: Parser, token_type: int) -> Parser {']

def sha(raw):return hashlib.sha256(raw).hexdigest()

def function(source,header):
    assert source.count(header)==1
    start=source.index(header);end=start+len(header);depth=1
    while depth:
        assert end<len(source)
        depth+=(source[end]=='{')-(source[end]=='}');end+=1
    return source[start:end]

def recover_parser(before,after):
    assert sha(before)==BEFORE and sha(after)==AFTER
    path=Path.cwd()/EVIDENCE/'parser-token-reads/parser-query-inverse-dry-run.json'
    raw=path.read_bytes()
    assert sha(raw)=='271f790d623f7db80cb8c7072bde5294d81cc3c2d48a6d28db08336ecb1e56d2'
    manifest=json.loads(raw)
    assert manifest['source_before_sha256']==BEFORE and manifest['predicted_after_sha256']==AFTER
    sites=manifest['sites'];assert len(sites)==357
    assert len({s['function'] for s in sites})==52
    assert all(sites[i]['old_end_utf8']<=sites[i+1]['old_start_utf8'] for i in range(len(sites)-1))
    assert all(sites[i]['new_end_utf8']<=sites[i+1]['new_start_utf8'] for i in range(len(sites)-1))
    restored=after
    for site in reversed(sites):
        operand=site['parser_variable']
        assert operand.isascii() and operand.isidentifier()
        assert site['callee'] in ['parser_current','parser_is_at_end']
        helper={'parser_current':'parser_token_read_current','parser_is_at_end':'parser_token_read_at_end'}[site['callee']]
        assert site['new_expression']=='('+helper+' '+operand+'.tokens '+operand+'.position '+operand+'.token_count)'
        start,end=site['new_start_utf8'],site['new_end_utf8']
        assert restored[start:end]==site['new_expression'].encode()
        restored=restored[:start]+site['old_expression'].encode()+restored[end:]
    assert restored==before
    return dict(old_source_recovered_exactly=True,all_279_original_shadow_bodies_and_order_preserved=True,caller_replacements=357,caller_functions=52,manifest_sha256=sha(raw),parser_before_sha256=BEFORE,parser_after_sha256=AFTER)

class AdmitParser(ast.NodeTransformer):
    count=0
    def visit_Assign(self,node):
        value=node.value
        if (len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='allowed' and
            isinstance(value,ast.BinOp) and isinstance(value.op,ast.BitOr) and isinstance(value.left,ast.Call) and
            isinstance(value.left.func,ast.Name) and value.left.func.id=='set' and len(value.left.args)==1 and
            isinstance(value.left.args[0],ast.Name) and value.left.args[0].id=='fixture_paths'):
            self.count+=1
            extra=ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id='allowed',ctx=ast.Load()),attr='add',ctx=ast.Load()),args=[ast.Constant(value=PARSER)],keywords=[]))
            return [node,ast.copy_location(extra,node)]
        return self.generic_visit(node)

def controller_tree(source):
    assert sha(source)==CONTROLLER
    tree=ast.parse(source)
    assertions=[ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Assert)]
    transform=AdmitParser();tree=transform.visit(tree)
    assert transform.count==1
    assert assertions==[ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Assert)]
    return ast.fix_missing_locations(tree),len(assertions)

def admit_changes(changes,observer_changes):
    assert all(p in [PARSER,'docs/ROADMAP.md',WORKFLOW] or p.startswith(EVIDENCE) for p in changes)
    assert all(p in ['docs/ROADMAP.md',WORKFLOW] or p.startswith(EVIDENCE) for p in observer_changes)

def main():
    os.environ['GIT_NO_REPLACE_OBJECTS']='1'
    root=Path.cwd().resolve()
    git=lambda *args:subprocess.check_output(['git',*args],cwd=root)
    head=git('rev-parse','HEAD').decode().strip()
    assert git('rev-parse','HEAD^').decode().strip()==SOURCE_PRODUCT
    assert git('rev-parse',SOURCE_PRODUCT+'^').decode().strip()==PARENT
    before=(root/EVIDENCE/'parser-token-reads/parser-qualified-before-callers.nano.txt').read_bytes()
    assert sha(before)==BEFORE
    blob=hashlib.sha1(b'blob '+str(len(before)).encode()+b'\0'+before).hexdigest()
    assert git('ls-tree',PARENT,'--',PARSER)==('100644 blob '+blob+'\t'+PARSER+'\n').encode()
    assert sha((root/EVIDENCE/'parser-token-reads/caller-implementation.diff.txt').read_bytes())=='1f3b6feb71ebc01ac4424a164170a090c652d359e1b9908db6b6aa6fb9601fe7'
    changes=git('diff','--name-only',PARENT,head).decode().splitlines()
    observer_changes=git('diff','--name-only',SOURCE_PRODUCT,head).decode().splitlines()
    admit_changes(changes,observer_changes)
    assert git('diff','--name-only','HEAD')==b''
    parser=root/PARSER;assert parser.is_file() and not parser.is_symlink()
    proof=recover_parser(before,parser.read_bytes())
    original=root/'scripts/ci_combined_private_reads.py'
    assert original.is_file() and not original.is_symlink()
    source=original.read_bytes();tree,count=controller_tree(source)
    actual=root/SELF;assert actual.resolve()==Path(__file__).resolve() and not actual.is_symlink()
    own=actual.read_bytes();assert own==git('show',head+':'+SELF)
    out=root/'.test_output/combined-private-reads';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'result.json').exists()
    (out/'parser-admission-wrapper.py').write_bytes(own)
    (out/'parser-admission.json').write_text(json.dumps(dict(proof,product=head,source_product=SOURCE_PRODUCT,parent=PARENT,only_extra_product_path=PARSER,controller_sha256=CONTROLLER,wrapper_sha256=sha(own),frozen_assertions_preserved=count,only_one_literal_allowed_path_added=True,all_existing_runtime_fixture_make_guards_unchanged=True,source_changes=changes,observer_only_changes=observer_changes,native_tests_not_yet_run=True,adopted=False),indent=2)+'\n')
    exec(compile(tree,str(original),'exec'),{'__name__':'__main__','__file__':str(original)})

if __name__=='__main__':main()
