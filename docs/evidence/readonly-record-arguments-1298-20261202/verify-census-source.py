"""I verify source changes only; I compile or execute no native product."""
from pathlib import Path
import hashlib,json,os,subprocess

BASE='538d8c80f91846ef976cff1f3f96b44d540370c4'
ROOT=Path(__file__).resolve().parents[3]
def git(path):return subprocess.check_output(['git','show',BASE+':'+path],cwd=ROOT,env=dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_NO_REPLACE_OBJECTS='1')).decode()
def remove_probe(text):
    result=[];depth=0
    for line in text.splitlines(keepends=True):
        if depth:
            if line.lstrip().startswith(('#if ','#ifdef ','#ifndef ')):depth+=1
            elif line.lstrip().startswith('#endif'):depth-=1
        elif line.strip()=='#ifdef NANO_TEST_READONLY_RECORD_CENSUS':depth=1
        else:result.append(line)
    assert depth==0
    return ''.join(result)

checks={}
for name in ['src/eval.c','src/env.c','src/main.c']:
    current=(ROOT/name).read_text();normal=remove_probe(current)
    if name=='src/eval.c':
        normal=normal.replace('#include "eval/readonly_record_calls.h"\n','',1)
        normal=normal.replace('#include "eval/readonly_record_census.inc"\n\n','',1)
        replacements={
            'eval_read_call(name, call_name) == EVAL_READ_ARRAY_GET':'call_name == EVAL_CALL_at || call_name == EVAL_CALL_array_get',
            'eval_read_call(name, call_name) == EVAL_READ_ARRAY_LENGTH':'call_name == EVAL_CALL_array_length',
            'read_operation == EVAL_READ_LIST_GET':'strcmp(operation, "get") == 0',
            'read_operation == EVAL_READ_LIST_LENGTH':'strcmp(operation, "length") == 0',
            'read_operation == EVAL_READ_LIST_CAPACITY':'strcmp(operation, "capacity") == 0',
            'read_operation == EVAL_READ_LIST_EMPTY':'strcmp(operation, "is_empty") == 0',
        }
        for new,old in replacements.items():assert normal.count(new)==1;normal=normal.replace(new,old,1)
        declaration='            EvalReadCall read_operation = eval_read_call(name, call_name);\n'
        assert normal.count(declaration)==1;normal=normal.replace(declaration,'',1)
    assert normal==git(name),name
    checks[name]=dict(normalized_exact_baseline=True,current_sha256=hashlib.sha256(current.encode()).hexdigest())
assert (ROOT/'Makefile.gnu').read_text().startswith(git('Makefile.gnu'))
for name in ['src/nanolang.h','src/eval/value_journal.inc','src/module_builder.c','tests/test_eval.c','tests/test_eval_fresh_record_arguments.c']:
    assert (ROOT/name).read_text()==git(name),name
print(json.dumps(dict(baseline=BASE,files=checks,normalization='I remove only test-macro blocks/includes and reverse the six declared shared-selector substitutions.',
                     original_parameter_bindings_and_assertions_unchanged=True,layout_and_owner_sources_unchanged=True,
                     makefile_original_prefix_identical=True,optimization_enabled=False,native_execution=False),indent=2))
