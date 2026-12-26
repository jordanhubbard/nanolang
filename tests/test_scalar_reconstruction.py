"""I validate two executable source surfaces from the same retained module."""
from pathlib import Path
import json
import os
import re
import shlex
import subprocess
import tempfile
import unittest
ROOT = Path(__file__).resolve().parents[1]
COMPILER_DIR = Path(os.environ.get('NANO_HL_COMPILER_DIR', ROOT/'bin'))
SOURCE_PRODUCERS = (ROOT/'bin/nano_virt', COMPILER_DIR/'nanoc_stage1', COMPILER_DIR/'nanoc_stage2')

LOOP = '''.entry main
.function main 0 0 0 int 1
PUSH_I64 {start}
CALL walk
RET
.end
.function walk 1 2 0 int 1
.local_begin 0 "state"
PUSH_BOOL 0
STORE_LOCAL 1
.local_begin 1 "state"
loop:
LOAD_LOCAL 0
PUSH_I64 3
I64_LT_S
JMP_FALSE done
inner:
LOAD_LOCAL 1
BOOL_NOT
JMP_FALSE inner_done
PUSH_BOOL 1
STORE_LOCAL 1
JMP inner
inner_done:
LOAD_LOCAL 0
PUSH_I64 0
I64_EQ
JMP_FALSE second
PUSH_I64 1
STORE_LOCAL 0
JMP next
second:
LOAD_LOCAL 0
PUSH_I64 1
I64_EQ
JMP_FALSE third
PUSH_I64 2
STORE_LOCAL 0
JMP next
third:
PUSH_I64 3
STORE_LOCAL 0
next:
JMP loop
done:
LOAD_LOCAL 0
RET
.end
.parameters walk int
'''
DIAMOND = '''.entry main
.function main 0 0 0 int 1
PUSH_BOOL {flag}
PUSH_I64 41
PUSH_I64 42
CALL choose
RET
.end
.function choose 3 4 0 int 1
LOAD_LOCAL 0
JMP_FALSE otherwise
LOAD_LOCAL 1
STORE_LOCAL 3
JMP done
otherwise:
LOAD_LOCAL 2
STORE_LOCAL 3
done:
LOAD_LOCAL 3
RET
.end
.parameters choose bool int int
'''


class ScalarReconstruction(unittest.TestCase):
    def checked(self, args, expected=0):
        argv = list(map(str, args))
        p = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, timeout=120,
                           env={**os.environ,'NANOLANG_SHADOW_TIMEOUT_SECONDS':'60'})
        self.assertEqual(p.returncode, expected,
                         'I ran: '+shlex.join(argv)+'\n'+p.stdout+p.stderr)
        return p

    def assemble(self, directory, text):
        source=directory/'input.nasm'; source.write_text(text)
        module=directory/'input.nvm'
        self.checked([ROOT/'bin/nanoisa','asm',source,'-o',module])
        source.unlink()  # My reconstructor has only the module.
        return module

    def paired(self, text, expected, shadows, structured=False, names=(), module_bytes=None):
        with tempfile.TemporaryDirectory(prefix='nano-reconstruct-') as d:
            directory=Path(d)
            if module_bytes is None:
                module=self.assemble(directory,text)
            else:
                module=directory/'input.nvm'
                module.write_bytes(module_bytes)
            original=module.read_bytes()
            self.checked([ROOT/'bin/nano_vm',module],expected)
            for language in ('c','nano'):
                output=directory/('result.'+language)
                self.checked([ROOT/'bin/nvm2hl','--language',language,module,'-o',output])
                source=output.read_text()
                for forbidden in (r'\bgoto\b',r'nano_vm',r'nvm_blob',r'\bswitch\b',r'\bdispatch\b'):
                    self.assertNotRegex(source,forbidden)
                self.assertIn('return',source)
                for name in names:
                    self.assertIn(name,source)
                if structured:
                    self.assertIn('while',source);self.assertIn('if',source)
                    self.assertIn('nlr_l0_state',source);self.assertIn('nlr_l1_state',source)
                if language=='c':
                    binary=directory/'c-program'
                    self.checked(shlex.split(os.environ.get('CC','cc'))+['-std=c11','-O1','-Wall','-Wextra','-Werror',
                                  '-fsanitize=address,undefined','-fno-sanitize-recover=all',output,'-o',binary])
                    self.checked([binary],expected)
                else:
                    # My fixture assertions are independent validation, not recovered source shadows.
                    output.write_text(source+'\n'+shadows+f'\nshadow main {{ assert (== (main) {expected}) }}\n')
                    for driver in ('nanoc_c','nanoc_stage1','nanoc_stage2'):
                        binary=directory/driver
                        self.checked([COMPILER_DIR/driver,output,'-o',binary])
                        self.checked([binary],expected)
            self.assertEqual(module.read_bytes(),original)

    def test_nested_loops_zero_one_and_multiple_iterations(self):
        for start in (3,2,0):
            with self.subTest(start=start):
                shadows=f'''shadow nlr_f0_main {{ assert (== (nlr_f0_main) 3) }}
shadow nlr_f1_walk {{ assert (== (nlr_f1_walk 0) 3) assert (== (nlr_f1_walk 2) 3) assert (== (nlr_f1_walk 3) 3) }}'''
                self.paired(LOOP.format(start=start),3,shadows,True)

    def test_terminal_pretest_loop_bodies(self):
        bodies = {
            'direct': 'PUSH_I64 7\nRET\n',
            'diamond': ('LOAD_LOCAL 0\nPUSH_I64 0\nI64_EQ\nJMP_FALSE other\n'
                        'PUSH_I64 7\nRET\nJMP end_body\nother:\nPUSH_I64 8\nRET\nend_body:\n'),
            'nested': ('inner:\nLOAD_LOCAL 0\nPUSH_I64 2\nI64_LT_S\nJMP_FALSE inner_done\n'
                       'PUSH_I64 7\nRET\nJMP inner\ninner_done:\nPUSH_I64 8\nRET\n'),
            'multiple': ('LOAD_LOCAL 0\nPUSH_I64 2\nI64_EQ\nJMP_FALSE advance\n'
                         'PUSH_I64 7\nRET\nadvance:\nLOAD_LOCAL 0\nPUSH_I64 1\nI64_ADD\nSTORE_LOCAL 0\n'),
        }
        for kind, body in bodies.items():
            for start in (0, 2, 3):
                with self.subTest(kind=kind, start=start):
                    expected = start if start == 3 else 8 if kind in ('diamond', 'nested') and start == 2 else 7
                    text = ('.entry main\n.function main 0 0 0 int 1\n'
                            f'PUSH_I64 {start}\nCALL walk\nRET\n.end\n'
                            '.function walk 1 1 0 int 1\nloop:\n'
                            'LOAD_LOCAL 0\nPUSH_I64 3\nI64_LT_S\nJMP_FALSE done\n' + body +
                            'JMP loop\ndone:\nLOAD_LOCAL 0\nRET\n.end\n.parameters walk int\n')
                    shadows = (f'shadow nlr_f0_main {{ assert (== (nlr_f0_main) {expected}) }}\n'
                               f'shadow nlr_f1_walk {{ assert (== (nlr_f1_walk {start}) {expected}) }}')
                    self.paired(text, expected, shadows)

    def test_acyclic_terminal_tail_calls(self):
        for flag in (0, 1):
            with self.subTest(flag=flag):
                expected = 41 if flag else 42
                text = ('.entry main\n.function main 0 0 0 int 1\n'
                        f'PUSH_BOOL {flag}\nPUSH_I64 41\nPUSH_I64 42\nTAIL_CALL choose\n.end\n'
                        '.function choose 3 3 0 int 1\nLOAD_LOCAL 0\nJMP_FALSE other\n'
                        'LOAD_LOCAL 1\nTAIL_CALL identity\nother:\nLOAD_LOCAL 2\nTAIL_CALL identity\n.end\n'
                        '.parameters choose bool int int\n.function identity 1 1 0 int 1\n'
                        'LOAD_LOCAL 0\nRET\n.end\n.parameters identity int\n')
                shadows = (f'shadow nlr_f0_main {{ assert (== (nlr_f0_main) {expected}) }}\n'
                           'shadow nlr_f1_choose { assert (== (nlr_f1_choose true 11 12) 11) '
                           'assert (== (nlr_f1_choose false 11 12) 12) }\n'
                           'shadow nlr_f2_identity { assert (== (nlr_f2_identity -7) -7) }')
                self.paired(text, expected, shadows)
        for start in (0, 3):
            with self.subTest(loop_start=start):
                text = ('.entry main\n.function main 0 0 0 int 1\n'
                        f'PUSH_I64 {start}\nTAIL_CALL walk\n.end\n'
                        '.function walk 1 1 0 int 1\nloop:\nLOAD_LOCAL 0\nPUSH_I64 3\n'
                        'I64_LT_S\nJMP_FALSE done\nPUSH_I64 7\nTAIL_CALL identity\nJMP loop\n'
                        'done:\nLOAD_LOCAL 0\nRET\n.end\n.parameters walk int\n'
                        '.function identity 1 1 0 int 1\nLOAD_LOCAL 0\nRET\n.end\n.parameters identity int\n')
                expected = 7 if start == 0 else 3
                shadows = (f'shadow nlr_f0_main {{ assert (== (nlr_f0_main) {expected}) }}\n'
                           'shadow nlr_f1_walk { assert (== (nlr_f1_walk 0) 7) assert (== (nlr_f1_walk 3) 3) }\n'
                           'shadow nlr_f2_identity { assert (== (nlr_f2_identity 7) 7) }')
                self.paired(text, expected, shadows)

    def test_pretest_return_from_actual_source_producers(self):
        cases = (
            ('zero_trip', 3, 'true', 0),
            ('first_trip_return', 2, 'true', 41),
            ('later_trip_return', 0, 'true', 43),
            ('fallthrough', 0, 'false', 3),
        )
        loop = '''fn {name}() -> int {{
    let mut step: int = {start}
    let mut visits: int = 0
    let stop: bool = {stop}
    while (< step 3) {{
        set visits (+ visits 1)
        if (== step 2) {{
            if stop {{
                return (+ 40 visits)
            }}
        }}
        set step (+ step 1)
    }}
    return visits
}}

shadow {name} {{ assert (== ({name}) {expected}) }}
'''
        source_text = '\n'.join(loop.format(name=name, start=start, stop=stop, expected=expected)
                                for name, start, stop, expected in cases)
        source_text += '\nfn main() -> int {\n'
        for error, (name, _, _, expected) in enumerate(cases, start=1):
            source_text += f'    if (!= ({name}) {expected}) {{ return {error} }}\n'
        source_text += '    return 42\n}\n\nshadow main { assert (== (main) 42) }\n'
        results = {name: expected for name, _, _, expected in cases}
        results['main'] = 42
        for producer in SOURCE_PRODUCERS:
            with self.subTest(producer=producer), tempfile.TemporaryDirectory(prefix='nano-source-loop-') as d:
                directory = Path(d)
                source, module = directory/'input.nano', directory/'input.nvm'
                source.write_text(source_text)
                self.checked([producer, source, '--emit-nvm', '-o', module])
                source.unlink()
                assembly, transported = directory/'input.nasm', directory/'transported.nvm'
                original = module.read_bytes()
                assembly.write_text(self.checked([ROOT/'bin/nanoisa', 'dump', module]).stdout)
                self.checked([ROOT/'bin/nanoisa', 'asm', assembly, '-o', transported])
                self.assertEqual(transported.read_bytes(), original)
                facts = json.loads(self.checked([ROOT/'bin/nanoisa_hl_facts', module]).stdout)
                functions = {fn['name']: (i, fn['code']) for i, fn in enumerate(facts['functions'])}
                self.assertEqual(functions.keys(), results.keys())
                for name, _, _, _ in cases:
                    _, code = functions[name]
                    backedges = [ins for ins in code if ins['op'] == 'JMP' and ins['target'] < ins['pc']]
                    self.assertEqual(len(backedges), 1, name)
                    backedge = backedges[0]
                    self.assertTrue(any(ins['op'] == 'RET' and backedge['target'] < ins['pc'] < backedge['pc']
                                        for ins in code), name)
                shadows = []
                for name, expected in results.items():
                    emitted = f'nlr_f{functions[name][0]}_{name}'
                    shadows.append(f'shadow {emitted} {{ assert (== ({emitted}) {expected}) }}')
                self.paired(None, 42, '\n'.join(shadows), names=('while (',), module_bytes=original)

    def test_tail_calls_from_actual_source_producers(self):
        for producer in SOURCE_PRODUCERS:
            with self.subTest(producer=producer), tempfile.TemporaryDirectory(prefix='nano-source-tail-') as d:
                directory = Path(d)
                source, module = directory/'input.nano', directory/'input.nvm'
                source.write_text('fn value() -> int { return 7 }\n'
                                  'shadow value { assert (== (value) 7) }\n'
                                  'fn main() -> int { return (value) }\n'
                                  'shadow main { assert (== (main) 7) }\n')
                self.checked([producer, source, '--emit-nvm', '-o', module])
                source.unlink()
                facts = json.loads(self.checked([ROOT/'bin/nanoisa_hl_facts', module]).stdout)
                self.assertEqual({fn['name'] for fn in facts['functions']}, {'main', 'value'})
                self.assertTrue(any(ins['op'] == 'TAIL_CALL'
                                    for fn in facts['functions'] for ins in fn['code']))
                shadows = '\n'.join(f"shadow nlr_f{i}_{fn['name']} {{ assert (== (nlr_f{i}_{fn['name']}) 7) }}"
                                    for i, fn in enumerate(facts['functions']))
                self.paired(None, 7, shadows, module_bytes=module.read_bytes())

    def test_ordinary_scalar_formals_from_actual_source_producers(self):
        source_text = '''fn walk(start: int, limit: int, stop: bool) -> int {
    let mut step: int = start
    let mut visits: int = 0
    while (< step limit) {
        set visits (+ visits 1)
        if (== step 2) {
            if stop { return (+ 40 visits) }
        }
        set step (+ step 1)
    }
    return visits
}
shadow walk {
    assert (== (walk 3 3 true) 0)
    assert (== (walk 2 3 true) 41)
    assert (== (walk 0 3 true) 43)
    assert (== (walk 0 3 false) 3)
}
fn main() -> int { return (- (walk 0 3 true) 1) }
shadow main { assert (== (main) 42) }
'''
        vm = ROOT/'bin/nano_vm'
        isa = ROOT/'bin/nanoisa'
        producers = ((vm, COMPILER_DIR/'nanoc_seed.nvm', '--'),
                     *((producer,) for producer in SOURCE_PRODUCERS))
        for producer in producers:
            with self.subTest(producer=producer), tempfile.TemporaryDirectory(prefix='nano-formals-') as d:
                directory = Path(d)
                source, module = directory/'input.nano', directory/'input.nvm'
                source.write_text(source_text)
                self.checked([*producer, source, '--emit-nvm', '-o', module])
                source.unlink()
                self.checked([vm, '--verify-only', module])
                dump = self.checked([isa, 'dump', module]).stdout
                facts = json.loads(self.checked([ROOT/'bin/nanoisa_hl_facts', module]).stdout)
                functions = {fn['name']: i for i, fn in enumerate(facts['functions'])}
                self.assertEqual(functions.keys(), {'main', 'walk'})
                self.assertEqual(re.findall(r'(?m)^\.parameters (.+)$', dump),
                                 [f"{functions['walk']} int int bool"])
                transported = self.assemble(directory, dump).read_bytes()
                self.assertEqual(transported, module.read_bytes())

                walk_name = f"nlr_f{functions['walk']}_walk"
                main_name = f"nlr_f{functions['main']}_main"
                walk_shadow = re.search(r'(?ms)^shadow walk \{.*?^\}', source_text).group()
                shadows = (walk_shadow.replace('walk', walk_name) + '\n' +
                           f'shadow {main_name} {{ assert (== ({main_name}) 42) }}')
                self.paired(None, 42, shadows, names=('while (',), module_bytes=transported)

    def test_diamond_both_results_and_definite_assignment(self):
        for flag in (0,1):
            with self.subTest(flag=flag):
                expected=41 if flag else 42
                shadows=f'''shadow nlr_f0_main {{ assert (== (nlr_f0_main) {expected}) }}
shadow nlr_f1_choose {{ assert (== (nlr_f1_choose true 11 12) 11) assert (== (nlr_f1_choose false 11 12) 12) }}'''
                self.paired(DIAMOND.format(flag=flag),expected,shadows)

    def test_loaded_value_snapshot_survives_later_store(self):
        text='''.entry main
.function main 0 1 0 int 1
PUSH_I64 42
STORE_LOCAL 0
LOAD_LOCAL 0
PUSH_I64 7
STORE_LOCAL 0
DUP
POP
RET
.end
'''
        self.paired(text,42,'shadow nlr_f0_main { assert (== (nlr_f0_main) 42) }')

    def test_shared_snapshot_survives_store_compaction(self):
        text = ('.entry main\n.function main 0 3 0 int 1\n'
                'PUSH_I64 7\nSTORE_LOCAL 0\nLOAD_LOCAL 0\nDUP\nSTORE_LOCAL 1\n'
                'PUSH_I64 99\nSTORE_LOCAL 0\nSTORE_LOCAL 2\n'
                'LOAD_LOCAL 1\nPUSH_I64 7\nI64_EQ\n'
                'LOAD_LOCAL 2\nPUSH_I64 7\nI64_EQ\nBOOL_AND\nJMP_FALSE bad\n'
                'PUSH_I64 0\nRET\nbad:\nPUSH_I64 1\nRET\n.end\n')
        self.paired(text, 0, 'shadow nlr_f0_main { assert (== (nlr_f0_main) 0) }')

    def test_optional_names_do_not_alias_slots(self):
        text=''' .string "nano.local.v99"
.string "ignored"
.metadata 0 1
.function main 0 2 0 int 1
PUSH_I64 42
STORE_LOCAL 0
.local_begin 0 "if return"
PUSH_I64 7
STORE_LOCAL 1
.local_begin 1 "if return"
LOAD_LOCAL 0
RET
.end
.entry main
'''
        self.paired(text,42,'shadow nlr_f0_main { assert (== (nlr_f0_main) 42) }',
                    names=('nlr_l0_if_return','nlr_l1_if_return'))

    def test_int_boundaries_and_boolean_call(self):
        text='''.entry main
.function main 0 0 0 int 1
PUSH_I64 -9223372036854775808
PUSH_I64 9223372036854775807
CALL smaller
JMP_FALSE no
PUSH_I64 42
RET
no:
PUSH_I64 1
RET
.end
.function smaller 2 2 0 bool 1
LOAD_LOCAL 0
LOAD_LOCAL 1
I64_LT_S
BOOL_NOT
BOOL_NOT
PUSH_BOOL 1
BOOL_AND
RET
.end
.parameters smaller int int
'''
        shadows='''shadow nlr_f0_main { assert (== (nlr_f0_main) 42) }
shadow nlr_f1_smaller { assert (nlr_f1_smaller -2 3) assert (not (nlr_f1_smaller 3 -2)) }'''
        self.paired(text,42,shadows)

    def test_tail_result_mismatch_refused_by_verifier(self):
        with tempfile.TemporaryDirectory(prefix='nano-reconstruct-tail-type-') as d:
            directory = Path(d)
            source, module = directory/'input.nasm', directory/'input.nvm'
            source.write_text('.function main 0 0 0 int 1\nTAIL_CALL value\n.end\n'
                              '.function value 0 0 0 bool 1\nPUSH_BOOL 1\nRET\n.end\n.entry main\n')
            result = subprocess.run([ROOT/'bin/nanoisa', 'asm', source, '-o', module],
                                    capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('incompatible result signature', result.stderr)
            self.assertFalse(module.exists())

    def test_refusal_preserves_prior_outputs(self):
        cases={
            'no_entry':'.function helper 0 0 0 int 1\nPUSH_I64 42\nRET\n.end\n',
            'unsupported_cast':'.function main 0 0 0 int 1\nPUSH_I64 1\nCAST_FLOAT\nRET\n.end\n.entry main\n',
            'unknown_parameter':DIAMOND.format(flag=0).replace('.parameters choose bool int int\n',''),
            'uninitialized':DIAMOND.format(flag=0).replace('LOAD_LOCAL 2\nSTORE_LOCAL 3\n',''),
            'mixed_local':DIAMOND.format(flag=0).replace('LOAD_LOCAL 2\nSTORE_LOCAL 3','PUSH_BOOL 1\nSTORE_LOCAL 3'),
            'stack_join':'.function main 0 0 0 int 1\nPUSH_BOOL 1\nJMP_FALSE other\nPUSH_I64 1\nJMP done\nother:\nPUSH_I64 2\ndone:\nRET\n.end\n.entry main\n',
            'unstructured':'.function main 0 0 0 int 1\nJMP done\nPUSH_I64 1\nRET\ndone:\nPUSH_I64 2\nRET\n.end\n.entry main\n',
            'irreducible':'.function main 0 0 0 int 1\nPUSH_BOOL 1\nJMP_FALSE b\na:\nNOP\nJMP c\nb:\nNOP\nJMP c\nc:\nPUSH_BOOL 0\nJMP_TRUE a\nPUSH_I64 0\nRET\n.end\n.entry main\n',
            'terminal_loop_uninitialized_exit': ('.function main 0 1 0 int 1\nloop:\nPUSH_BOOL 0\n'
                'JMP_FALSE done\nPUSH_I64 7\nSTORE_LOCAL 0\nPUSH_I64 7\nRET\nJMP loop\n'
                'done:\nLOAD_LOCAL 0\nRET\n.end\n.entry main\n'),
            'tail_recursive':'.function main 0 0 0 int 1\nTAIL_CALL main\n.end\n.entry main\n',
            'tail_extra_stack':'.function main 0 0 0 int 1\nPUSH_I64 1\nTAIL_CALL value\n.end\n.function value 0 0 0 int 1\nPUSH_I64 42\nRET\n.end\n.entry main\n',
            'tail_nonterminal':'.function main 0 0 0 int 1\nTAIL_CALL value\nPUSH_I64 1\nRET\n.end\n.function value 0 0 0 int 1\nPUSH_I64 42\nRET\n.end\n.entry main\n',
            'recursive':'.function main 0 0 0 int 1\nCALL main\nRET\n.end\n.entry main\n',
            'global':'.function main 0 0 0 int 1\nPUSH_I64 1\nSTORE_GLOBAL 0\nPUSH_I64 1\nRET\n.end\n.entry main\n',
        }
        for name,text in cases.items():
            with self.subTest(name=name),tempfile.TemporaryDirectory(prefix='nano-reconstruct-refusal-') as d:
                directory=Path(d);module=self.assemble(directory,text)
                for language in ('c','nano'):
                    output=directory/'prior';output.write_text('I remain intact.\n')
                    p=subprocess.run([ROOT/'bin/nvm2hl','--language',language,module,'-o',output],capture_output=True,text=True,timeout=30)
                    self.assertNotEqual(p.returncode,0,p.stdout+p.stderr)
                    self.assertIn('I did not publish',p.stderr)
                    self.assertEqual(output.read_text(),'I remain intact.\n')


if __name__=='__main__':
    unittest.main()
