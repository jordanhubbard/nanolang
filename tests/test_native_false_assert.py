"""I distinguish terminal false assertions from whole-program HALT."""
from pathlib import Path
import os
import signal
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NativeFalseAssert(unittest.TestCase):
    def command(self, *args, status=0):
        result = subprocess.run([str(x) for x in args], cwd=ROOT, text=True,
                                capture_output=True, timeout=120)
        self.assertEqual(result.returncode, status, result.stdout+result.stderr)
        return result

    def exercise(self, body, tag='float', argument=1, *, status=99,
                 assertion_fails=False, refusal=None):
        push = 'PUSH_F64 2.5' if tag == 'float' else 'PUSH_STR 0'
        compare = 'F64_EQ' if tag == 'float' else 'EQ'
        text = f'''.string 0 "kept"
.entry main
.function main 0 0 0 int 1
PUSH_BOOL {argument}
CALL 1
{push}
{compare}
ASSERT
PUSH_I64 99
RET
.end
.function choose 1 1 0 {tag} 1
{body.replace('VALUE', push)}
.end
'''
        with tempfile.TemporaryDirectory(prefix='native-false-assert-') as tmp:
            root = Path(tmp)
            assembly, module = root/'case.nasm', root/'case.nvm'
            assembly.write_text(text)
            self.command(ROOT/'bin/nanoisa', 'asm', assembly, '-o', module)
            self.command(ROOT/'bin/nano_vm', '--verify-only', module)
            source, binary = root/'native.c', root/'native'
            source.write_bytes(b'retained\n')
            vm = self.command(ROOT/'bin/nano_vm', module, status=1 if assertion_fails else status)
            if refusal is not None:
                result = self.command(ROOT/'bin/nvm2c', module, '-o', source, status=1)
                self.assertIn(refusal, result.stderr)
                self.assertEqual(source.read_bytes(), b'retained\n')
                return
            self.command(ROOT/'bin/nvm2c', module, '-o', source)
            self.command(os.environ.get('CC', 'cc'), '-std=c11', '-Wall', '-Wextra', '-Werror',
                         '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                         '-fno-omit-frame-pointer', source, '-lm', '-o', binary)
            native = self.command(binary, status=-signal.SIGABRT if assertion_fails else status)
            self.assertEqual(native.stdout, vm.stdout)
            if assertion_fails:
                self.assertIn('I could not execute the module: Assertion failed', vm.stderr)
                self.assertRegex(native.stderr,
                                 r'\AI stopped at a native invariant in nl_choose at generated C line \d+\.\n\Z')
            else:
                self.assertEqual(native.stderr, '')

    def test_impossible_fallback_is_terminal_for_float_and_string(self):
        body = 'LOAD_LOCAL 0\nJMP_FALSE missing\nVALUE\nRET\nmissing:\nPUSH_BOOL 0\nASSERT\nHALT'
        for tag in ('float', 'string'):
            for argument in (0, 1):
                with self.subTest(tag=tag, argument=argument):
                    self.exercise(body, tag, argument, assertion_fails=argument == 0)

    def test_branch_entry_at_assert_keeps_its_incoming_condition(self):
        self.exercise('LOAD_LOCAL 0\nJMP check\nPUSH_BOOL 0\ncheck:\nASSERT\nVALUE\nRET')

    def test_independent_successor_resumes_after_terminal_arm(self):
        self.exercise('LOAD_LOCAL 0\nJMP_FALSE result\nPUSH_BOOL 0\nASSERT\nresult:\nVALUE\nRET', argument=0)

    def test_reachable_halt_unwinds_the_caller_or_assertion_fails_first(self):
        bodies = (
            ('HALT', False),
            ('PUSH_BOOL 1\nASSERT\nHALT', False),
            ('LOAD_LOCAL 0\nASSERT\nHALT', True),
            ('PUSH_BOOL 0\nPOP\nPUSH_BOOL 1\nASSERT\nHALT', False),
            ('LOAD_LOCAL 0\nJMP_FALSE end\nPUSH_BOOL 0\nASSERT\nend:\nHALT', False),
        )
        for body, assertion_fails in bodies:
            for tag in ('float', 'string'):
                with self.subTest(body=body, tag=tag):
                    self.exercise(body, tag, argument=0, status=0, assertion_fails=assertion_fails)

    def test_unsupported_instruction_is_refused_only_on_the_reachable_path(self):
        tail = '\nPUSH_I64 1\nPUSH_I64 2\nROLL 1\nPOP\nPOP\nHALT'
        branch_entry = 'LOAD_LOCAL 0\nJMP check\nPUSH_BOOL 0\ncheck:\nASSERT'
        for tag in ('float', 'string'):
            with self.subTest(tag=tag, reachable=True):
                self.exercise(branch_entry + tail, tag, status=0,
                              refusal='unsupported opcode ROLL (0xF5) in function 1 at offset 29\n')
            with self.subTest(tag=tag, reachable=False):
                self.exercise('PUSH_BOOL 0\nASSERT' + tail, tag, assertion_fails=True)


if __name__ == '__main__':
    unittest.main()
