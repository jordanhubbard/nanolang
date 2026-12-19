#!/usr/bin/env python3
"""I check my #1287 production-AST / NanoCore / NanoISA bridge on real artifacts.

I keep three kinds of evidence apart:

* model theorems -- formal/ProductionBridge.v, checked by
  `make -C formal production-bridge-check`; here I only check that the named
  theorem contract and assumption reports are present;
* per-artifact certificates -- for each F1 program I run the real C exporter,
  the real nano_virt lowering, the real .nvm container and the real VM and
  nvm2c native executable, then ask my Coq-extracted checker to accept them;
* mutation controls -- I rebuild the real exporter, the real lowering
  (src/nanovirt/codegen.c) and the extracted decoder with one defect each and
  require the checker to reject what they produce.

Passing this test is not compiler refinement: the C parser, the .nvm container
parse, the VM and native code are observed per run, not proved.
"""

import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBJ = os.path.join(ROOT, "obj", "production_bridge")
EXPORT = os.path.join(OBJ, "export_fn")
CODE = os.path.join(OBJ, "code_fn")
CHECK = os.path.join(OBJ, "production-bridge-check")
NANO_VIRT = os.path.join(ROOT, "bin", "nano_virt")
NANO_VM = os.path.join(ROOT, "bin", "nano_vm")
NVM2C = os.path.join(ROOT, "bin", "nvm2c")
BRIDGE_V = os.path.join(ROOT, "formal", "ProductionBridge.v")
BRIDGE_ASSUMPTIONS = os.path.join(ROOT, "formal", "ProductionBridgeAssumptions.v")
FORMAL_MAKEFILE = os.path.join(ROOT, "formal", "Makefile")

REQUIRED_THEOREMS = [
    "lower_fun_typed", "zden_body_eval", "ranged_words_agree",
    "compile_fun_correct", "fragment_refines", "check_certificate_sound",
    "refuses_unscoped_let_export", "accepts_let_chain",
]

TIMEOUT = 120


def run(cmd, **kw):
    return subprocess.run(cmd, cwd=kw.pop("cwd", ROOT), capture_output=True,
                          text=True, timeout=TIMEOUT, **kw)


def link_vars():
    out = run(["make", "-f", "Makefile.gnu", "-s", "production-bridge-link-vars"])
    if out.returncode:
        raise RuntimeError(out.stderr)
    values = {}
    for line in out.stdout.splitlines():
        key, _, value = line.partition("=")
        values[key] = value.split() if key.endswith("OBJS") or key.endswith("FLAGS") else value
    return values


def program(fn_src):
    return (fn_src + "\nshadow calc { assert (== (calc) (calc)) }\n"
            "fn main() -> int {\n    (println (calc))\n    return 0\n}\n"
            "shadow main { assert true }\n")


class Artifacts:
    """I produce one certificate's files from the production tools."""

    def __init__(self, work, fn_src, nano_virt=NANO_VIRT, export=EXPORT, native=True):
        self.work = work
        os.makedirs(work, exist_ok=True)
        self.files = {name: os.path.join(work, name) for name in
                      ("fn.src", "prog.nano", "prog.nvm", "export", "code",
                       "vm.out", "native.c", "native", "native.out")}
        with open(self.files["fn.src"], "w") as f:
            f.write(fn_src)
        with open(self.files["prog.nano"], "w") as f:
            f.write(program(fn_src))
        self._must([nano_virt, self.files["prog.nano"], "--emit-nvm", "-o", self.files["prog.nvm"]])
        self._capture([NANO_VM, self.files["prog.nvm"]], "vm.out")
        self._capture([export, self.files["prog.nano"], "calc"], "export")
        self._capture([CODE, self.files["prog.nvm"], "calc"], "code")
        self.observed = [self.files["vm.out"]]
        if native:
            self._must([NVM2C, self.files["prog.nvm"], "-o", self.files["native.c"]])
            self._must(["cc", "-O1", "-o", self.files["native"], self.files["native.c"]])
            self._capture([self.files["native"]], "native.out")
            self.observed.append(self.files["native.out"])

    def _must(self, cmd):
        out = run(cmd)
        if out.returncode:
            raise AssertionError("%s failed: %s%s" % (cmd[0], out.stdout, out.stderr))
        return out

    def _capture(self, cmd, name):
        out = self._must(cmd)
        with open(self.files[name], "w") as f:
            f.write(out.stdout)

    def check(self, checker=CHECK, observed=None):
        out = run([checker, self.files["fn.src"], self.files["export"],
                   self.files["code"]] + (observed if observed is not None else self.observed))
        return out.returncode, out.stdout.strip()


HANDWRITTEN = [
    ("let_chain", "fn calc() -> int {\n    let x: int = (+ 40 2)\n"
                  "    let y: int = (* x 3)\n    return (- y x)\n}\n", "84"),
    ("bool_mix", "fn calc() -> bool {\n    let a: int = (- 5)\n"
                 "    let b: bool = (not (< a 3))\n    let c: bool = (== b false)\n"
                 "    let d: bool = (!= c true)\n    let e: bool = (>= a (- 0 7))\n"
                 "    let f: bool = (== (<= a 1) (> 2 a))\n    return (!= d (== e f))\n}\n",
     "true"),
    ("int_equality", "fn calc() -> bool {\n    let n: int = (* 6 7)\n"
                     "    return (!= (== n 42) (== 1 2))\n}\n", "true"),
    ("operand_order", "fn calc() -> int {\n    let a: int = 10\n    let b: int = 3\n"
                      "    return (- (- a b) (- b a))\n}\n", "14"),
    # Not mirror-symmetric, so a lowering that swaps every binary operand
    # emits different bytes for it (#1622).
    ("operand_order_asymmetric", "fn calc() -> int {\n    let a: int = 10\n    let b: int = 3\n"
                                 "    return (- (- a b) (* b b))\n}\n", "-2"),
]

# #1622: the generic binary path of compile_expr (src/nanovirt/codegen.c)
# compiles args[0], then args[1], then the operator. Nothing after it reorders
# operands. Swapping these two lines is the operand-order lowering mutation.
OPERAND_LINES = ("            compile_numeric_expr(cg, args[0], left, float_op && !array_op);\n",
                 "            compile_numeric_expr(cg, args[1], right, float_op && !array_op);\n")
OPERAND_SWAP = [(OPERAND_LINES[0] + OPERAND_LINES[1], OPERAND_LINES[1] + OPERAND_LINES[0])]

OVERFLOW = ("fn calc() -> int {\n    let x: int = 9223372036854775807\n"
            "    return (- (+ x 1) 1)\n}\n")


def random_function(rng):
    """I generate a small well-typed F1 function with bounded arithmetic."""
    scope = []

    def expr(ty, depth):
        names = [n for n, t in scope if t == ty]
        if depth == 0 or rng.random() < 0.25:
            if names and rng.random() < 0.6:
                return rng.choice(names)
            return str(rng.randint(0, 20)) if ty == "int" else rng.choice(["true", "false"])
        if ty == "int":
            if rng.random() < 0.15:
                return "(- %s)" % expr("int", depth - 1)
            return "(%s %s %s)" % (rng.choice("+-*"), expr("int", depth - 1), expr("int", depth - 1))
        choice = rng.random()
        if choice < 0.15:
            return "(not %s)" % expr("bool", depth - 1)
        if choice < 0.65:
            op = rng.choice(["<", "<=", ">", ">=", "==", "!="])
            return "(%s %s %s)" % (op, expr("int", depth - 1), expr("int", depth - 1))
        return "(%s %s %s)" % (rng.choice(["==", "!="]), expr("bool", depth - 1), expr("bool", depth - 1))

    lines = []
    for i in range(rng.randint(0, 4)):
        ty = rng.choice(["int", "bool"])
        lines.append("    let v%d: %s = %s" % (i, ty, expr(ty, 2)))
        scope.append(("v%d" % i, ty))
    ret = rng.choice(["int", "bool"])
    return "fn calc() -> %s {\n%s\n    return %s\n}\n" % (ret, "\n".join(lines), expr(ret, 3))


class ProductionBridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for tool in (EXPORT, CODE, CHECK, NANO_VIRT, NANO_VM, NVM2C):
            if not os.access(tool, os.X_OK):
                raise unittest.SkipTest("missing %s; run make -f Makefile.gnu production-bridge-tools" % tool)
        cls.tmp = tempfile.mkdtemp(prefix="production-bridge-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- named contracts -------------------------------------------------

    def test_token_identity_matches_c_enum(self):
        names = ["TOKEN_PLUS", "TOKEN_MINUS", "TOKEN_STAR", "TOKEN_EQ", "TOKEN_NE",
                 "TOKEN_LT", "TOKEN_LE", "TOKEN_GT", "TOKEN_GE", "TOKEN_NOT"]
        src = os.path.join(self.tmp, "tokens.c")
        exe = os.path.join(self.tmp, "tokens")
        with open(src, "w") as f:
            f.write('#include "nanolang.h"\n#include <stdio.h>\nint main(void){\n')
            for n in names:
                f.write('printf("%%s %%d\\n", "%s", (int)%s);\n' % (n, n))
            f.write("return 0;}\n")
        self.assertEqual(run(["cc", "-Isrc", "-o", exe, src]).returncode, 0)
        c_table = run([exe]).stdout
        coq_table = run([CHECK, "--token-table"]).stdout
        self.assertEqual(coq_table, c_table)

    def test_named_theorem_and_assumption_contract(self):
        with open(BRIDGE_V) as f:
            model = f.read()
        with open(BRIDGE_ASSUMPTIONS) as f:
            report = f.read()
        with open(FORMAL_MAKEFILE) as f:
            makefile = f.read()
        self.assertNotRegex(model, r"\b(Admitted|Axiom|Parameter|admit)\b")
        for name in REQUIRED_THEOREMS:
            self.assertRegex(model, r"(Theorem|Lemma|Example) %s\b" % name)
            self.assertIn("Print Assumptions %s." % name, report)
            self.assertIn(name, makefile)
        self.assertIn("ProductionBridge.v", makefile.split("SOURCES =", 1)[1].splitlines()[0])

    # ---- accepted certificates on real artifacts --------------------------

    def test_handwritten_certificates(self):
        for name, fn_src, expected in HANDWRITTEN:
            with self.subTest(name=name):
                art = Artifacts(os.path.join(self.tmp, name), fn_src)
                with open(art.files["vm.out"]) as f:
                    self.assertEqual(f.read().strip(), expected)
                self.assertEqual(art.check(), (0, "ACCEPT"))

    def test_generated_certificates(self):
        rng = random.Random(1287)
        for i in range(10):
            fn_src = random_function(rng)
            with self.subTest(i=i, src=fn_src):
                art = Artifacts(os.path.join(self.tmp, "gen%d" % i), fn_src, native=(i % 3 == 0))
                self.assertEqual(art.check(), (0, "ACCEPT"))

    # ---- boundaries I retain rather than assume ----------------------------

    def test_word_overflow_is_refused_not_assumed(self):
        art = Artifacts(os.path.join(self.tmp, "overflow"), OVERFLOW)
        self.assertEqual(art.check(), (1, "REJECT: evaluation leaves signed 64-bit range"))

    def test_false_observation_is_refused(self):
        art = Artifacts(os.path.join(self.tmp, "observe"), HANDWRITTEN[0][1], native=False)
        wrong = os.path.join(art.work, "wrong.out")
        with open(wrong, "w") as f:
            f.write("85\n")
        rc, out = art.check(observed=[art.files["vm.out"], wrong])
        self.assertEqual((rc, out), (1, "REJECT: observed VM/native output differs from the proved value"))

    def test_outside_fragment_is_refused(self):
        art = Artifacts(os.path.join(self.tmp, "division"),
                        "fn calc() -> int {\n    return (/ 84 2)\n}\n", native=False)
        self.assertEqual(art.check()[0], 1)

    # ---- mutation controls on real producers ------------------------------

    def _mutant(self, source, replacements, name):
        with open(os.path.join(ROOT, source)) as f:
            original = text = f.read()
        for old, new in replacements:
            self.assertIn(old, text, "mutation anchor vanished from %s" % source)
            text = text.replace(old, new, 1)
        # Replacements apply in sequence. A swap written as two single-line
        # replacements, [(A, B), (B, A)], turns A into B and then turns that
        # first B back into A. The result is the original file, so I refuse it.
        self.assertNotEqual(text, original, "mutation %s left %s unchanged" % (name, source))
        path = os.path.join(self.tmp, name + "_" + os.path.basename(source))
        with open(path, "w") as f:
            f.write(text)
        return path

    def _build_exporter(self, name, replacements):
        lv = link_vars()
        src = self._mutant("src/nanocore_export.c", replacements, name)
        obj = src[:-2] + ".o"
        exe = os.path.join(self.tmp, name + "_export_fn")
        flags = lv["CFLAGS"] + ["-I" + os.path.join(ROOT, "src")]
        self.assertEqual(run([lv["CC"]] + flags + ["-c", src, "-o", obj]).returncode, 0)
        objs = [o for o in lv["EXPORT_OBJS"] if not o.endswith("/nanocore_export.o")]
        out = run([lv["CC"]] + flags + ["-o", exe, "tests/production_bridge/export_fn.c", obj]
                  + objs + lv["LDFLAGS"])
        self.assertEqual(out.returncode, 0, out.stderr)
        return exe

    def _build_lowering(self, name, replacements):
        lv = link_vars()
        src = self._mutant("src/nanovirt/codegen.c", replacements, name)
        obj = src[:-2] + ".o"
        exe = os.path.join(self.tmp, name + "_nano_virt")
        flags = lv["CFLAGS"] + ["-I" + os.path.join(ROOT, "src", "nanovirt"),
                                "-I" + os.path.join(ROOT, "src")]
        out = run([lv["CC"]] + flags + ["-c", src, "-o", obj])
        self.assertEqual(out.returncode, 0, out.stderr)
        objs = [obj if o.endswith("nanovirt/codegen.o") else o for o in lv["VIRT_OBJS"]]
        out = run([lv["CC"]] + lv["CFLAGS"] + ["-o", exe] + objs + lv["LDFLAGS"])
        self.assertEqual(out.returncode, 0, out.stderr)
        return exe

    def _build_checker(self, name, replacements):
        src_dir = os.path.join(ROOT, "tools", "production_bridge")
        work = os.path.join(self.tmp, name + "_checker")
        os.makedirs(work)
        for f in ("production_bridge.mli", "main.ml"):
            shutil.copy(os.path.join(src_dir, f), work)
        ml = self._mutant("tools/production_bridge/production_bridge.ml", replacements, name)
        shutil.copy(ml, os.path.join(work, "production_bridge.ml"))
        out = run(["ocamlfind", "ocamlopt", "-package", "zarith", "-linkpkg",
                   "production_bridge.mli", "production_bridge.ml", "main.ml",
                   "-o", "checker"], cwd=work)
        self.assertEqual(out.returncode, 0, out.stderr)
        return os.path.join(work, "checker")

    def test_exporter_mutations_are_rejected(self):
        let_chain = HANDWRITTEN[0][1]
        mutations = {
            # The pre-#1287 block emitter: lets did not scope over the block.
            "unscoped_let": [('if (first && first->type == AST_LET && count > 1) {',
                              'if (0 && first && first->type == AST_LET && count > 1) {')],
            "operator_identity": [('case TOKEN_MINUS:   return "OpSub";',
                                   'case TOKEN_MINUS:   return "OpAdd";')],
            "binding_identity": [('        emit_string(b, first->as.let.name);',
                                  '        emit_string(b, "x");')],
        }
        for name, repl in mutations.items():
            with self.subTest(mutation=name):
                exe = self._build_exporter(name, repl)
                art = Artifacts(os.path.join(self.tmp, "mx_" + name), let_chain,
                                export=exe, native=False)
                self.assertEqual(art.check(),
                                 (1, "REJECT: C exporter text differs from my NanoCore lowering"))

    def test_lowering_mutations_are_rejected(self):
        mutations = {
            "operator_identity": ([("case TOKEN_LT: emit_op(cg, float_op ? OP_F64_LT : OP_I64_LT_S); break;",
                                    "case TOKEN_LT: emit_op(cg, float_op ? OP_F64_LT : OP_I64_LE_S); break;")],
                                  HANDWRITTEN[1][1]),
            # Result-type identity: int equality must lower to I64_EQ, not generic EQ.
            "int_equality_as_generic": ([("? OP_EQ : (float_op ? OP_F64_EQ : OP_I64_EQ)); break;",
                                          "? OP_EQ : (float_op ? OP_F64_EQ : OP_EQ)); break;")],
                                        HANDWRITTEN[2][1]),
            "subtract_as_add": ([(": float_op ? OP_F64_SUB : OP_I64_SUB); break;",
                                  ": float_op ? OP_F64_SUB : OP_I64_ADD); break;")],
                                HANDWRITTEN[3][1]),
        }
        for name, (repl, fn_src) in mutations.items():
            with self.subTest(mutation=name):
                exe = self._build_lowering(name, repl)
                art = Artifacts(os.path.join(self.tmp, "ml_" + name), fn_src,
                                nano_virt=exe, native=False)
                self.assertEqual(art.check(),
                                 (1, "REJECT: emitted NanoISA differs from my reference lowering"))

    def test_operand_order_mutation_is_rejected(self):
        """#1622: the operand-order mutation reaches the emitted NanoISA.

        I swap the two operand-compilation lines in compile_expr and require
        the checker to reject what that lowering emits. The issue's original
        witness (- (- a b) (- b a)) is mirror-symmetric. Swapping the operands
        of every node maps it to itself, so the mutant's bytes are identical
        and the program cannot tell the two lowerings apart.
        """
        exe = self._build_lowering("operand_swap", OPERAND_SWAP)
        by_name = {name: (src, expected) for name, src, expected in HANDWRITTEN}

        src, _ = by_name["operand_order_asymmetric"]
        art = Artifacts(os.path.join(self.tmp, "mo_asym"), src, nano_virt=exe, native=False)
        with open(art.files["vm.out"]) as f:
            self.assertEqual(f.read().strip(), "16")
        self.assertEqual(art.check(),
                         (1, "REJECT: emitted NanoISA differs from my reference lowering"))

        src, expected = by_name["operand_order"]
        good = Artifacts(os.path.join(self.tmp, "mo_sym_good"), src, native=False)
        bad = Artifacts(os.path.join(self.tmp, "mo_sym_bad"), src, nano_virt=exe, native=False)
        with open(good.files["code"]) as f, open(bad.files["code"]) as g:
            self.assertEqual(f.read(), g.read())
        with open(bad.files["vm.out"]) as f:
            self.assertEqual(f.read().strip(), expected)

    def test_self_cancelling_swap_is_refused(self):
        with self.assertRaises(AssertionError):
            self._mutant("src/nanovirt/codegen.c",
                         [(OPERAND_LINES[0], OPERAND_LINES[1]),
                          (OPERAND_LINES[1], OPERAND_LINES[0])], "self_cancelling")

    def test_decoder_mutations_are_rejected(self):
        art = Artifacts(os.path.join(self.tmp, "md"), HANDWRITTEN[0][1], native=False)
        mutations = {
            "mul_as_add": [("then Some (IMul,rest)", "then Some (IAdd,rest)")],
            "load_as_store": [("Some ((ILoad (Z.to_nat (le_bytes h))),t)",
                               "Some ((IStore (Z.to_nat (le_bytes h))),t)")],
        }
        for name, repl in mutations.items():
            with self.subTest(mutation=name):
                checker = self._build_checker(name, repl)
                self.assertEqual(art.check(checker=checker),
                                 (1, "REJECT: emitted NanoISA differs from my reference lowering"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
