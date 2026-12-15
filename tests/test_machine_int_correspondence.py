#!/usr/bin/env python3
"""I check my #1286 model-to-machine integer correspondence on real routes.

My NanoCore model (formal/Semantics.v) keeps unbounded Z, floor division
(Z.div / Z.modulo) and a zero divisor with no evaluation.  My production
routes use signed 64-bit words: the VM and nvm2c native code are total
(wrap, truncate, x/0 = 0, INT64_MIN/-1 = INT64_MIN, INT64_MIN%-1 = 0), and
the host constant folder may only fold what ISO C defines.  formal/MachineInt.v
proves where these coincide.  Here I observe, for an independent hand-written
boundary table:

* the production parser + constant folder (pre/post NanoCore exports);
* the Coq-extracted NanoCore evaluator on both exports (translation
  validation relative to my unchanged model: refuse unless equal and
  representable);
* bin/nano_virt -> bin/nano_vm, and bin/nvm2c -> cc -> native;
* refusal controls (the #1287 bridge checker, ill-typed operands) and
  mutation controls (rebuilt folders with one defect each, wrong-result
  observation tables).

A mismatch between model and machine is a recorded boundary, not a runtime
defect, and a passing finite corpus is not universal refinement.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_production_bridge as bridge  # noqa: E402

OBJ = os.path.join(ROOT, "obj", "production_bridge")
FOLD = os.path.join(OBJ, "fold_fn")
NANOCORE_REF = os.path.join(ROOT, "tools", "nanocore_ref", "nanocore-ref")
MACHINE_INT_V = os.path.join(ROOT, "formal", "MachineInt.v")
MACHINE_INT_ASSUMPTIONS = os.path.join(ROOT, "formal", "MachineIntAssumptions.v")
TIMEOUT = 120

MIN = -9223372036854775808
MAX = 9223372036854775807
STUCK = "stuck"      # NanoCore has no evaluation (zero divisor)
REFUSED = "refused"  # the folder must leave the operation for the runtime

REQUIRED_THEOREMS = [
    "quot_repr", "rem_repr", "floor_trunc_relation", "floor_trunc_differ_iff",
    "zero_divisor_boundary", "no_eval_zero_divisor", "min_neg1_quot",
    "min_neg1_rem", "bounded_arith_correspondence", "bounded_eval_correspondence",
    "bounded_division_mismatch", "m_div_wraps_quot", "m_add_exact_iff",
    "m_neg_exact_iff",
]

# name, operator, a, b, NanoCore model value, VM/native word, folder post,
# validation verdict.  I wrote every value by hand from the C11 and Coq
# definitions; none is computed by the code under test.
CASES = [
    ("neg7_div_3", "/", -7, 3, -3, -2, -2, "refuse"),
    ("neg7_mod_3", "%", -7, 3, 2, -1, -1, "refuse"),
    ("pos7_div_neg3", "/", 7, -3, -3, -2, -2, "refuse"),
    ("pos7_mod_neg3", "%", 7, -3, -2, 1, 1, "refuse"),
    ("neg7_div_neg3", "/", -7, -3, 2, 2, 2, "accept"),
    ("neg7_mod_neg3", "%", -7, -3, -1, -1, -1, "accept"),
    ("pos7_div_3", "/", 7, 3, 2, 2, 2, "accept"),
    ("pos7_mod_3", "%", 7, 3, 1, 1, 1, "accept"),
    ("neg6_div_3", "/", -6, 3, -2, -2, -2, "accept"),
    ("neg6_mod_3", "%", -6, 3, 0, 0, 0, "accept"),
    ("min_div_neg1", "/", MIN, -1, 9223372036854775808, MIN, REFUSED, "refuse"),
    ("min_mod_neg1", "%", MIN, -1, 0, 0, REFUSED, "accept"),
    ("min_div_1", "/", MIN, 1, MIN, MIN, MIN, "accept"),
    ("max_div_neg1", "/", MAX, -1, -MAX, -MAX, -MAX, "accept"),
    ("min_div_2", "/", MIN, 2, -4611686018427387904, -4611686018427387904,
     -4611686018427387904, "accept"),
    ("five_div_zero", "/", 5, 0, STUCK, 0, REFUSED, "refuse"),
    ("five_mod_zero", "%", 5, 0, STUCK, 0, REFUSED, "refuse"),
    ("max_plus_1", "+", MAX, 1, 9223372036854775808, MIN, REFUSED, "refuse"),
    ("min_minus_1", "-", MIN, 1, -9223372036854775809, MAX, REFUSED, "refuse"),
    ("min_times_neg1", "*", MIN, -1, 9223372036854775808, MIN, REFUSED, "refuse"),
    ("max_times_2", "*", MAX, 2, 18446744073709551614, -2, REFUSED, "refuse"),
    ("min_plus_max", "+", MIN, MAX, -1, -1, -1, "accept"),
    ("neg_min", "neg", MIN, None, 9223372036854775808, MIN, REFUSED, "refuse"),
    ("neg_max", "neg", MAX, None, -MAX, -MAX, -MAX, "accept"),
]

# The same table if my runtime implemented the model's floor division: a
# wrong-result control that must not match the real VM/native output.
FLOOR_MUTANT = {"neg7_div_3": -3, "neg7_mod_3": 2, "pos7_div_neg3": -3,
                "pos7_mod_neg3": -2}


def run(cmd, **kw):
    return subprocess.run(cmd, cwd=kw.pop("cwd", ROOT), capture_output=True,
                          text=True, timeout=TIMEOUT, **kw)


def lit(n):
    """I spell an integer with non-negative literals the lexer accepts."""
    if n == MIN:
        return "(- (- 0 %d) 1)" % MAX
    return "(- 0 %d)" % -n if n < 0 else str(n)


def literal_expr(op, a, b):
    return "(- %s)" % lit(a) if op == "neg" else "(%s %s %s)" % (op, lit(a), lit(b))


def folder_program():
    parts = []
    for name, op, a, b, *_ in CASES:
        parts.append("fn %s() -> int {\n    return %s\n}\nshadow %s { assert true }\n"
                     % (name, literal_expr(op, a, b), name))
    parts.append("fn main() -> int { return 0 }\nshadow main { assert true }\n")
    return "\n".join(parts)


def runtime_program(cases=CASES):
    """I bind operands with lets so the VM and native code do the arithmetic."""
    parts, calls = [], []
    for name, op, a, b, *_ in cases:
        body = "    let a: int = %s\n" % lit(a)
        if op == "neg":
            body += "    return (- a)\n"
        else:
            body += "    let b: int = %s\n    return (%s a b)\n" % (lit(b), op)
        parts.append("fn %s() -> int {\n%s}\nshadow %s { assert (== (%s) (%s)) }\n"
                     % (name, body, name, name, name))
        calls.append("    (println (%s))\n" % name)
    parts.append("fn main() -> int {\n%s    return 0\n}\nshadow main { assert true }\n"
                 % "".join(calls))
    return "\n".join(parts)


def model_eval(sexpr):
    """I evaluate one exported zero-argument function with the Coq extraction."""
    out = run([NANOCORE_REF], input="(EApp %s (EUnit))\n" % sexpr)
    text = out.stdout.strip()
    m = re.fullmatch(r"\(VInt (-?\d+)\)", text)
    if m:
        return int(m.group(1))
    if out.returncode == 0 and text.startswith("(Error:"):
        return STUCK
    raise AssertionError("unexpected nanocore-ref result %r %r" % (text, out.stderr))


def validate(pre_value, post_value):
    """Translation validation relative to my unchanged Z model."""
    ok = (pre_value == post_value and pre_value != STUCK and MIN <= pre_value <= MAX)
    return "accept" if ok else "refuse"


def folder_problems(fold_exe, work):
    """I return every disagreement between a folder and my expected table."""
    os.makedirs(work, exist_ok=True)
    src = os.path.join(work, "fold.nano")
    with open(src, "w") as f:
        f.write(folder_program())
    problems, evidence = [], {}
    for name, op, a, b, model, _word, folded, verdict in CASES:
        out = run([fold_exe, src, name])
        if out.returncode:
            problems.append("%s: folder exited %d %s" % (name, out.returncode, out.stderr.strip()))
            continue
        lines = dict(line.split(" ", 1) for line in out.stdout.strip().splitlines())
        pre, post = lines["pre"], lines["post"]
        evidence[name] = (pre, post)
        m = re.fullmatch(r'\(ELam "_" TUnit \(EInt (-?\d+)\)\)', post)
        got = int(m.group(1)) if m else REFUSED
        if got != folded:
            problems.append("%s: folder produced %r, expected %r" % (name, got, folded))
        if got == REFUSED and "EBinOp" not in post and "EUnOp" not in post:
            problems.append("%s: refused fold lost its operation: %s" % (name, post))
        pre_value, post_value = model_eval(pre), model_eval(post)
        if pre_value != model:
            problems.append("%s: model gave %r for pre, expected %r" % (name, pre_value, model))
        if validate(pre_value, post_value) != verdict:
            problems.append("%s: validation %s, expected %s"
                            % (name, validate(pre_value, post_value), verdict))
    return problems, evidence


def observed_problems(lines, table):
    problems = []
    if len(lines) != len(CASES):
        return ["expected %d output lines, got %d" % (len(CASES), len(lines))]
    for (name, *_rest), line in zip(CASES, lines):
        if line != str(table[name]):
            problems.append("%s: observed %s, expected %s" % (name, line, table[name]))
    return problems


class MachineIntCorrespondenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # I fail rather than skip: a missing tool is not model agreement.
        for tool in (FOLD, NANOCORE_REF, bridge.NANO_VIRT, bridge.NANO_VM, bridge.NVM2C,
                     bridge.EXPORT, bridge.CODE, bridge.CHECK):
            if not os.access(tool, os.X_OK):
                raise AssertionError("missing %s; run make -f Makefile.gnu "
                                     "test-machine-int-correspondence" % tool)
        cls.tmp = tempfile.mkdtemp(prefix="machine-int-")
        cls.words = {name: word for name, _op, _a, _b, _m, word, _f, _v in CASES}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- the formal contract ------------------------------------------------

    def test_named_theorem_and_assumption_contract(self):
        with open(MACHINE_INT_V) as f:
            model = f.read()
        with open(MACHINE_INT_ASSUMPTIONS) as f:
            report = f.read()
        bad = re.search(r"\b(Admitted|Axiom|Parameter|admit|Abort)\b", model)
        self.assertIsNone(bad, bad and bad.group(0))
        for name in REQUIRED_THEOREMS:
            self.assertRegex(model, r"(Theorem|Lemma) %s\b" % name)
            self.assertIn("Print Assumptions %s." % name, report)
        # I revise no NanoCore definition: the model still floors and refuses x/0.
        with open(os.path.join(ROOT, "formal", "Semantics.v")) as f:
            semantics = f.read()
        self.assertIn("| OpDiv => if Z.eqb n2 0 then None else Some (VInt (Z.div n1 n2))", semantics)
        self.assertIn("| OpMod => if Z.eqb n2 0 then None else Some (VInt (Z.modulo n1 n2))", semantics)

    def test_expected_table_is_self_consistent(self):
        """I cross-check my hand table against Python's own integer rules."""
        def trunc(a, b):
            q = abs(a) // abs(b)
            return -q if (a < 0) != (b < 0) else q
        for name, op, a, b, model, word, folded, _verdict in CASES:
            with self.subTest(case=name):
                if op == "neg":
                    exact = -a
                elif op in "/%" and b == 0:
                    exact = STUCK
                elif op == "/":
                    exact = a // b
                elif op == "%":
                    exact = a % b
                else:
                    exact = {"+": a + b, "-": a - b, "*": a * b}[op]
                self.assertEqual(model, exact)
                if op in "/%" and b != 0:
                    t = trunc(a, b) if op == "/" else a - b * trunc(a, b)
                    in_c = not (a == MIN and b == -1)
                    self.assertEqual(folded, t if in_c else REFUSED)
                elif exact != STUCK:
                    self.assertEqual(folded, exact if MIN <= exact <= MAX else REFUSED)

    # ---- parser + constant folder, validated against the model --------------

    def test_folder_pre_post_exports_and_validation(self):
        problems, evidence = folder_problems(FOLD, os.path.join(self.tmp, "fold"))
        self.assertEqual(problems, [])
        # I retain the actual exports for the two issue cases.
        self.assertEqual(evidence["neg7_div_3"], (
            '(ELam "_" TUnit (EBinOp OpDiv (EBinOp OpSub (EInt 0) (EInt 7)) (EInt 3)))',
            '(ELam "_" TUnit (EInt -2))'))
        self.assertEqual(evidence["neg7_mod_3"], (
            '(ELam "_" TUnit (EBinOp OpMod (EBinOp OpSub (EInt 0) (EInt 7)) (EInt 3)))',
            '(ELam "_" TUnit (EInt -1))'))

    # ---- VM and native -------------------------------------------------------

    def test_vm_and_native_words(self):
        work = os.path.join(self.tmp, "runtime")
        os.makedirs(work)
        src, nvm = os.path.join(work, "words.nano"), os.path.join(work, "words.nvm")
        csrc, exe = os.path.join(work, "words.c"), os.path.join(work, "words")
        with open(src, "w") as f:
            f.write(runtime_program())
        for cmd in ([bridge.NANO_VIRT, src, "--emit-nvm", "-o", nvm],
                    [bridge.NVM2C, nvm, "-o", csrc],
                    ["cc", "-O1", "-o", exe, csrc]):
            out = run(cmd)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        vm, native = run([bridge.NANO_VM, nvm]), run([exe])
        self.assertEqual((vm.returncode, native.returncode), (0, 0), vm.stderr + native.stderr)
        for route, out in (("vm", vm), ("native", native)):
            with self.subTest(route=route):
                lines = out.stdout.split()
                self.assertEqual(observed_problems(lines, self.words), [])
                # Wrong-result control: a floor-dividing runtime must not pass.
                floor = dict(self.words, **FLOOR_MUTANT)
                self.assertEqual(len(observed_problems(lines, floor)), len(FLOOR_MUTANT))

    # ---- refusal controls ----------------------------------------------------

    def test_bridge_checker_refuses_division(self):
        for name, expr in (("div", "(/ (- 0 7) 3)"), ("mod", "(% (- 0 7) 3)")):
            with self.subTest(op=name):
                art = bridge.Artifacts(os.path.join(self.tmp, "cert_" + name),
                                       "fn calc() -> int {\n    return %s\n}\n" % expr,
                                       native=False)
                rc, out = art.check()
                self.assertEqual(rc, 1, out)
                self.assertTrue(out.startswith("REJECT"), out)

    def test_ill_typed_operands_are_refused(self):
        for name, expr in (("bool_div", "(/ true 3)"), ("bool_mod", "(% 7 false)")):
            with self.subTest(case=name):
                work = os.path.join(self.tmp, "type_" + name)
                os.makedirs(work)
                src = os.path.join(work, "t.nano")
                with open(src, "w") as f:
                    f.write("fn calc() -> int {\n    return %s\n}\nshadow calc { assert true }\n"
                            "fn main() -> int { return 0 }\nshadow main { assert true }\n" % expr)
                out = run([bridge.NANO_VIRT, src, "--emit-nvm", "-o", os.path.join(work, "t.nvm")])
                self.assertNotEqual(out.returncode, 0)
                folded = run([FOLD, src, "calc"])
                self.assertEqual(folded.returncode, 0, folded.stderr)
                pre, post = [line.split(" ", 1)[1] for line in folded.stdout.splitlines()[:2]]
                self.assertEqual(pre, post)

    # ---- mutation controls on the real folder --------------------------------

    def _build_folder(self, name, replacements):
        lv = bridge.link_vars()
        with open(os.path.join(ROOT, "src", "fold_constants.c")) as f:
            text = f.read()
        for old, new in replacements:
            self.assertIn(old, text, "mutation anchor vanished")
            text = text.replace(old, new, 1)
        src = os.path.join(self.tmp, name + "_fold_constants.c")
        with open(src, "w") as f:
            f.write(text)
        obj, exe = src[:-2] + ".o", os.path.join(self.tmp, name + "_fold_fn")
        flags = lv["CFLAGS"] + ["-I" + os.path.join(ROOT, "src")]
        out = run([lv["CC"]] + flags + ["-c", src, "-o", obj])
        self.assertEqual(out.returncode, 0, out.stderr)
        objs = [obj if o.endswith("/fold_constants.o") else o for o in lv["EXPORT_OBJS"]]
        out = run([lv["CC"]] + flags + ["-o", exe, "tests/production_bridge/fold_fn.c"]
                  + objs + lv["LDFLAGS"])
        self.assertEqual(out.returncode, 0, out.stderr)
        return exe

    def test_folder_mutations_are_rejected(self):
        mutations = {
            # Pre-#1286 behaviour: divide INT64_MIN by -1 in host C.
            "min_neg1_unguarded": [("if (b == 0 || (a == LLONG_MIN && b == -1)) return false;",
                                    "if (b == 0) return false;")],
            # Make the folder agree with the model by flooring: a wrong result.
            "floor_division": [("*out = op == TOKEN_SLASH ? a / b : a % b; return true;",
                                "{ long long q = a / b, r = a % b;"
                                " if (r != 0 && ((r < 0) != (b < 0))) { q -= 1; r += b; }"
                                " *out = op == TOKEN_SLASH ? q : r; } return true;")],
            # Fold a wrapped sum instead of refusing an unrepresentable one.
            "wrapping_add": [("if ((b > 0 && a > LLONG_MAX - b) || (b < 0 && a < LLONG_MIN - b)) return false;\n"
                              "            *out = a + b;",
                              "*out = (long long)((unsigned long long)a + (unsigned long long)b);")],
            # Fold a zero divisor to the VM's 0 rather than leaving it.
            "zero_divisor_folded": [("if (b == 0 || (a == LLONG_MIN && b == -1)) return false;",
                                     "if (b == 0) { *out = 0; return true; }\n"
                                     "            if (a == LLONG_MIN && b == -1) return false;")],
        }
        for name, repl in mutations.items():
            with self.subTest(mutation=name):
                exe = self._build_folder(name, repl)
                problems, _ = folder_problems(exe, os.path.join(self.tmp, "mut_" + name))
                self.assertNotEqual(problems, [], name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
