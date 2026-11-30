#!/usr/bin/env python3
"""I capture the production optimizer's exports and explicit validator controls."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path


def prepare(producer, output):
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    guarded = ["src/fold_constants.c", "src/nanocore_export.c", "src/parser.c",
               "src/lexer.c", "src/typechecker.c", "src/nanolang.h",
               "tests/formal_constant_fold_bridge.c"]
    snapshot = lambda: {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                        for name in guarded}
    before_guards = snapshot()
    gate_files = ["Makefile.gnu", ".github/workflows/proofs.yml",
                  "tools/nanocore_ref/main.ml", "tools/nanocore_ref/Makefile",
                  "scripts/formal_bridge_cases.py", "scripts/run_formal_bridge_cases.sh",
                  "scripts/check_proofs_container.sh", "formal/Makefile",
                  "formal/check_assumptions.sh", "formal/check_extraction.sh",
                  "tests/test_proof_gate.py"]
    gate_files += [str(path.relative_to(root)) for pattern in ("*.v", "extracted/*.ml")
                   for path in sorted((root / "formal").glob(pattern))]
    gate_snapshot = lambda: {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                             for name in gate_files}
    before_gate_guards = gate_snapshot()
    producer_digest = hashlib.sha256(producer.read_bytes()).hexdigest()
    rows = []

    def case(name, text, status, stdout, fuel=10000, mode="pair", **metadata):
        assert re.fullmatch(r"[a-z0-9_-]+", name)
        (output / (name + ".input")).write_text(text)
        (output / (name + ".expected")).write_text(stdout)
        rows.append(dict(name=name, status=status, fuel=fuel, mode=mode, **metadata))

    samples = [
        ("add", "int", "(+ 40 2)", "42"),
        ("subtract", "int", "(- 5 17)", "-12"),
        ("multiply", "int", "(* -7 6)", "-42"),
        ("divide", "int", "(/ 42 7)", "6"),
        ("modulo", "int", "(% 43 7)", "1"),
        ("negate", "int", "(- 17)", "-17"),
        ("nested", "int", "(+ (* 6 7) (- 10 3))", "49"),
        ("not", "bool", "(not false)", "true"),
        ("and", "bool", "(and true false)", "false"),
        ("or", "bool", "(or false true)", "true"),
        ("bool_equal", "bool", "(== true false)", "false"),
        ("bool_unequal", "bool", "(!= true false)", "true"),
        ("less", "bool", "(< -7 2)", "true"),
        ("less_equal", "bool", "(<= 2 2)", "true"),
        ("greater", "bool", "(> 9 2)", "true"),
        ("greater_equal", "bool", "(>= 1 2)", "false"),
        ("int_equal", "bool", "(== -7 -7)", "true"),
        ("int_unequal", "bool", "(!= -7 3)", "true"),
    ]
    # I vary signed operands without invoking undefined signed overflow or the
    # model/production negative-division boundary.
    for index, (a, b) in enumerate([(-37, 19), (0, 0), (127, -9), (-1, -1), (901, 13)]):
        samples.append((f"signed_{index}", "int", f"(+ (* {a} 3) {b})", str(a * 3 + b)))
    for name, ty, expression, expected in samples:
        source = (f"fn model_value() -> {ty} {{ return {expression} }}\n"
                  f"shadow model_value {{ assert (== (model_value) {expected}) }}\n")
        result = subprocess.run([str(producer)], input=source.encode(),
                                capture_output=True, timeout=30, check=True)
        result.stdout = result.stdout.decode("utf-8")
        result.stderr = result.stderr.decode("utf-8")
        parts = result.stdout.splitlines()
        assert len(parts) == 2 and all(parts), (name, result.stdout)
        before, after = parts
        match = re.fullmatch(r"folds=(\d+)\n", result.stderr)
        assert match and int(match[1]) > 0 and before != after, (name, result.stderr)
        (output / (name + ".nano")).write_text(source)
        (output / (name + ".producer.stdout")).write_text(result.stdout)
        (output / (name + ".producer.stderr")).write_text(result.stderr)
        case(name, result.stdout, 0, "ACCEPT\n", production_folds=int(match[1]))
        # I corrupt the actual folded result, preserving the original source
        # export. Every successful production case must catch this mutation.
        if ty == "int":
            wrong = f"(EInt {int(expected) + 1})"
        else:
            wrong = "(EBool " + ("false" if expected == "true" else "true") + ")"
        case(name + "_corrupt", before + "\n" + wrong + "\n", 1, "REJECT\n",
             mutation_of=name)

    # I witness both values independently before accepting a designated
    # arithmetic mismatch. A stuck evaluation cannot stand in for Z semantics.
    signed = [("negative_division", "/", -7, 3, -2, -3),
              ("negative_remainder", "%", -7, 3, -1, 2),
              ("negative_divisor", "/", 7, -3, -2, -3),
              ("negative_modulus", "%", 7, -3, 1, -2),
              ("both_negative_division", "/", -7, -3, 2, 2),
              ("both_negative_remainder", "%", -7, -3, -1, -1)]
    for name, op, left, right, production_value, model_value in signed:
        expression, expected = f"({op} {left} {right})", str(production_value)
        source = (f"fn model_value() -> int {{ return {expression} }}\n"
                  f"shadow model_value {{ assert (== (model_value) {expected}) }}\n")
        result = subprocess.run([str(producer)], input=source.encode(),
                                capture_output=True, timeout=30, check=True)
        result.stdout = result.stdout.decode("utf-8")
        result.stderr = result.stderr.decode("utf-8")
        parts = result.stdout.splitlines()
        assert len(parts) == 2
        before, after = parts
        assert after == f"(EInt {production_value})", (name, after)
        assert before != after and re.fullmatch(r"folds=[1-9][0-9]*\n", result.stderr)
        (output / (name + ".nano")).write_text(source)
        (output / (name + ".producer.stdout")).write_text(result.stdout)
        (output / (name + ".producer.stderr")).write_text(result.stderr)
        differs = production_value != model_value
        case(name, result.stdout, int(differs), "REJECT\n" if differs else "ACCEPT\n",
             model_boundary=differs, signed_arithmetic=True)
        case(name + "_model", before + f"\n(EInt {model_value})\n", 0, "ACCEPT\n",
             arithmetic_witness_of=name)
        # The exact export assertion above pins the C fold. This check only
        # establishes that its captured literal parses/evaluates successfully.
        case(name + "_captured_literal", after + f"\n(EInt {production_value})\n", 0, "ACCEPT\n",
             captured_literal_of=name)

    # I typecheck these valid sources, then require the harness's specific
    # admission refusal, rather than counting parser/type errors as coverage.
    refusals = [("assert", "int", "assert true return (+ 40 2)", "42"),
                ("print", "int", '(println "hidden") return (+ 40 2)', "42"),
                ("let", "int", "let value: int = 1 return (+ value 41)", "42"),
                ("control_flow", "int", "if true { return 42 } return 42", "42"),
                ("call", "int", 'return (str_length "x")', "1"),
                ("float", "float", "return 1.5", "1.5"),
                ("string", "string", 'return "x"', '"x"')]
    admission = output / "admission"
    admission.mkdir()
    for name, ty, body, expected in refusals:
        source = (f"fn model_value() -> {ty} {{ {body} }}\n"
                  f"shadow model_value {{ assert (== (model_value) {expected}) }}\n")
        result = subprocess.run([str(producer)], input=source.encode(), capture_output=True, timeout=30)
        (admission / (name + ".nano")).write_text(source)
        (admission / (name + ".stdout")).write_bytes(result.stdout)
        (admission / (name + ".stderr")).write_bytes(result.stderr)
        (admission / (name + ".status")).write_text(str(result.returncode) + "\n")
        assert result.returncode == 2 and not result.stdout
        assert result.stderr == b"I require one return of a closed integer/boolean expression.\n", (name, result.stderr)

    controls = [
        ("empty_request", "", 2, ""),
        ("type_confusion", "(EInt 1)\n(EBool true)\n", 1, "REJECT\n"),
        ("string_spaces", '(EString "a b")\n(EString "ab")\n', 1, "REJECT\n"),
        ("string_equal", '(EString "a b")\n(EString "a b")\n', 0, "ACCEPT\n"),
        ("unit", "(EUnit)\n(EUnit)\n", 0, "ACCEPT\n"),
        ("short_circuit_and", '(EBinOp OpAnd (EBool false) (EVar "absent"))\n(EBool false)\n', 0, "ACCEPT\n"),
        ("short_circuit_or", '(EBinOp OpOr (EBool true) (EVar "absent"))\n(EBool true)\n', 0, "ACCEPT\n"),
        ("stuck", '(EVar "absent")\n(EVar "absent")\n', 1, "REJECT\n"),
        ("zero_divisor", "(EBinOp OpDiv (EInt 7) (EInt 0))\n(EInt 0)\n", 1, "REJECT\n"),
        ("nonscalar", "(EArray (EInt 1))\n(EArray (EInt 1))\n", 1, "REJECT\n"),
        ("large_exact", "(EInt 9223372036854775807)\n(EInt 9223372036854775807)\n", 0, "ACCEPT\n"),
        ("large_changed", "(EInt 9223372036854775807)\n(EInt 9223372036854775806)\n", 1, "REJECT\n"),
        ("missing_close", "(EInt 1\n(EInt 1)\n", 2, ""),
        ("missing_quote", '(EString "unterminated)', 2, ""),
        ("extra_close", "(EInt 1)\n(EInt 1))\n", 2, ""),
        ("extra_expression", "(EInt 1)\n(EInt 1)\n(EInt 1)\n", 2, ""),
        ("one_expression", "(EInt 1)\n", 2, ""),
    ]
    for name, text, status, stdout in controls:
        case(name, text, status, stdout, control=True)
    case("fuel_exhausted", "(EInt 1)\n(EInt 1)\n", 1, "REJECT\n", fuel=0, control=True)
    case("legacy_cli", "(EBinOp OpAdd (EInt 40) (EInt 2))\n", 0, "(VInt 42)\n", mode="reference")
    assert len(rows) == 83, "I require my complete validator corpus"
    assert len(refusals) == 7, "I require my complete admission corpus"
    assert before_guards == snapshot(), "I refuse changed implementation inputs"
    assert before_gate_guards == gate_snapshot(), "I refuse changed gate inputs"
    assert producer_digest == hashlib.sha256(producer.read_bytes()).hexdigest()
    shutil.copy2(producer, output / "producer")
    manifest = dict(producer_sha256=producer_digest, input_guards=before_guards,
                    gate_guards=before_gate_guards, admission_refusals=len(refusals),
                    source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                    production_cases=sum("production_folds" in row for row in rows),
                    corrupted_production_cases=sum("mutation_of" in row for row in rows),
                    production_model_boundaries=sum(row.get("model_boundary", False) for row in rows),
                    production_signed_agreements=sum(row.get("signed_arithmetic", False) and
                                                     not row.get("model_boundary", False) for row in rows),
                    arithmetic_witnesses=sum("arithmetic_witness_of" in row for row in rows),
                    captured_literal_controls=sum("captured_literal_of" in row for row in rows),
                    cases=rows, whole_compiler_verified=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "cases.tsv").write_text("".join(
        f"{r['name']}\t{r['status']}\t{r['fuel']}\t{r['mode']}\n" for r in rows))
    print(f"I retain {len(rows)} validator checks and {len(refusals)} production admission refusals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--producer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.producer.resolve(), args.output.resolve())
