# My NanoCore integers versus my 64-bit machine words (#1286)

My NanoCore model (`formal/Semantics.v`) uses unbounded mathematical
integers (`Z`), floor division (`Z.div`, `Z.modulo`), and a partial big-step
`eval` that has no derivation for a zero divisor. My production routes use
signed 64-bit words. This document states exactly how the two relate. Before
this, my implementation-correspondence claims stopped at the #1287 F1
fragment, which excludes division and modulo. This document and its proofs
define what lies beyond that fragment.

I keep the NanoCore model as it is. This work does **not** revise the model:
no definition or theorem in `Syntax.v`, `Semantics.v`, `Typing.v` or the
#1287 bridge changes, and every original contract (`make -C formal check`,
`production-bridge-check`) is still required. When the model and the machine
disagree, that marks a boundary between them. It does not, on its own, show
that the shipped runtime is wrong. I keep the evidence from both sides.

## Three views of one operation

| View | Where | Add / sub / mul / neg | `a / b` | `a % b` | Zero divisor | `INT64_MIN / -1`, `INT64_MIN % -1` |
| --- | --- | --- | --- | --- | --- | --- |
| NanoCore model | `eval_arith_binop`, `Semantics.v` | exact `Z` (unbounded) | `Z.div` (floor) | `Z.modulo` (sign of divisor) | `None`; `eval` has no derivation | `2^63` (not a word), `0` |
| Machine word `m_*` | `src/nanovm/vm.c` `OP_ADD..OP_MOD`, `OP_I64_*`; `src/nanoisa/nvm2c.c` `emit_binop`, `emit_integer_division` | wrap modulo 2^64 | truncate toward zero (`Z.quot`) | sign of dividend (`Z.rem`) | result `0` | `INT64_MIN`, `0` |
| Defined C `c_*` | `src/fold_constants.c` (host constant folder) | only if the exact result is representable | truncate (C11 6.5.5) | sign of dividend | undefined, so the folder does not fold | undefined (C11 6.5.5p6), so the folder does not fold |

A word is representable when `INT64_MIN = -2^63 <= z <= 2^63 - 1 = INT64_MAX`
(`repr`). `wrap z` is the unique representable value congruent to `z` modulo
2^64 (the same `wrap` the #1287 bridge uses).

## The relation, proved in `formal/MachineInt.v`

Every theorem below is closed under the global context. I check this with
`make -C formal machine-int-check`, which also runs `coqchk`.

- **Overflow.** `m_add_exact_iff`, `m_sub_exact_iff`, `m_mul_exact_iff`:
  the machine result equals the mathematical result exactly when the
  mathematical result is representable. Otherwise the machine result is
  `wrap` of it (`wrap_congruent`), and the C folder must refuse.
  `m_neg_exact_iff`: for a representable `a`, negation is exact unless
  `a = INT64_MIN`, where the machine gives `INT64_MIN` (`m_neg_min`).
- **Representability of division.** `quot_repr`: for representable
  operands with `b <> 0`, excluding `(INT64_MIN, -1)`, the truncating
  quotient is representable. `rem_repr`: for `b <> 0` the remainder is
  always representable. `min_neg1_quot`: `INT64_MIN / -1` is the only
  quotient that is not representable. Its exact value is `2^63`; the machine
  gives `wrap 2^63 = INT64_MIN`, and C leaves it undefined. `min_neg1_rem`:
  the remainder is `0` in the model, `0` on the machine, and undefined in C.
  `m_div_wraps_quot`: for every representable pair with `b <> 0`, the machine
  quotient is the wrapped truncating quotient.
- **Floor versus truncation, both signs.** `floor_trunc_relation`: when
  `Z.rem a b` is zero or has the divisor's sign, `Z.div = Z.quot` and
  `Z.modulo = Z.rem`. Otherwise `Z.div = Z.quot - 1` and
  `Z.modulo = Z.rem + b`. `floor_trunc_differ_iff`: the two differ exactly
  when the division is inexact and `a * b < 0`.
- **Zero divisor.** `zero_divisor_boundary`: the model returns `None`, the C
  folder returns `None` (it does not fold), and the machine gives `0`.
  `no_eval_zero_divisor`: for `/` and `%`, NanoCore `eval` has no
  derivation for any literal `a` over `0`.
- **The bounded correspondence.** The `admitted` fragment is:
  representable operands; for add, sub and mul, a representable exact
  result; for div and mod, `b <> 0`, not `(INT64_MIN, -1)`, and
  `0 <= Z.rem a b * b`. `bounded_arith_correspondence` and
  `bounded_eval_correspondence` prove that on this fragment the NanoCore
  value, the machine word and the defined-C value are one and the same
  representable integer. `bounded_division_mismatch` covers representable,
  inexact, opposite-sign division outside the fragment: there the model is
  exactly one less (quotient) or one divisor more (remainder) than the
  machine, and the C value equals the machine value.

### Excluded and undefined cases, stated explicitly

| Case | Model | VM / native | Host C folder |
| --- | --- | --- | --- |
| `(-7) / 3`, `7 / (-3)` | `-3` | `-2` | folds `-2` |
| `(-7) % 3` | `2` | `-1` | folds `-1` |
| `7 % (-3)` | `-2` | `1` | folds `1` |
| `x / 0`, `x % 0` | no evaluation | `0` | does not fold |
| `INT64_MIN / -1` | `2^63` | `INT64_MIN` | does not fold (undefined behaviour) |
| `INT64_MIN % -1` | `0` | `0` | does not fold (undefined behaviour) |
| `INT64_MAX + 1`, `INT64_MIN - 1`, `INT64_MIN * -1`, `INT64_MAX * 2`, `-INT64_MIN` | exact `Z` | wrapped | does not fold (undefined behaviour) |

The C interpreter (`bin/nano`) and the C transpiler (`nanoc`) are outside
this statement. They are not the VM or nvm2c routes. I make no claim about
them here.

## Implementation repair versus model revision

- **Model revision: none.** NanoCore still uses floor division and still
  has no evaluation for a zero divisor. My test checks the exact `OpDiv` and
  `OpMod` lines of `Semantics.v`.
- **Implementation repair: `src/fold_constants.c`.** The folder used plain
  signed `long long` arithmetic. For `INT64_MIN / -1` it raised SIGFPE on
  x86-64. UBSan reports
  `division of -9223372036854775808 by -1 cannot be represented`, and the
  unrepaired folder exits with signal 8 on my boundary corpus. Its add, sub,
  mul and unary minus were also undefined on overflow. It now folds only
  what ISO C defines (`defined_int_binop`, plus a guard for `-INT64_MIN`).
  It leaves every other operation in the tree for the runtime, whose word
  semantics define it. No folded value that C defined has changed. The VM
  and nvm2c are unchanged. I did not change any runtime semantics to make
  them agree with the model.
- **Host tool repair: `tools/nanocore_ref/main.ml`.** My reference
  interpreter read integer literals as 63-bit OCaml `int`, so it could not
  read `INT64_MIN` or `INT64_MAX`. It now reads them as unbounded `Z`. This
  changes only the untrusted S-expression reader, not the extracted
  evaluator.

## Observed routes (`tests/test_machine_int_correspondence.py`)

I wrote a 24-case boundary table by hand: both signs, exact and inexact,
zero divisor, `INT64_MIN / -1`, `INT64_MIN % -1`, `INT64_MIN / 1`,
`INT64_MAX / -1`, every overflow edge, and negation. I cross-check the table
against Python's own integer rules.
`make -f Makefile.gnu test-machine-int-correspondence` then runs:

1. **Parser + constant folder.** `obj/production_bridge/fold_fn` runs the
   production lexer, parser, `fold_constants` and `nanocore_export_sexpr`,
   and prints the pre-fold and post-fold export. These are the exports I
   keep:

   ```text
   (-7)/3  pre  (ELam "_" TUnit (EBinOp OpDiv (EBinOp OpSub (EInt 0) (EInt 7)) (EInt 3)))
           post (ELam "_" TUnit (EInt -2))
   (-7)%3  pre  (ELam "_" TUnit (EBinOp OpMod (EBinOp OpSub (EInt 0) (EInt 7)) (EInt 3)))
           post (ELam "_" TUnit (EInt -1))
   ```

2. **Validation relative to my model.** The Coq-extracted NanoCore
   evaluator (`tools/nanocore_ref`) evaluates both exports. I accept only
   when both give the same representable value. For `(-7)/3` the pre export
   evaluates to `-3` and the post export to `-2`, so I refuse. For `(-7)%3`
   they give `2` and `-1`, so I refuse. I also refuse the `7 / -3` and
   `7 % -3` mirrors, every overflow, and the zero divisor.
3. **VM and native.** `nano_virt -> nano_vm` and `nvm2c -> cc -O1 ->
   native` run the same table with let-bound operands. Each output line
   must equal the hand-written word.
4. **Refusal controls.** The #1287 bridge checker rejects certificates for
   `(/ (- 0 7) 3)` and `(% (- 0 7) 3)`, because division is outside F1.
   `nano_virt` rejects bool operands to `/` and `%`. The folder leaves those
   operations unchanged.
5. **Mutation controls.** I rebuild the real folder four times, each with
   one defect: the unguarded `INT64_MIN / -1`, floor division that agrees
   with the model, a wrapping fold of an overflowing add, and zero divisors
   folded to the VM's `0`. Each must disagree with my table. I also check
   that a floor-dividing runtime table does not match the observed VM or
   native output.

`tests/test_optimizer.c` (in `test-units`) also checks, without the
toolchain, that the folder folds both signs of truncating division and
leaves undefined cases unfolded.

## Assumptions I keep explicit

- I do not prove that `vm.c`, nvm2c-generated C or `fold_constants.c`
  implement `m_*` or `c_*`. Each run observes them on my finite corpus.
  A passing finite corpus is not universal refinement.
- The production C lexer and parser, and the exporter that renders their
  AST, are trusted per run. They are not verified.
- The extracted evaluator depends on OCaml extraction, `zarith` and my
  untrusted S-expression reader.
- Native results depend on the host C compiler and the target. I observe
  them with the system `cc` at `-O1`.
- The 5.1 runtime-correctness, sanitizer, platform and release gates are
  still mandatory. This work does not replace them.
