# My production AST / NanoCore / NanoISA bridge (#1287)

My first Coq/production validator (#1284, PR #1285) reasoned only about NanoCore
expressions that my C exporter had already produced. Here I make that trusted
boundary smaller for one bounded fragment, F1. I relate it explicitly to
NanoCore and to a NanoISA machine model. An extracted checker then ties those
three views to real artifacts from my production tools.

This does **not** verify my compiler. It does not waive any release gate.
Coq/Rocq remains my model authority.

## The fragment F1

```nano
fn NAME() -> T {
    let x1: T1 = e1
    ...
    let xn: Tn = en
    return e
}
```

- `T` and `Ti` are `int` or `bool`.
- Each `e` is one of:
  - a decimal literal in signed 64-bit range;
  - `true` or `false`;
  - an identifier bound by an earlier `let`;
  - `(op a b)`, where `op` is one of `+ - * == != < <= > >=`;
  - `(- a)` or `(not a)`.
- Everything else is outside F1, and every checker refuses it: division,
  modulo, `and`/`or`, strings, floats, calls, parameters, control flow,
  mutation, heap values, comments and FFI.

## The relation (formal/ProductionBridge.v)

| Concern | How I pin it |
| --- | --- |
| Operator identity | `pexpr` carries the production C `TokenType` ordinal. `tok_binop`/`tok_unop` map it to NanoCore operators and `bin_instr` maps it to NanoISA opcodes. `test_token_identity_matches_c_enum` compares the Coq token table with the compiled C enum. |
| Operand/evaluation order | `lower_expr` keeps the left operand first. `compile_expr` emits left code, then right code, then the operator. NanoCore `eval` threads the environment from left to right. |
| Binding identity | A production block `let` lowers to `ELet x e rest`, so later statements see `x`. Slot `k` is the `k`-th `let` (`compile_lets`). `agree` relates names, values and slots. |
| Result types | `ptype` and `lower_fun_typed` give NanoCore `has_type` with the declared result type. Int equality lowers to `I64_EQ`/`I64_NE` and bool equality to generic `EQ`/`NE`. |
| Output state | `zden_body_eval` evaluates from `ENil` back to `ENil`, so no binding escapes. `run_fun` requires a final `RET` with exactly one stack value. |
| Word arithmetic | The mathematical semantics `zden` refuses out-of-range results. The word semantics `wden` wraps, like `vm.c`. `ranged_words_agree` proves they agree inside the range. The checker refuses anything outside it; it does not assume agreement there. |
| Traps | Machine `step` traps on stack underflow, tag mismatch, an out-of-range `PUSH_I64` and a mid-body `RET`. |

Proved and closed under the global context (checked with
`make -C formal production-bridge-check`, which also runs `coqchk`):

- `lower_fun_typed`: F1 typing implies NanoCore typing of the lowered body.
- `zden_body_eval`: the F1 Z semantics implies NanoCore `eval ENil e ENil v`.
- `ranged_words_agree`: in-range Z results equal the wrapping word results.
- `compile_fun_correct`: my reference NanoISA lowering, run on my machine
  model, returns the word value.
- `fragment_refines`: the three results above combined.
- `check_certificate_sound`: when the checker accepts, all of the following
  hold:
  - the source parses to an F1 function;
  - the exporter text is exactly the rendering of its NanoCore lowering;
  - the code bytes decode exactly to its reference NanoISA lowering;
  - NanoCore and the machine agree on the value;
  - every observed VM/native line renders that value.
- Named negative examples: `refuses_unscoped_let_export`,
  `refuses_swapped_operands`, `refuses_wrong_slot`, `refuses_unknown_opcode`,
  `refuses_truncated_push`, `refuses_extra_stack_value`, `refuses_division`
  and `refuses_out_of_range_literal`. The positive example is
  `accepts_let_chain`.

## The certificate boundary

`tests/test_production_bridge.py` builds each certificate from real producers:

1. **source**: the function text, parsed by my Coq surface parser
   (`parse_fun`). The production C parser is not involved.
2. **export**: `obj/production_bridge/export_fn`, which is the production
   lexer, parser and `nanocore_export_sexpr`.
3. **code**: `bin/nano_virt --emit-nvm`, then
   `obj/production_bridge/code_fn`. That tool runs the production v2 container
   parse and the v1 bridge, then prints the function's bytes. My Coq `decode`
   decodes those bytes.
4. **observations**: `bin/nano_vm` stdout and the stdout of an
   `nvm2c`-generated native executable.

The checker (`obj/production_bridge/production-bridge-check`, extracted from
`check_verdict`) accepts only if every stage agrees. The exporter and lowering
are checked against an independent parse of the source text, not against each
other. Two reports from the same C code would prove nothing.

### What I still trust (not proved)

- **C parser vs my Coq parser**: each accepted certificate shows that the C
  exporter's AST rendering equals my parser's AST lowering for that program.
  It does not show the two parsers agree in general.
- **Container parse**: `nvm_v2_module_deserialize` and `nvm_v2_to_nvm_module`
  choose which bytes belong to `calc`, and I trust them for that.
- **VM and native code**: I compare their outputs on each run. I do not prove
  either of them refines my machine model.
- **Extraction**: I trust the OCaml extraction, the OCaml runtime, zarith
  (`Big_int_Z`) and file I/O. The committed extraction was generated with Coq
  8.18. Regenerate it with `make -C formal production-bridge-extract`.
- **Heap, strings, closures, FFI and services**: F1 has none of them. They need
  separate state models before any refinement claim.

## Mutation controls (real producers)

Each control rebuilds one real producer with a single defect, then requires
the checker to reject what it produces.

- **Exporter** (`src/nanocore_export.c`):
  - the pre-#1287 unscoped block `let`;
  - the `-` operator exported as `OpAdd`;
  - every `let` name replaced by `x`.
- **Lowering** (`src/nanovirt/codegen.c`):
  - `<` emitted as `I64_LE_S`;
  - int `==` emitted as generic `EQ`;
  - `-` emitted as `I64_ADD`.
- **Decoder** (extracted `production_bridge.ml`):
  - `0xC2` decoded as `IAdd`;
  - `LOAD_LOCAL` decoded as `IStore`.
- **Artifacts**:
  - a false VM observation;
  - signed 64-bit overflow (the VM wraps and prints a value, and I refuse it);
  - division, which is outside F1.

One planned control did not work. I swapped the operand-compilation lines in
`codegen.c`'s generic binary path, but the emitted bytes did not change. #1622
tracks finding which stage fixes the emitted order.

## Running it

```bash
make -f Makefile.gnu test-production-bridge   # builds tools, runs 10 tests (~1 min)
make -C formal production-bridge-check        # Coq theorems, assumption contract, coqchk
```

## Defect found and fixed

`emit_block` exported a block `let` as `(ESeq (ELet x v (EUnit)) rest)`, which
left `x` unbound in `rest`. Every multi-statement function with a `let`
therefore exported a NanoCore term that gets stuck. It now emits
`(ELet x v rest)`. `tests/test_nanocore.c` checks the exact text.
