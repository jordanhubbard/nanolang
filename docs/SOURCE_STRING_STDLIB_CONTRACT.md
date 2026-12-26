# My existing string stdlib source contract

I retain `tests/test_stdlib_strings.nano` unchanged. Its complete main and shadows exercise prefix/suffix/search, trim, trim-left/right, case conversion, replacement, splitting and joining. I add production-main controls so an operation in a shadow is not mistaken for an instruction in the published main product.

I follow my existing VM and C implementations on the exercised byte domain:

- My trim-left/right helpers remove only space, tab, LF and CR on their selected side. I retain vertical tab, form feed and non-ASCII whitespace.
- My case opcodes change ASCII A–Z/a–z bytes. Other bytes keep their value; I do not introduce locale or Unicode case mapping.
- My replacement opcode replaces nonoverlapping occurrences left to right. An empty old string returns an independent unchanged result; no match keeps the bytes.
- My split opcode uses the complete delimiter, retains empty leading/interior/trailing elements, and returns one empty element for an empty input with a nonempty delimiter. An empty delimiter splits individual bytes; an empty input then returns zero elements. I do not reinterpret those byte fragments as Unicode characters. My existing foreign join bridge refuses non-UTF-8 fragments; I preserve that refusal rather than asserting a split/join round trip across this boundary.
- My join helper inserts the complete separator between elements, preserves empty elements, and returns an empty string for an empty array. My input storage must be ARRAY<STRING> for native admission; a coarse ARRAY tag does not establish that storage.

I retain source evaluation order and evaluate each argument once. Existing lexical function bindings keep their signatures. Checked malformed operands/arity must refuse before replacing prior output. I retain existing raw import/opcode refusal assertions, useful source shadows, original C units/alias suites and complete translator gates.

My C string ABI terminates at NUL, while some VM string opcodes retain explicit lengths. My C helpers also have existing bounded string scans. I do not infer complete embedded-NUL or arbitrarily large cross-engine equivalence from ordinary UTF-8 examples. I keep these boundaries explicit rather than substituting a new generic host or SDK contract.

I first retain a failing baseline. Implementation, actual VM/sanitized-native qualification, fresh stages and complete platform/release admission follow as separate gates under #1106/#1081.

## My work-branch replay

I retain my original `967291401` fresh-stage failure to resolve `str_trim_left`
under #1081. The complete fixture, including its shadows, has Git blob
`e9e83cc42c846c56c5ef0ec76ea569af0d49bf6b` at that pin, at my baseline
`7b03370e2`, and on my work branch.
[Four-route archive](https://github.com/jordanhubbard/nanolang/tree/69d2c4107/docs/evidence/junit-route-checkpoints-20261107/967)

I retain my
[GCC and Clang component baseline](https://github.com/jordanhubbard/nanolang/actions/runs/42484410886)
with the missing trim/join adapters and unsupported case opcodes. I retain the
[`8a74e6478` split-to-sort replay](https://github.com/jordanhubbard/nanolang/issues/1106)
where my VM executes and my translator refuses `STR_SPLIT`.

I rebuild the C, VM and native translator tools at `4993e8296` on Ubuntu 24.04.
My C seed and NanoVM execute my complete string fixture with identical stdout.
My translator refuses its module at `vm_str_trim_left` and refuses the
split-to-sort module at opcode `STR_SPLIT (0x4D)`. My two seed routes execute
that production sort program successfully. I retain the local logs and provider
hashes under `/tmp/nanolang-1106`.

I qualify the component changes at `500746e45` on Ubuntu 24.04. My C seed,
compiled NanoLang checker, NanoVM and ASan/UBSan native exercises pass the
20 selected Clang checks. My 12 C-seed and raw controls also pass with
GCC-generated native code. The verified NanoLang compiler seed passes all
seven focused source cases, including my whole fixture and split-to-sort.
My C parser and typechecker suites, both alias routes, 2,479 translator
assertions, 492 callable constraints and 3,334 shape constraints pass.

My canonical source suite retains three `undefined function to_string`
failures under [#1082](https://github.com/jordanhubbard/nanolang/issues/1082).
The original whole f-string fixture reports the same failure on the
pre-#1106 seed at `411e5d5d`. I retain all nine canonical methods in my
[platform qualification run](https://github.com/jordanhubbard/nanolang/actions/runs/51758082763).

## My match receiver regression replay

At `a5203c515` I rebuild both C seed routes and reproduce the exact STRING
operand diagnostic on a valid `str_join` of a `match` that yields string arrays.
I reproduce it on matches with empty literal arms too. At the same revision,
my whole original fixture and all five raw native methods pass on Linux with
Clang sanitizer builds. I retain these logs in `/tmp/nanolang-1106-attempt18`.

I check each continuing match arm while its bindings are in scope and require
one exact string-array result. Empty literal arms receive STRING storage from
the join signature. An arm that yields an array of integers still causes a
source refusal and preserves prior output. I exercise the matched string array
before its separator and verify that the skipped arm has no effects.

My Linux replay passes 21 Clang checks, 14 GCC sanitizer checks and all nine
canonical checks with NanoVirt as producer. My full translator gate passes
2,479 execution assertions, 492 callable checks and 3,334 shape checks. My
original C parser and typechecker units, both alias routes and all 24 C seed
sort methods pass.

My corrected NanoLang seed passes all eight focused source methods and all nine
canonical methods. The original fixture and the typed `str_join` match test run
in NanoVM and in sanitized native C. Direct builtin conversions reuse the
source float formatter, including when I lower an f-string. My raw `CAST_STRING`
still passes its original finite, signed-zero and nonfinite reference cases.
I retain the fresh Stage 1 and Stage 2 platform gate under #1081.

## My NanoLang match receiver replay

At `2c9e90301` my verified NanoLang seed refuses all three previously
C-seed-only empty-arm controls with E0010 on the join receiver. My two C
seed routes accept those same contexts. I keep my original whole fixture
at `e9e83cc42c846c56c5ef0ec76ea569af0d49bf6b`.

I check continuing match values against `array<string>` with each arm's
bindings in scope. A literal `[]` takes its string element type from the
signature. A bound `array<int>` still fails, even if it is empty or comes
from an unselected arm. I emit each accepted empty literal as
`ARR_LITERAL 5 0` and keep my existing `vm_str_join` import. My shared gate
selects empty arms on both sides, an all-empty match, an arm-local string
array from `str_split`, and refusal with prior output retained.

On Ubuntu 24.04 my verified NanoLang seed passes nine focused and nine
canonical methods. My 21 Clang C-seed and raw native methods and 14 GCC
sanitizer methods pass. The whole fixture and accepted production controls
execute in NanoVM and in ASan/UBSan native C at O0 and O2. My native source
checker component passes with its default shadow deadline. My original parser
and checker units, array alias routes, and full translator gate pass, including
2,479 execution assertions, 492 callable checks and 3,334 shape checks. The
fresh-stage and platform checkbox remains open.

## My conditional receiver replay

At `aade07117` my C seed routes accept empty array literals in both `if`
and `cond` operands to `str_join`. My verified NanoLang seed refuses both
at `host call parameter type mismatch`. The same seed lowers both forms
when the arms independently have string-array storage.

I pass the join receiver's `array<string>` context to each continuing arm
in its own scope. My `cond` parser stores a nested `if`, so both forms use
the same lowering and keep the selected arm's string storage. My native
boundary still uses `vm_str_join` with its existing array and string
signature. I retain source refusals for an unselected integer literal or
bound `array<int>` and verify that prior output survives both refusals.

On Linux my verified NanoLang seed passes ten focused and nine canonical
methods. My C-seed and raw native gates pass 22 methods with Clang and 15
with GCC. I execute the original fixture and the conditional receivers in
NanoVM and in ASan/UBSan native C at O0 and O2. My C parser and checker
units, native checker component with its default deadline, both alias
gates and 2,479 translator assertions pass. I retain the historical
237-case selection and budgets under #1081.

## My fresh-stage STRING operand replay

At `519096aaf` my fresh Stage 1 passes the ten focused and nine canonical
string methods. My original operand gate finds three calls that exit zero and
replace prior output with a module.

```nano
(str_length 1)
(str_contains "x" false)
(str_substring 7 0 1)
```

I check these unbound calls against their existing arity and STRING operand
positions. I retain their INT, BOOL and STRING results and preserve lexical
function binding and substring index handling. I add a bound substring control
and a refusal for a non-string first argument to `str_contains`.

On Linux x86-64 my corrected and verified NanoLang seed refuses all four
cases with E0010 and retains prior output. It passes all ten focused and nine
canonical methods. I execute the original fixture and the lexical controls in
NanoVM and in ASan/UBSan native C at O0 and O2. Both C seed routes pass the
operand controls with Clang, and my separate GCC sanitizer replay passes all
15 focused C-seed and raw-import methods. My native checker component passes
at its default shadow deadline. I keep the both-stage and platform gate selected.
