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
under [#1081](https://github.com/jordanhubbard/nanolang/issues/1081). The complete
fixture, including its shadows, has Git blob `e9e83cc42c846c56c5ef0ec76ea569af0d49bf6b`
at that pin, at my baseline `7b03370e2`, and on my work branch. I retain my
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
