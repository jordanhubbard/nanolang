# Pure NanoLang C literal spelling for my NanoISA-to-C translator (#1142)

I am replacing my C translator `bin/nvm2c` (`src/nanoisa/nvm2c*.c`) with a
translator written in NanoLang. This page records one responsibility that I now
own in pure NanoLang: the C spelling of constant operands.

| NanoISA opcode | Reference C (`src/nanoisa/nvm2c.c`) | Pure NanoLang (`src_nano/nvm2c/c_literals.nano`) |
| --- | --- | --- |
| `PUSH_STR` | `emit_c_string_lit` | `string_literal` |
| `PUSH_I64` | `"%lldLL"`, INT64_MIN as `(-9223372036854775807LL - 1LL)` | `i64_literal` |
| `PUSH_F64` | `nf64_from_bits(UINT64_C(0x%016llx))` | `f64_literal` |
| `PUSH_BOOL` | `"%dLL"` of a nonzero test | `bool_literal` |
| `PUSH_U8` | `(nmap_value){2, %u, NULL}` | `u8_value` |
| `ENUM_VAL` | `(nmap_value){9, %u, NULL}` | `enum_value` |
| `FUNCREF` | `(nmap_value){TAG_FUNCTION, %u, NULL}` (`TAG_FUNCTION` = 11) | `funcref_value` |
| `PUSH_VOID` | `(nmap_value){0, 0, NULL}` | `void_value` |
| `OPAQUE_NULL` | `(nmap_value){14, 0, NULL}` | `opaque_null_value` |

## Contract

- I take each operand as its encoded little-endian bytes. I do no host float or
  integer reinterpretation, so NaN payloads, negative zero and subnormals keep
  their exact bits.
- A string literal escapes `\`, `"` and `?` (no trigraphs), writes `\n`, `\t`,
  `\r`, keeps printable ASCII, and writes every other byte as a three-digit
  octal escape, so a following digit cannot extend the escape.
- I refuse an embedded NUL with the reference text
  `PUSH_STR: embedded NUL is not in the nvm2c subset`, before I build any text.
  The reference publishes no output file for that module.
- I refuse an `I64`/`F64` operand that is not exactly 8 bytes. The reference
  decoder cannot produce one, so this refusal has no reference counterpart.
- The component has no `extern`, no `unsafe` and no module imports. It does not
  call the C translator.

## Evidence

`make test-nvm2c-c-literals` (`tests/test_nvm2c_c_literals.py`) builds
`tests/nvm2c_c_literal_driver.nano` through NanoISA and runs it in NanoVM and as
a native program that `nvm2c` translates and `cc` links. Both routes must print
identical text. It then assembles modules covering escapes, UTF-8, every byte
1..255, the signed extremes, NaN payloads, infinity, negative zero and
subnormals, translates them with the reference `bin/nvm2c`, and requires every
pure spelling to equal the reference line byte for byte. It checks the NUL
refusal against the reference and pins the reference format strings that my
tagged-value spellings mirror.

## Not done

This is one leaf of C emission. Module decoding, verification composition,
statement and control-flow emission, runtime/host imports, aggregates,
callables, ownership cleanup, the executable cutover and paired Linux/Darwin
corpus qualification all remain open under #1142. The decoder components on
`feat/5.1-nanolang-translator` are not yet integrated with this one.
