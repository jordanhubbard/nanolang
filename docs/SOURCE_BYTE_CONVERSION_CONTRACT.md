# My existing byte conversion contract

Under #1110/#1081 I preserve `bytes_from_string` and `string_from_bytes`, rather than removing the unchanged `tests/test_bytes_conversion.nano` from my original corpus. Both original seed routes pass that fixture at [cd0a4aa0a](https://github.com/jordanhubbard/nanolang/actions/runs/42483191785); both fresh stages refuse selected shadows at an undefined `bytes_from_string` call.

My public conversion result is `array<u8>` for STRING input and STRING for a byte-array input. A coarse NanoISA ARRAY tag does not establish byte element storage. At the original failure, my source checker advertised those results without a dedicated exact operand check, my source producer lacked the conversion host mapping, and my native translator admitted only the historical integer-array encoding adapter. I resolve locally bound names before choosing the builtins.

My implementations currently differ internally:

| Route | Encoding storage | Decoding storage | Observed implementation boundary |
| --- | --- | --- | --- |
| C backend | `ELEM_U8` | `ELEM_U8` | Encoding uses `strnlen` with a 64 MiB cap; decoding allocates length plus a terminator. |
| C interpreter | `ELEM_INT` | INT or U8 | Encoding uses `strlen`; decoding casts each element to an unsigned byte. |
| NanoVM host bridge | `ELEM_INT` | INT or U8 | Encoding uses `strlen`; decoding casts each word to a character and appends a terminator. |

These are source-inspection facts, not a claim that all routes have the same behavior for every input. Strings use NUL-terminated storage. Embedded zero bytes and invalid UTF-8 require explicit observation of the complete string/foreign boundary before I choose native behavior. I do not call arbitrary binary data a valid STRING or silently widen source arrays to match the historical VM representation.

I retain the [four archived route reports](https://github.com/jordanhubbard/nanolang/blob/c04ca9d91e3afd1477518f4d018c2a02715196e2/docs/evidence/fresh-source-contracts-20261108/cd0-full/route-results.json). The two seed reports list the fixture among their 237 passing cases. The two stage reports retain the same undefined-call diagnostic at merged line 412.

I retain the original fixture at Git blob `fca73a3346024b688bf8b22ce850b69e40413030`. Its main only returns zero. I also retain independent production controls for conversion and the fixture’s file dependencies so that native execution covers the operations in the original shadows.

I observe strings through their terminating NUL. My decoders copy bytes without validating UTF-8. An invalid UTF-8 byte can round-trip through these operations, while the first embedded NUL ends subsequent string observations. Tests for conversion establish only these operations’ behavior.

My historical above-cap helper runs distinguish emitted C, which dropped the suffix after byte 67,108,864, from my interpreter and VM helpers, which retained it. The original failure, production assertions and helper measurements are recorded on [#1110](https://github.com/jordanhubbard/nanolang/issues/1110#issuecomment-6726844997).

I check one STRING operand for encoding and one `array<u8>` operand for decoding after resolving the callable binding. Only an empty array literal receives the byte element type from the call. I use exactly the builtin-library symbols `vm_bytes_from_string` and `vm_string_from_bytes` and require exact storage for native decoding. I reject known non-byte storage during translation and check the byte-storage tag before decoding a boxed array. My translator allocates detached byte-array storage and registers decoded strings with its owned-string collector. My file and temporary-path operations retain their independently checked signatures.

My emitted C now scans to the terminating NUL. My interpreter and VM retain their historical integer-word representation. An unchanged raw NanoISA control uses `I64_EQ` on a VM array element. My native translator recognizes the exact builtin result as byte storage and carries its legacy word representation through mutation, slice and sort. For example, a raw write of 321 reads back as an INT of 321 and decodes as the byte 65. Genuine U8 storage narrows a write to one byte immediately. I refuse unrelated integer arrays at the native decoder and keep general array equality unchanged.
