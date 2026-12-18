# #1145: declared module owner for nominal annotations (2026-12-18)

I record the evidence for binding nominal annotations under the declared
`module` owner (`bind_nominal_records` in `src/nominal_types.c`). The repair
landed with #1146 in `d6a84f40`. This entry adds the focused regression and the
original-decoder evidence.

Host: Linux 7.0.0-1014-aws x86_64, `cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0`.
`src/nominal_types.c` SHA256 `044ea07978906565c53051905c706d6c239f664bb7a103c2f94380aff6e31c45`.
Darwin was not available in this session, so I make no Darwin claim here.

## Original defect, retained

When I remove the declared-owner switch (`env->current_module = item->as.module_decl.name`),
`make test-declared-module-annotation-owner` fails on `nanoc_c` with the
original invalid C:

```
nl_payload.PayloadTable nvm2c_module__decode(int64_t count);
nl_payload.PayloadTable nvm2c_module__forward(nl_payload.PayloadTable table);
int64_t nvm2c_module__width(nl_payload.PayloadTable table);
nl_other.PayloadTable nvm2c_module__foreign(int64_t count);
```

With that mutation in place, the original translator's `src_nano/nvm2c/ownership.nano`
(`module nvm2c_ownership`) is also refused. At line 562, `(effects (at extensions.values i) ...)`
reports `I require the declared nominal record argument.`, because the imported
`read.Extension` alias is resolved under the inferred filename owner.

When I remove the restoration (`env->current_module = saved_owner`),
`make test-nominal-owner-context` aborts at the restored-pointer assertion.

## Focused regression

- `tests/test_nominal_owner_context.c` (`make test-nominal-owner-context`):
  binding under `nvm2c_module` while `env->current_module` is the inferred
  `module`. The borrowed pointer is restored after success, after a refusal
  (colliding foreign record) and when there is no declaration. The bound
  identity uses the declared owner hex (`6e766d32635f6d6f64756c65`).
- `tests/test_declared_module_annotation_owner.py`
  (`make test-declared-module-annotation-owner`): `module.nano` declares
  `module nvm2c_module` and forwards an imported `payload.PayloadTable`
  through a return, a parameter and an `array<payload.PayloadTable>` container,
  beside a distinct same-named `other.PayloadTable`. It prints `122` from:
  - `nanoc_c` native;
  - `nano_virt --emit-nvm` on `nano_vm`, and through `nvm2c` + `cc` native;
  - with `NANOLANG_SOURCE_COMPILER` set to a wrapper around
    `bin/nano_vm <seed>.nvm -- "$@" --emit-nvm` (seed from
    `bin/nano_virt src_nano/nanoc_v06.nano --emit-nvm`), the NanoLang
    producer's module on `nano_vm` and through `nvm2c` native.
  
  The distinct return, parameter and container cases refuse with their
  existing nominal diagnostics on both C producers and on the NanoLang
  producer. The private-function visibility control refuses with
  `E009 PRIVATE ACCESS`. Prior products are kept byte-for-byte, and nothing
  reaches `C compilation failed`.

## Original module decoder

I took the decoder from `feat/5.1-nanolang-translator` at
`d75f8c423e48e0d1a33e7b06060445695198ab6a`, all 19 files under
`src_nano/nvm2c/`. I drove it with a root program that calls
`m.decode_core []` and `m.table view 0`.

| File | SHA256 |
| --- | --- |
| `src_nano/nvm2c/module.nano` | `fe9eb5396df82b2345736c8a2860e6e058fedf70835d47729f8c43c280dcfebb` |
| `src_nano/nvm2c/payloads.nano` | `92c506921aee4020abaef27f07a8a8911a41cc40f8b0354950918458e9f381ae` |
| `src_nano/nvm2c/ownership.nano` | `4e6dab6e90a8ce5a230118c448b17be38be6f5b17d9f7ec491ab7e89a1437137` |
| driver | `049f2918cbe1a9c867ae3c7695f73a54d89aa6ebbee8012421e81d2d5ed9c31d` |

Results:

- `nanoc_c` native: published, prints `1` (empty-input status).
- `nano_virt --emit-nvm`: published; `nano_vm` prints `1`; `nvm2c` + `cc` native prints `1`.
- NanoLang producer: refused, with diagnostics I retain as they are. None of
  them concerns a nominal annotation:
  `[E0010] Argument 2 to '__nano_module_0_xor32': expected int, got u8 (container.nano:83:17)`,
  two `callback_scalar` u8-to-int arguments (`module.nano:154,159`) and an
  `array_set` element mismatch (`module.nano:373`). These belong to the
  U8-to-INT call-boundary work (#1104, #1004), not #1145.

## Other gates

`make check-fast`, `test-direct-call-record-identity`,
`test-return-record-identity`, `test-native-nominal-context`,
`test-cseed-single-letter-nominals` and `test-multi-nominal` pass, along with
`tests.test_parameter_nominal_metadata` and
`tests.test_nominal_record_array_contracts`. `test-file-nominal-module` cannot
run on this host because `clang` is not installed. I make no claim for it.

## Not covered

#1671: private imported records are accepted through qualified annotations.
This already happened without the owner change. #1142, #1001 and #976, full
ordinary authority and the release scope remain open.
