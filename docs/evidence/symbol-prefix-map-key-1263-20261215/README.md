# #1263 Symbol-prefix map-key refusal, localized on main (2026-12-15)

Base: `vteam/nanolang-work` at 320bbf0a, with `bin/nvm2c` rebuilt from that source
(`src/nanoisa/nvm2c.c` SHA256 `1dca4928105c67cb7a9e22393f25a18d24ee60a3c4731fd002b3ed703b02cf9b`).
The original `/var/tmp/nanolang-global-prefix-qualification-20261126-h_968d07` cohort does not exist on this host.
Its complete archive is still published at 8a56d685 (`docs/evidence/darwin-current-source-20261124/diagnostics/symbol-prefix-map-storage-refusal-linux-20261126`).
I take the exact module from PR #1302 (77cd8090), `tests/fixtures/late-map-key-storage/symbol-prefix.nvm.gz`,
and verify it again: 814560 bytes, SHA256 `a094d39de11b0351b5cfe8e416abb41550e8f9e8d8520ab5c5b795c52e436ae8`.

| Step | Command | Result |
| --- | --- | --- |
| VM runtime control | `timeout 60 bin/nano_vm symbol-prefix.nvm` | exit 0, stdout `SCOPE-COPY-OK\n`, empty stderr, 0.475 s |
| Current translation | `timeout 600 bin/nvm2c symbol-prefix.nvm -o out.c` | exit 1: `import 20 (vm_bytes_from_string) requires an exact builtin host ABI; nvm2c refuses CALL_EXTERN` (0.245 s) |
| Diagnostic, import skipped | `NVM2C_DIAG_SKIP_IMPORT_ABI=1 nvm2c_diag ...` | exit 1: `I cannot solve aggregate storage shape conversions: I cannot widen an exactly constrained string destination at nodes 442971/731307 (conversion 486726/731304)` (19.5 s) |
| + detach every STR/UNK HM key | `... NVM2C_DIAG_DETACH_MAP_KEY=1` | shape solve passes; a later phase refuses (`invalid shape ID` in ARR_LITERAL fn 0), an artifact of this broad diagnostic |
| + detach only fn 663 off 93 | `... NVM2C_DIAG_DETACH_ONLY_FN=663 NVM2C_DIAG_DETACH_ONLY_OFF=93` | shape solve passes; emission stops only at `CALL_EXTERN has no exact builtin host ABI` |
| Control: detach only fn 664 off 29 | same, 664/29 | the same shape refusal, nodes 442971/731307 |

`nanoisa dump`: function 663 is `tc_global_prefix_begin`. Offset 93 is
`LOAD_GLOBAL 18; LOAD_LOCAL 0; LOAD_LOCAL 2; ARR_GET; AGG_GET 0; LOAD_LOCAL 2; HM_SET`,
i.e. `(map_put prefix_index (at symbols i).name i)`. The earlier 1a-line trace (23c76344d2b)
reached the same site.

`diagnostic.patch` is the complete private diagnostic. It was compiled to `/tmp` and is not product source.
The product `src/nanoisa/nvm2c.c` is unchanged.

## Verdict

- **This is not a fixture defect.** The unchanged module verifies and runs in the current VM.
- **This is a demonstrated C translator defect** on main. At `src/nanoisa/nvm2c.c` (HM_* classification),
  a STR/UNK key's producer shape is typed exact STRING and equated with the map key. After the `Symbol.name`
  field gets inferred optional storage, that equation refuses. On the 1a line the same site reports
  STRING→OPTIONAL. On main it reports the widen-exact form because main's key path differs. Draft PR #1302 holds the reviewed repair for the 1a line.
- **A second, independent main-line gap:** the `vm_bytes_from_string` import has no nvm2c host ABI (see #1110).
- I hand both repairs to the C owner in #1626. `make test-symbol-prefix-map-key` keeps the VM control
  and an expected-failure translation test that flips when the repair lands.

## Not claimed

No C-seed native control was rerun here, because the source fixture is in the 8a56d685 archive, not this checkout.
None of these were established: native translation, the 24 reports, the five-route/paired comparison,
fresh-producer, platform or release acceptance. The 600/60/default-10 limits and stock sanitizer/link flags are unchanged.
