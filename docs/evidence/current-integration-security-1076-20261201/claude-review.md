# Review of the integration security receipt (#1076)

This is read-only. I read the README, `verify.py`, `summary.json`, `classification-summary.json` and `object-payloads.json`. I did not open `classification.json`, `provider-checks.json.gz`, any object payload, or `manifest.json`, and I executed nothing. The pass, the 20 heads, 5/7/8 split, 105 rows and 12/16/77 split are taken from your description plus what the code asserts, not from a run by me. No flagged value was printed.

## Byte proof

**The object proof is strong, and the arithmetic is consistent.**
- **What it establishes (`verify.py:45-46`, `38-40`).** For each compiler-object row it checks the packed payload's sha256 and length, decompresses only after that, checks the unpacked length, and then requires `sha256(object bytes) == the flagged digest`. It also requires ELF64 little-endian, type relocatable (1), machine 183 (AArch64), and the expected `<unit>.c` name inside the bytes. A digest that equals the hash of retained, well-formed object bytes is a digest of an artifact, not a credential.
- **Never executed.** The bytes are only hashed and gunzipped in memory, as the README states.
- **Arithmetic checks out.**
  - Packed sizes sum to 60,584.
  - The visible rows per PR in the table sum to 105 (6+6+3+6+1+1+2+80).
  - The 12 object occurrences fit 6 incidents across PR 1299 and 1301. The 16 source occurrences fit 13 across the component PRs plus 3 in PR 1068. The 77 historical fields are metadata only, as stated.
- **The source recomputation** pins the path `src_nano/compiler/token_value_bytes.nano` and checks the sha256 against Git bytes with blob-identity verification (`:47-48`, `:32-37`).

## Provider-check scope

- **Completeness per head.** Page counts, reported versus observed check counts, unique check identities, exactly one GitGuardian check per head, the `46505/gitguardian` producer binding, head equality with `pr-heads.json`, and the 5/7/8 split are all asserted. Success requires no visible rows. Neutral requires both the size-limit and skipped-scan phrases and is explicitly not success.
- **The table is consistent with the code:** five success, seven neutral, eight failure, and 18 versus 2 in the dated scope snapshot (the code pins 1040 and 1052 as the two outside).
- **The README does not call neutral security acceptance or the scope split a readiness score**, and says the provider cleared nothing.
- **Controls.** Three: a changed object, a neutral promoted to success, and a wrong producer. The README correctly lists only those. They do not cover missing pages, a head mismatch or tampered identities, so do not describe them as broad mutation coverage.

## Gaps and overclaims to fix before pushing

1. **Per-PR incident claims are asserted nowhere.** The README says the five component PRs point only at source-digest incident 37472714, PR 1299 and 1301 point at six incidents 42490735-42490740, and PR 1068 spans four incidents. The reader only checks global counts (10 values, 10 incidents, 6 payloads, 12/16/77). Add per-PR incident sets and a one-to-one incident-to-value mapping, as the earlier receipt's reader did.
2. **Visible rows versus provider-reported findings.** For PR 1068 the 234 findings are noted. For the other failing checks the reader does not compare the number of visible rows to the provider's reported count. If any report is truncated, "only 37472714" and the six-incident statements could be incomplete.
3. **The flagged-value scan is limited to this directory.** The earlier historical receipt directory has 64-hex strings in its retained files that I could not attribute (80 in its classification file, one in its provider-check file). Scan the ten flagged values across all of `docs/` and the READMEs.
4. **Native GitHub security observations are unverified by the reader.** The 404 on the code-scanning filter and the empty native secret-alert query are not read by `verify.py`. They also could reflect permissions rather than the absence of alerts. State them as observations only; the README already says they clear nothing.
5. **No capture timestamp** is visible in the README or summary, though it states open-PR and state claims. Add one, since PR heads and provider status change.
6. **The scope flag per PR is a captured input.** `current_release_in_prior_snapshot` is trusted as stored. Cross-checking it against the ledger refresh's snapshot would make the 18 and 2 claim independent.
7. **Committed binary payloads.** Six ELF objects (60 KB packed) in `docs/evidence` are retained for reproducibility. Confirm that is acceptable repo policy.

## Scope statement to keep

The receipt is an inventory and byte-proof for visible rows only. It clears no finding, does not cover the 234-finding historical report, and neither the integrated security pass nor the fixture-budget decision is enacted. The wording matches that, apart from the unverified per-PR claims above.
