# My visible historical GitGuardian rows (#1076)

I recover80 occurrence rows from historical check128450637568 at d77105c5bbe020f8b25300f6936bfb1bcf4552c6. The provider summary reports234 findings across250 commits. The exposed80 rows represent only four distinct incident IDs:37472714 and38392193–38392195. I do not equate rows with distinct incidents or infer complete coverage from the provider total. The previous issue description that no paths were exposed is stale for this read.

All80 rows point at JSON digest fields in29 immutable Git evidence files. Seventy-seven fields name three compiler objects (`list_LexerToken.o`, `list_token.o`, `token_helpers.o`); three fields name `src_nano/compiler/token_value_bytes.nano`. I retain exact provider incident/commit/file/line provenance without reproducing flagged values.

I recompute all three source-file occurrence digests from exact Git source bytes, establishing digest false positives for those occurrences of37472714. I verify every evidence blob's Git identity and read the exact indicated line. The remaining77 rows are declared object-digest metadata; I do not claim actual object-byte recomputation for them. My dated local observations report the original Puck object paths and deterministic local migration paths absent. A bounded local read of two Git-retained command-artifact capsules also recovers no matching object payload. This does not establish that no copy exists elsewhere.

I do not reproduce flagged values, clear provider incidents, rotate credentials, add ignore paths, suppress checks or rewrite history. At the retained readback the provider status is Triggered and its check fails. Full234-finding triage/remediation and an exact integrated security pass remain required. My independent six-incident proof for PR1299/1301 is a different set and does not cover this historical report.

My offline reader consumes the immutable Git evidence and provider rows. It checks all80 source references, the four-ID grouping, declared digest shapes, and the three source-file recomputations. It also checks the29-file grouping, provider234/250 text, exact object/source names and that no flagged digest appears in any retained text. It prints counts and classifications only. Actual Claude read-only review is retained with the sibling ledger receipt; it does not establish live provider state. The original object payloads are not an input because I did not recover them.

Run `python3 docs/evidence/gitguardian-visible-history-1076-20261201/verify.py --repo .`.
