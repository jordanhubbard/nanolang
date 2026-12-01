# My current integration security inventory (#1076)

My response files were written2026-12-01T15:44:22.687161Z through15:44:26.893721Z; later live state may differ. I inspect all20 captured open PR heads, including two later/infrastructure PRs outside the18-PR current-release subset in my retained scope snapshot. This is a security inventory, not a release-readiness score. I query all check-run pages at each captured head and retain their complete check identities plus the exact GitGuardian records, bound to app46505/gitguardian.

| PR | GitGuardian result | Visible rows | Current release snapshot |
| --- | --- | ---: | --- |
| #1301 | failure | 6 | yes |
| #1300 | success | 0 | yes |
| #1299 | failure | 6 | yes |
| #1297 | neutral | 0 | yes |
| #1176 | neutral | 0 | yes |
| #1168 | neutral | 0 | yes |
| #1144 | success | 0 | yes |
| #1143 | success | 0 | yes |
| #1141 | success | 0 | yes |
| #1132 | failure | 3 | yes |
| #1126 | neutral | 0 | yes |
| #1124 | failure | 6 | yes |
| #1122 | failure | 1 | yes |
| #1120 | failure | 1 | yes |
| #1111 | failure | 2 | yes |
| #1080 | success | 0 | yes |
| #1068 | failure | 80 | yes |
| #1052 | neutral | 0 | no |
| #1040 | neutral | 0 | no |
| #1035 | neutral | 0 | yes |

Five checks report success, eight fail and seven are neutral. Every neutral result explicitly says the PR exceeds its configured scan-size limit and the scan was skipped. That includes PR1168 and PR1297. A neutral result is not security acceptance. I change no scan limit, policy or check status.

My105 visible occurrence rows span ten incident IDs. I recompute16 source-file occurrences from exact Git bytes and12 object occurrences using six retained ELF64 ARM64 relocatable payloads. The six compressed payloads total60,584bytes and are independently readable here; no private object directory is needed. The reader hashes bytes, inspects ELF headers and checks the expected source-unit filename; it never loads or executes them. I newly reproduce no flagged digest values in this receipt’s text. Original upstream digest evidence remains unchanged.

Five failed component PRs (1111,1120,1122,1124,1132) point only at source-digest incident37472714. Runtime PR1299/1301 point at the six already identified compiler-object incidents42490735–42490740. PR1068 retains80 visible historical rows spanning four incidents;77 remain declared object-digest metadata because I did not recover those older objects. Its retained summary reports234 findings, which this inventory does not fully expose or clear. I do not infer that the remaining report contains only the visible incidents.

The seven smaller failing checks expose row counts equal to their reported finding counts; their visible incidents are exactly the verified source/object digests above. PR1068 exposes80 rows against its234 count, so it remains incomplete. The reader checks each per-PR incident set and one digest per incident.

The provider has not cleared any finding through this work. Complete report triage, remediation of any actual exposure, a complete integrated scan and an exact integrated security pass remain required. GitHub native security queries supply no substitute report: the GitGuardian code-scanning filter returns404/no analysis found, and the separately projected native secret-alert query returns no metadata rows. These are dated query observations and may depend on permissions; they do not determine that alerts are absent or clear the GitGuardian gate.

I retain two collection refusals: my first CLI invocation combined incompatible --slurp/--jq options, so I use full paginated JSON and filter locally; my first field classifier did not admit relative source paths, so I corrected path normalization while preserving exact byte checks. Neither refusal executes a product.

I follow the repository’s existing compressed command-artifact evidence convention for the six small payloads. Actual Claude reviewed the initial receipt and reader without opening the payloads or executing the reader. I add its requested per-PR/count, capture-date and scope checks and retain the review. My no-values claim is limited to new receipt text; I do not remove original digest fields or claim repository-wide absence.

I change no production source or original tests, deadline, repository setting, scan limit, issue state or fixture-budget decision. The broader historical234-finding contract and Puck1252 remain open. I refuse changed object bytes, promoting a skipped scan to success and a wrong check producer.

Run `python3 docs/evidence/current-integration-security-1076-20261201/verify.py --repo .` to reproduce the retained classifications without printing values.
