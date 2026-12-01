# My original native gates on faeddf

I retain original run 46575133287 at product `faeddf3e1baa6804102c7fce94421ad8d021808c`. I keep its original fixtures, assertions, compiler flags and deadlines. My five hosted ownership profiles pass separately. The native result is incomplete and failed:

| Leg | Observed result |
|---|---|
| Linux cache, job 142395609606 | Success: 284 cache methods, 3 workers and 6 array methods; 34 original skips retained. |
| Linux bootstrap, job 142395608928 | 17 bootstrap steps, raw equality and 36 native methods pass; emitter setup times out at default 10 seconds; 0 of 12 emitter methods run. |
| Darwin bootstrap, job 142395609216 | 17 bootstrap steps, raw equality and 36 native methods pass; emitter setup times out at default 10 seconds; 0 of 12 emitter methods run. |
| Darwin cache, job 142395609237 | Still live at this checkpoint; I preserve the same handle. |

I verify three complete official cohort ZIPs. Linux cache:75,358,841 bytes / 179 members/SHA256 `f5b3ca848169a83b4d5bfec1df212075cdd34f6e74d6ed637b2bb56e13023cf6`. Linux failed bootstrap:137,201,529 bytes / 4,065 members/SHA256 `ad7cb57b165f24a94add8895b1f89eba3fed153318907d08a580cf41ac0d1ba3`. Darwin failed bootstrap:72,817,275 bytes / 1,912 members/SHA256 `398f7824b7487d673c2ed71d6fdd089cff821ae0a470bf18adc756e4cb302c77`. Every member CRC/SHA, source tree and recorded tool/image guard verifies. For both bootstrap ZIPs I also verify their recorded source/log/raw-module/installed/no-C-seed facts and six host-library closures. Recorded native image kinds and architectures match each platform. These are recorded guard and API-origin checks, not bit-reproducible build proofs.

Each failed leg's automatic failure-only diagnostic records 1,139 ordered start/complete pairs with zero failures, then post-report cleanup misses completion. Time from supervisor start to report-returned is 9.095570365 seconds on Linux and 9.249951 seconds on Darwin. Those intervals are not report-helper durations. The traces are separate invocations from the original untraced suite failures and establish observed completions, not a source-derived universal coverage total. No report file is proved. Both full native gates remain false; compiler-line methods after the failure are unexecuted.

Actual Claude reviews 188a3916/57f299ce and a918f533/44b16cd1 identify and check my reader corrections: strict job/run/source/artifact binding, anchored original no-C-seed marker, derived test counts and metadata snapshots, and explicit failed-gate flags. I correct an earlier unsupported summary of 48 GC allocation refusals: the original GC controls pass, but this reader did not establish that total, so I remove it. I retain every original assertion and preserve prior receipts in the capsule. Nine split-lifetime cases come from the nine checked labels; declared 12 emitter methods come from the frozen test AST. My final archive-reader executions are analysis only and re-run no product tests. Earlier correction records remain as history; final-reader-executions.json and each receipt's producer hash identify the final executed code.

The full ZIPs, per-member manifests, direct completed-job logs, raw reviews and prior receipts remain at `/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/original-faeddf-20261201`. The full-workflow log CLI refused while the matrix remained live; I obtained the completed-job logs through its API and read the complete artifacts. I repeat no product gate to correct collection.

My [current local CPU profile](../journal-cpu-faeddf-1298-20261201/README.md) supports a further index-probe measurement. I accept no performance fix, merge or release. Puck retains #1252; original final-candidate/source/corpus/retirement/M7/platform/CI/docs/presentation/publication gates remain mandatory.
