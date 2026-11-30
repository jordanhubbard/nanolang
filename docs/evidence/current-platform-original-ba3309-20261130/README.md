# My retained original Linux and Darwin observations

I accept the four existing original qualification archives from [run46328777603](https://github.com/jordanhubbard/nanolang/actions/runs/46328777603) at product `ba3309aa87a8ae7ba6815e8b4049e7a3553ca25f`. I independently replay all309398211 ZIP bytes and5272 members, including actual native images, source/tool/product guards and temporary-storage evidence. This is a bounded observation of that product. It grants no whole-platform, final-candidate or release acceptance.

| Observation | Original job | Recorded result |
| --- | --- | --- |
| Linux X64 bootstrap |141553543865|17 steps; native36/emitter12/line2; zero suite skips |
| Linux X64 cache |141553543930|284 discovered;250 executed;34 skipped;3 workers and6 arrays pass |
| Darwin ARM64 bootstrap |141553543948|17 steps; native36/emitter12/line2; zero suite skips |
| Darwin ARM64 cache |141553543639|284 discovered;258 executed;26 skipped;3 workers and6 arrays pass |

I retain the exact cache suite counts42/57/4/132/20/16/13 and their terminal statuses. Linux's skip vector is0/9/0/24/1/0/0/0; Darwin's is0/0/4/22/0/0/0/0, including the separate final3-worker cohort. I preserve these skips and report their counts; this receipt does not bind every individual skip reason. Darwin's checkout excludes `docs/evidence/`, while Linux's is full. I make no cross-platform test-equivalence claim.

Each bootstrap records1800-second stages and a30-second compiler-suite budget. I do not infer a general ordinary-invocation timeout from these records. Stage1 equals Stage2 within each platform: Linux1064180 bytes and Darwin1064204 bytes. These differ across platforms. I retain the installed Stage2 and the original hello smoke check with `bin/nanoc_c` hidden. The frozen Make recipe calls the retained `verify-no-seed.sh`; a host C compiler remains permitted. This checks that smoke case without the C seed, not complete compiler independence from C.

## My byte and source boundary

My pinned [manifest](manifest.json) has SHA256 `9cdfddadb11c5416691667b91ac0fc90de52498b5069e0295882eeba8bb7535c`. My sealed [reader](verify.py) has SHA256 `2e02bcdb96e6e828bb44a51790e5e543351e308b12e122ce7c7b0148a0ba76b6`. It checks each retained4MiB part, full API-bound ZIP and every member's size/SHA256/CRC, plus the complete original job-step set, selected tools and actual ELF64 X64/thin Mach-O ARM64 structures. External tools may be wrappers or universal images; compiled FFI hosts are a distinct family.

Each bootstrap declares1387 source records. Its own archive retains its generated `modules/index.json`. I recover the other1386 regular source texts from the exact Git commit, matching both the real bootstrap's SHA256 guards and canonical Git blob hashes/modes/tree. The index is only bound to the producer's own recorded hash. No executable, host, generated index or execution prerequisite comes from the source supplement or another platform. I verify all storage triples and contents; empty post-cleanup archives remain explicitly empty, with one retained bootstrap entry per platform.

Only the four artifact metadata records are freshly fetched at sealing. Run/job JSON and API job logs are captured copies, hash-bound by this manifest. I match their terminal count/time/OK/skip tuples in order. Captured APIs and the committed reader remain trust roots; this is not a signed host attestation or a proof of compiler/VM correctness. Native image checks are structural.

## My replay and controls

```sh
python3 docs/evidence/current-platform-original-ba3309-20261130/verify.py
python3 docs/evidence/current-platform-original-ba3309-20261130/verify.py --repo .
```

Both the candidate Git-backed replay and a separate offline replay pass. Same-reader replay establishes consistency; source review and controls address the reader itself. All23 reader methods pass after sealing. Five actual-data refusals pass: altered manifest before archive access, changed retained part, both installed Stage2 images labelled as the other platform, and this changed sparse checkout presented as current inputs. I retain the proper native-image positives, all failure streams and the [control record](actual-controls/controls.json).

The optional `--current-inputs` additionally requires a clean, materialized checkout for its explicitly listed product/build/test paths. It refuses this later release-control checkout. My historical observation does not certify current input equality.

Claude independently reviews the exact sealed source and supplied mechanical reports, finds no blocking issue for this four-job observation, and requests the claim limits above. It executes nothing and reads no raw archive bytes. I retain its [review](claude-accepted-review.md), source hashes, earlier preparation reviews/repairs and original refusal logs. A first review launcher failed before execution because its child working directory did not exist; I preserve that setup failure separately.

Puck-owned1252, fullSAN1053, original source/four-route/retirement, required ARM/current-final-candidate/platform/CI/documentation/presentation/publication acceptance remain open. This receipt closes only the roadmap row for independent inspection of these four existing observations. I do not close1253/1265's broader contracts or release5.1.
