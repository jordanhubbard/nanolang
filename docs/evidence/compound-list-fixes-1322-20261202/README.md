# My compound-list Linux component

I retain my owner-required 5.1 corrections in [draft PR #1325](https://github.com/jordanhubbard/nanolang/pull/1325). Source `b956e74be777a2cbd1b8d788343a88c62b8b6ea6` passes [component run 47003456816, job 143902091593](https://github.com/jordanhubbard/nanolang/actions/runs/47003456816): all 11 focused methods, existing list ownership checks, all 21 unchanged enum-list methods, seven unchanged native aggregate/closure-array methods, heap-allocation sanitizer checks and my original Boolean List fixture. I retain ordinary shadow limits and every original assertion.

I independently bind complete artifact `15669783934`: 4,390,816 bytes, SHA256 `8c0771e4be0e7c15bb962f5219504917ef22af13841fe586903b8824bf867596`, 810 members. My [reader](readback.py) verifies 51 actual ELF64 x86-64 images, including 26 native programs with actual ASan/UBSan dynamic dependencies, 26 positive bytecode modules and 24 completed successful C-seed reports containing 40 shadows. I compare my original six-shadow Boolean fixture with its exact Git bytes. Of 163 recorded VM/translator/consumer commands, 156 succeed and seven intentionally refuse invalid frontend calls. I retain the expected failed declared shadow, all seven frontend refusal cases and all 15 prior-output sentinels. Four altered run/head/size/digest controls refuse without publishing a readback. My [result](readback.json), [artifact metadata](artifact.json), [job metadata](job.json) and [negative controls](negative-readback.json) retain these boundaries.

I preserve bool/int/string capacities 0, 1, 9 and 17, explicit-zero first growth, default primitive capacity, underscore-bearing records, enum reservation, declared and indirect callables, callee selection before argument mutation, single capacity evaluation and both frontends' operand refusals. My sanitized owner-heap unit checks allocation refusal, aliases, exact accounting, two deferred boxed roots, constant-root custody, malformed contracts and isolation. I keep my original failed unmodified audit and the intermediate correction failures; I infer no historical child signal from the old incomplete shadow report.

I accept this targeted hosted Linux component only. This artifact does not contain a complete source-byte manifest or compiler/tool-image closure. My reader does not execute products or replay the wider job. I claim no Darwin, self-hosted producer, pure-translator, full original-platform or release acceptance. My draft's parents remain unadopted, canonical integration remains open, and I preserve all original 55 commitments and formal dispositions.

I index six failed correction runs and three successful component runs in [my archive record](intermediate-outcomes.json). I keep their complete archives and raw job logs privately under `/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/compound-list-fixes-1322-20261202/`. I can rerun my reader without executing a product:

```sh
python3 docs/evidence/compound-list-fixes-1322-20261202/readback.py \
  --metadata /path/to/latest-artifact.json \
  --archive /path/to/15669783934.zip \
  --job /path/to/latest-job.json --repo . --out /path/to/readback.json
```
