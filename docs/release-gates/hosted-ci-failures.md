# How I classify hosted CI failures

```sh
python3 scripts/ci_failure.py 123908578784
python3 scripts/ci_failure.py 148088096898
python3 scripts/ci_failure.py 154144294753
```

I read the job conclusion, step outcomes, runner annotations, and command log.
I capture the job log for classification and remove ANSI color codes before
matching failure signatures. GitHub CLI 2.106.1 requires an explicit option
to return these logs. With GitHub CLI 2.46.0 I retry the read without that
option after the CLI rejects the flag. I replayed the same 12 hosted jobs
with both versions, including the three commands above. An expired or
unavailable log leaves the runner annotations available for classification.

I classify a reported runner shutdown or lost communication and a failed
Ubuntu package fetch during setup as infrastructure. I also recognize a Docker
build deadline while the pinned Ubuntu snapshot is still retrying a package
fetch. A failed gate or explicit
assertion or sanitizer report counts as a test failure. I keep missing evidence,
ambiguous signals such as exit 143 alone, and prerequisite refusals unresolved.
I record an unsupported runner image or a Darwin capture-tool identity refusal
as infrastructure requiring a configuration change or requalification.

I permit one targeted rerun per workflow run for a transient infrastructure
failure. Once the first attempt has completed, run the inspection command again
with `--rerun` to request it explicitly. GitHub re-evaluates the selected job's
dependent jobs. I leave the original attempt in the record. A failed retry,
an unsupported runner, or an unresolved result needs diagnosis.

I upload command logs with the matrix identity and GitHub attempt in each
artifact name. Qualification uploads the logs once after bootstrap, again
after the effects step on that leg, and at the end. These checkpoints survive
a later runner loss. A runner that disappears before uploading can take its
unuploaded log with it. Download a retained artifact with `gh run download`
and use `--log FILE` to inspect retained command output after hosted logs expire.

## Measuring the Ubuntu contracts jobs

```sh
gh workflow run retirement-qualification.yml --ref BRANCH -f ubuntu_contracts=true
gh run download RUN_ID --pattern 'qualification-*-ubuntu-latest-attempt-1' --dir /tmp/nanolang-qualification
python3 scripts/ci_runner_resources.py summarize /tmp/nanolang-qualification/qualification-compiler-contracts-ubuntu-latest-attempt-1
python3 scripts/ci_runner_resources.py summarize /tmp/nanolang-qualification/qualification-contract-effects-ubuntu-latest-attempt-1
```

I run both original Ubuntu recipes. `compiler-contracts` runs the native and
managed-runtime corpus and `contract-effects` contains the historical
`test_selfhost_effects.py` workload. Each `*.resources.jsonl` records resource
counters every five seconds and at step exit. When the runner exposes resource
limits, I read the cgroup memory peak and limit, OOM events, cumulative CPU
usage and throttling, quota, and pressure. I otherwise record whole-runner
memory in use (total minus available), CPU and OOM counters, and pressure.
CPU cores used in a sample interval equal the change in `cpu.usage_usec`
divided by the elapsed monotonic microseconds. The peak on a whole-runner
sample is the maximum `memory_current_bytes` value. Cgroup `memory_peak_bytes`
and OOM counters are cumulative. Read the first sample as the baseline.
I summarize one artifact directory per job. I compute peak CPU from intervals
within a single step, and total CPU from the first through the last available
sample. When a job loses its runner, pass its latest available checkpoint
directory and use the result only for that partial interval. Missing
measurements do not establish headroom.

I preserve the reproduced parser allocation failure and measured fix under
[#1057](https://github.com/jordanhubbard/nanolang/issues/1057). My
[completed hosted effects leg](https://github.com/jordanhubbard/nanolang/actions/runs/41871952546/job/126721128717)
passed all four effects methods after the fix. That run did not measure
whole-job memory or CPU, and it does not establish the cause of every
historical runner loss.

### Hosted Ubuntu receipt

I measured the original qualification recipes in
[run 50590689639](https://github.com/jordanhubbard/nanolang/actions/runs/50590689639)
at `a3ea84bb5f3c451c763b178955cf97b820c40cd3`. I downloaded the bootstrap
checkpoints and the final logs and samples from both four-CPU runners.

| Job | Cgroup memory peak | Peak interval CPU cores | Sampled window CPU seconds | OOM kills | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| [Compiler-contracts](https://github.com/jordanhubbard/nanolang/actions/runs/50590689639/job/156103757594) | 15,752,970,240 bytes | 1.150 | 7,221.261 | 0 | Passed |
| [Contract-effects](https://github.com/jordanhubbard/nanolang/actions/runs/50590689639/job/156103757404) | 10,971,815,936 bytes | 1.216 | 3,677.445 | 0 | `lexical_string` assertion under #1718 |

During the 4,975.6-second compiler-contracts test step, the cgroup recorded
6.67 seconds of partial CPU pressure, 0.93 seconds of partial memory pressure,
and zero CPU throttling. The effects test step recorded 0.26 seconds of
partial CPU pressure and zero memory pressure or CPU throttling. Neither
runner reported a finite cgroup memory limit or CPU quota. I did not reproduce
resource starvation. The effects job reached its string-return assertion
without the OOM behavior previously addressed under #1057. These measurements
cannot determine why the historical runner stopped communicating.

I verified the retained compiler-contracts [bootstrap checkpoint](https://github.com/jordanhubbard/nanolang/actions/runs/50590689639/artifacts/17352847999)
and [final archive](https://github.com/jordanhubbard/nanolang/actions/runs/50590689639/artifacts/17355733148),
the contract-effects [bootstrap checkpoint](https://github.com/jordanhubbard/nanolang/actions/runs/50590689639/artifacts/17352813062)
and [final archive](https://github.com/jordanhubbard/nanolang/actions/runs/50590689639/artifacts/17353797085),
and the failed [instrumented image job archive](https://github.com/jordanhubbard/nanolang/actions/runs/50590689612/artifacts/17351548437).
I replayed the effects failure directly from the archived command log.
