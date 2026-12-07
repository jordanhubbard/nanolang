# My bounded Apple sample status contract

I refine the implementation policy for my fixed `/usr/bin/sample CHILD 1 10
-file REPORT` command. My identity query helpers still require empty stderr.
My product compiler still retains ordinary stderr and complete phase records.
This contract changes no product300/10second deadline, pre/sample/post budget,
10mscoverage bound, image/identity/report grammar, provider guard or claim flag.

I require sample stdout length0. Before the native control I bind exactly the
singular spelling below. I construct the complete expected stderr as raw bytes
from the actual retained spawn argv: PID is canonical positive decimal ASCII
without sign or leading zero, appearing in both lines1and3; PATH is the exact
absolute filesystem argv bytes, without CR/LF/NUL. I do not realpath, decode,
strip, regex-match, tolerate split lines, or fold case/whitespace in this match.
The complete stderr bytes must equal this exact three-line concatenation, with
LF after every line. Prefix/suffix/substring matches never qualify.
Before spawn I check that PATH is absolute and CR/LF/NUL-free and that the full
expected stderr fits8192bytes. Otherwise I launch no sampler.

```
Sampling process PID for 1 second with 10 milliseconds of run time between samples
Sampling completed, processing symbols...
Sample analysis of process PID written to file PATH
```

The plural `1 seconds` form is refused by the native control and product alike.
I select no spelling from product output and never change it after a control.
An unsupported control spelling prevents the product attempt.

I enforce each8192byte status-stream limit inclusively in the live Pump
collector, before full-file reads. Byte8193 sets irreversible overflow refusal.
I retain only the contiguous first8192bytes, discard further bytes but count
them, and continue draining to real EOF or explicit owned cleanup. Overflow
records include retained bytes/count and total bytes; they are refused data.
I require normal exit status0 from my retained sampler child's owned reap,
distinct from signal termination. Any observer kill, signal, cleanup-driven or
pipe-close-driven termination is a forced action under forced_cleanup and
refuses even if the eventual exit status is0.

The sampler is a separate helper from my original compiler parent. Its
sampler_reap_observation_ns is its Pump terminal_ns: stamped immediately after
the owned Popen poll observes its exit, after both real EOFs and successful
finalizers. sample_end_ns equals that sampler_reap_observation_ns. Both pipes'
first_read_zero_ns <= eof_processing_complete_ns <= sample_end_ns, and
sample_end_ns - sample_start_ns <= 1_800_000_000. Missing, failed or late EOF/
finalization/reap refuses. This is a whole-helper upper-bound bracket, never a
physical-exit timestamp or a relative final-drain origin.

I retain a separate exact-schema `owned_sampler_status_v1` record, outside the
unchanged version2window. Its exact keys are kind, clock, label, sampler_pid,
target_pid, argv, sample_start_ns, sampler_reap_observation_ns, normal_exit,
returncode, forced_cleanup, pipes and expected_stderr_sha256. kind is
owned_sampler_status_v1, clock is CLOCK_MONOTONIC, label is the owned sampler
label, both PIDs are distinct positive integers, argv is the exact six-string
spawn argv, normal_exit is true, returncode is integer0 and forced_cleanup is
false. Timestamps are nonnegative integers. Integer excludes bool. Strings and
booleans are exact types; missing, extra or wrongly typed keys refuse.

pipes has exactly stdout and stderr. Each has exactly eof, first_read_zero_ns,
eof_processing_complete_ns, total_bytes, retained_bytes, raw_hex and sha256.
eof is true; timestamps are nonnegative integers; byte counts are nonnegative
integers <=8192 and equal the decoded byte length. raw_hex is canonical lowercase
hex (empty is allowed), sha256 is its lowercase64digit SHA256, and
expected_stderr_sha256 is the expected complete stderr's SHA256. The validator
requires first_read_zero_ns <= eof_processing_complete_ns <=
sampler_reap_observation_ns for both pipes and exact whole-byte status equality.
Against the final window it requires window.sample_start_ns ==
record.sample_start_ns and window.sample_end_ns ==
record.sampler_reap_observation_ns. These fields never alias the original
parent's window.reap_observation_ns.

The same Pump.tick loop drains parent and sampler and polls their owned process
states. No ordinary sampler Popen poll/wait/reap is permitted until BOTH real
EOFs and successful finalizers. The first poll returning a code supplies its
returncode, normal-exit/signaled interpretation and terminal_ns. Earlier reap,
kill or cleanup cannot qualify; it is retained as forced/refused data. I stamp
sample_start_ns before sampler spawn, so spawn latency is in the1800msbracket.
If it has not reaped by that live deadline, I mark irreversible refusal before
owned sampler cleanup; I never extend the bracket. sample_start_ns <
sample_end_ns <= post_start_ns. Sampler reads share the parent's existing drain
iteration timeline; they cannot interrupt its10msdrain/notice-poll coverage.

The version2 window's exit_notice_ns and reap_observation_ns belong to the
ORIGINAL compiler parent, not the sampler. They remain later than the sample/
post-query under the unchanged phase/window rules. I do not move that parent
notice before sample_end or use it to end the sample. The sampler needs no
independent NOTE_EXIT origin: no relative post-exit drain budget is derived
from its EOF-coupled reap. The original parent's independent NOTE_EXIT and2s
final-drain policy remain unchanged.

I validate status after sample_end_ns is stamped and before the post-identity
helper's post_start_ns. Status refusal goes directly to teardown.
Extra/missing/reordered/partial lines, any stdout, wrong PID/path/duration/
interval, other diagnostics or oversize output refuse observation. These lines
prove no liveness, sampling interval, duration, physical exit, CPU or cost fact;
my actual outer CLOCK_MONOTONIC brackets and independent identity checks remain
controlling. A timeout, cancellation or failed helper always refuses even if
its partial status text resembles an allowed prefix. The third line proves no
report existence, ownership, regular-file status or content. Separate report
custody, O_NOFOLLOW/fstat checks and report grammar remain required. I never
retry a refused sample.

I retain the old refused run47292514764/artifact15820990496 status streams and
archive SHA in retained-sample-status.json. They show empty stdout and this
three-line grammar for duration8seconds, PID4876 and that attempt's report path.
They do not establish the proposed singular1second spelling or future tool
behaviour. My fresh owned-fixture native happy-path control must execute the
exact1second command, satisfy this contract and all existing report/identity/
lifecycle controls before the single product attempt. An unsupported native
form refuses that control and prevents the product attempt; I do not accept
other forms by fallback or transfer the old observation's acceptance.

That control and the product execute in the same hosted job, using the identical
collector and validator code. I record the job/run/attempt identity, source-code
hashes, `/usr/bin/sample` realpath/size/SHA256 and OS/SDK versions before the
control and again before the product, require equality and retain both records.
A control from another job/tool/code/version cannot admit a product attempt.
The control records its observed spelling, which must be the pre-bound singular
form. A product deviation after a passing control refuses observation, consumes
the single attempt and triggers no retry, fallback or re-control.
The code hashes cover collector, validator, expected-byte builder and sampler
argv/spawn builder. The control retains argv, raw stdout/stderr and SHA256s,
plus the expected-stderr SHA256. Only target PID and report path differ between
its command construction and the product's command construction.

My required source/data qualification covers nonempty stdout; missing/extra/
reordered/partial lines; CRLF and missing final LF; wrong PID in either line
(including PID-prefix matches); wrong/suffixed/regex-special-character paths;
wrong duration/interval; plural or mixed spelling; inclusive8192 versus8193byte
collection; nonzero exit, timeout, cancellation and forced action despite an
allowed prefix; and late/missing EOF. I require control-singular/product-plural
refusal and control-plural refusal before any product-singular attempt. These
are qualification items, not native evidence from this design decision.
Qualification also covers an overlong expected path/status,8192byte nonmatching
body versus8193byte overflow, and overflow followed by early EOF with its full
total count and bounded retained prefix.
I also qualify missing/extra/bool-as-int sampler-record fields, terminal before
EOF, premature reap, end/reap mismatch, parent/sampler field collision,1800ms
versus1800ms+1ns, and invalid parent notice/supervisor ordering. These are data/
source qualification items; none is native evidence from this review.

I require actual restricted design review of this exact contract before binding
it into the controller. Whole-observer implementation review remains mandatory
before workflow installation or hosted execution. Native controls and artifact
readback remain mandatory before any descriptive packet can be accepted. All
cost/original-gate/adoption/release flags remain false.
