# My held-writer integration closure

I continue the two unchecked held-writer source/data rows from 073a32a55d.
My already approved held-writer-contract.md and tick clarification govern this
work. I change no contract, deadline, classification, native admission or claim.

I remove the unapproved C-local two-second poll/read budget. read_byte performs
one blocking byte read, repeats only EINTR, and rejects EOF/short/wrong bytes.
The root still enforces all readiness/g/x/query/drain/cleanup deadlines, owns the
session/group and enforces the absolute 300-second cap. The writer emergency
alarm still arms only after g and cannot govern pre-g. I preserve the bounded
later_ns loop and bounded failure-path WNOHANG cleanup. This restores the
implementation to the already approved design; it creates no relaxed root gate.
I preprocess, compile and execute no C locally.

I strengthen my native-controller inverse to admit only its two held definitions,
with nothing after the final return. I lex C as source data, discard comments,
retain string literals, pin the reviewed token stream and check the actual
SIGALRM-default/alarm/ack, descriptor and later_ns/printed-after order. Corruption
controls cover comments replacing code, reordered operations, whitespace around
forbidden calls, wrong printed clocks and extra inverse-tail code. A token pin
establishes reviewed source identity, not C execution semantics.

I preserve all existing modeled scenarios and add explicit full-body failures:
extra/reordered retained refusal entries; late/overrun/insufficient-time absence
slots; absence-helper stderr and wrong rc; malformed/duplicate protocol;
late native notice; and stdout read_failed. I retain each intended cause,
ordinary-versus-strong classification, absence of authoritative guards and actual
forensic owner/streams. Raw slot models manipulate synthetic scheduling only;
I widen no controller bound or query policy. Separate typed freeze/record
corruptions validate schema refusal before indexing.

I run the affected body/data/build tests and the prior Python regression suites
in Python3.15/3.12/optimized3.15, then obtain actual restricted source review.
My GitHub issue and roadmap remain authoritative. All same-job native controls,
kernel/clock/CLOEXEC/race/cancellation, full main/import closure, independent
reader/CLI/workflow and whole-observer review gates remain open. I preserve all
55 commitments and all three #1322 paths in 5.1.
