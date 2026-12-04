# My held-writer closure review clarifications

My actual design/source-intent review approves restoring the existing contract,
not native use. I preserve its plan bytes and do not change the contract binding.
Actual restricted review must approve the final C source, token pin, inverse and
tests. That pin is derived from exactly that reviewed source and records source
identity only. I preprocess, compile and execute no C locally.

I remove the unused poll.h include. stop_owned_child retains its existing
2-second WNOHANG cleanup and 1ms sleeps; this is the contract's bounded C failure
cleanup, not a command-read timeout. The read-byte checks separately forbid
poll/POLL*/clock/read deadlines. later_ns retains its 1024-read finite bound.

My lexer rejects unknown/non-ASCII bytes, unterminated strings/comments and
unmodeled line continuations; it retains preprocessor newline boundaries. It
never interprets/preprocesses C. I require exact reviewed tokens and critical
order checks. Comment/dead-code and restored poll/read-timeout mutations refuse.
The native-controller inverse pins its exact two-definition tail, unique names
and final return, and rejects appended code, duplicate marker/definition and
inserted dead code.

I also qualify wrong refusal types/stamps/order, the existing mixed SZOMB/ESRCH
case, and pre/detached query clock-window boundaries. My new late queue notice
body model may fail earlier at the unchanged 10ms coverage guard; I retain its
actual late delivery stamp and add an isolated lifecycle mutation that targets
the separate x-receipt+1s rule. No earlier guard is disabled to reach a later one.
