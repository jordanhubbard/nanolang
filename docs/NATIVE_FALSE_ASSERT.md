# My native false-assertion and HALT contract

I recognize the immediate decoded pair `PUSH_BOOL 0; ASSERT` as terminal only
when ASSERT has no independent branch entry. The producer is a real executed
fallthrough instruction in the same basic block. I reset this small proof at
branch targets and skipped unreachable instructions. I do not infer it from
storage kinds, declarations, parameters or arbitrary conditions.

I retain normal assertion evaluation and failure behavior. NanoVM reports
`Assertion failed` when the assertion executes with a false condition. My
generated C aborts at the native invariant in the asserting function. Once the
proven assertion terminates a path, I skip its dead successor instructions.
An independent incoming branch resumes with its own recorded stack state.
Classification and native emission use the same boundary. Both source
producers use the false-assertion fallback for impossible union tags.

In an ordinary program, I propagate reachable `HALT` from a callee through
its callers and terminate the entry invocation. My native path runs frame
cleanup during that unwind. The callee's declared result type constrains
`RET`. On `HALT` I skip the caller's continuation, including consumption of
the call's result. The ordinary CLI uses the integer at the top of the VM
stack as the exit status, or zero when the top is absent or has another type.
An executed false assertion traps before a following `HALT` can run.

I run `make CC=/usr/bin/clang-21 test-native-false-assert` to compare my
NanoVM and strict ASan/UBSan native C paths. The caller checks the exact
float or string result and exits 99 on normal return. In the ten former
refusal cases, eight runs reach `HALT` and exit zero, and two trap at
`ASSERT`. I also check branch entry at `ASSERT` and independent entry at
its successor.

I still refuse a reachable `ROLL` in native translation. A verified fixture
reaches it through a branch entry at `ASSERT`. I name the unsupported
instruction, function, and offset and preserve the prior C output byte for
byte. With the same instruction after a proven false assertion, I emit
the assertion and the program traps there.

I track this gate under [#1868](https://github.com/jordanhubbard/nanolang/issues/1868).
My original guarded-match backstop exercises its own terminal edge under
[#981](https://github.com/jordanhubbard/nanolang/issues/981).

MAC: `task_d86843ef53d343bd8881dd419b072532`.
