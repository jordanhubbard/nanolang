# My control-tail implementation choices

I follow approved control-tail-plan.md. The five strengthened guards skip the
entire post-finalization validation/custody block on a prior primary, unclosed
owner or pending cancellation. Those paths raise through existing escalation;
no result loses a required passing assertion. A late pending ControllerInterrupted
may no longer carry the incidental secondary primary from the skipped validation
failure. Existing late-cancel/pending tests do not require that incidental primary;
my focused checker binds exact type/signum, manifest/cleanup and absence of result.
Strong preexisting primaries and actual owner references remain preserved.

After successful close, default handlers are restored. Later SIGTERM/SIGHUP can
terminate and SIGINT can raise KeyboardInterrupt; it is not a new deferred _receive
update on that closed owner. Unclosed owners retain installed handlers. I claim
only the recorded-state guard, and leave the future main/native signal aperture
unqualified in either case.

I retain native-controller.before-control-tail.py.txt byte-identical to Git8d4f0bea.
The red/green checker uses SourceFileLoader to load that exact .txt in this same
directory, retaining sibling import resolution. It is developer-only evidence.
Neither that snapshot nor the new focused checker is added to observer_paths.

control-tail-delta-generator.py.txt retains the exact existing private generator
used to rebuild the delta and pin JSON. The inverse implementation/baseline stay
unchanged. I mechanically refresh exactly four existing AFTER goldens and append
the held operation; I change the count label to20 and exempt no repaired function.
An independent readback verifies all19old BEFORE values,15unaffected operation
bodies, the exact five guard/live-indent source delta, full fc4dd1f4 byte/blob
reconstruction, and pin fields computed from the final delta bytes.

The first focused harness required manifest object identity. final_manifest is a
snapshot property; existing tests compare its value. I retain the initial failure
and synthetic diagnostic, use exact manifest equality, and continue to require
actual error.owner object identity and the exact concrete class saved before its
factory patch. This changes no runtime or original assertion.

The first affected-suite replay reaches the legacy held-data negative inverse
probe. Deliberately bypassing the whole inverse now fails at the changed held
tail's ValueError, before its older entire-prefix RuntimeError assertion. I keep
that failure and explicitly check the held-tail refusal. For the older whole-file
assertion I project ONLY held_writer_control back to its exact fc4 baseline in
that deliberately bypassed probe, leaving the repaired prefix unreconstructed.
The original entire-file assertion still must fail; its assertion AST is unchanged.
Normal source checks continue to use the complete20-operation exact inverse.
