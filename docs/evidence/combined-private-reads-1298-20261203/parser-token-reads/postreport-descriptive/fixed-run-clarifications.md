# My fixed-run implementation decisions

I follow approved fixed-run-plan-v2.md and preserve both design reviews/plans.
I call prepare with keyword-only archive/metadata/job/output and pass the three
provider inputs through unchanged. My observer_run imports stdlib only and uses
only the actual passed bundle/core; it imports no sibling/bootstrap copy.
The sole executed run-module record must hold this exact FixedRun class; the
sole executed controller record must hold core. Loading through the enlarged
manifest exercises the actual AST scanner. Bootstrap remains data, not a scanned
code role. The launcher still must externally bind its executing bootstrap.

My only bootstrap change is the three-line forwarding method. The global fatal
policy, existing methods, scanner and six exec pins stay unchanged; the exact
removal inverse is compared with fixed-run-bootstrap-before.py.txt and actual
Git8ed5f7bc. The method accepts callables; my run body constructs its own closures
and exposes no stage/callback/output override. Every action has one boundary;
the body itself is not wrapped and no action starts another boundary.

I compare normalize(value)==B on both sides. Normalization uses allow_nan=False,
unique_object and a parse_constant refusal, then retains an independent JSON
value. Tuples become arrays; nonfinite values refuse. All published JSON uses
publication's insertion-order indentation/newline bytes and is independently
read back with an explicit0600/one-link/owned-regular mode check. O, C, R, D,
verified-bundle and its files directory are0700, checked after exclusive creation
and subsequently by identity/mode. The baseline/returned control documents may
retain admitted job/host/source identity, while the envelope omits raw environment
values, private state and arbitrary exceptions.

I publish each validated native result immediately in its own following action.
A later failure neither deletes nor rewrites that document; it cannot establish
a completed run alone. Each later action, including final publication/readback,
can refuse after an earlier document exists. The completed flag is set only after
clean final publication and post-action source custody; caller normal return must
still be established independently by the future trusted entry.

Resource refresh reads exactly source.root/admitted RUNNER_TEMP//tmp path order,
requiring the current environment to equal the admitted environment first. It
checks the original dynamic thresholds, not equality of fluctuating free counts.
I use statvfs.f_favail>1000 as a fail-closed observation floor, not a storage-health
or global APFS capacity claim. The actual frozen policy source is byte-compared
to product9d7ce352 before retention; the restricted reviewer cannot recompute it.
The1GiB RestoredFiles bound is module-level core.MAX_FILE, not a class attribute.

All source/model contexts and native calls in these controls are explicitly
modeled; actual process launches are forbidden and all exits are mocked. The
run result stays pending independent full readback and has no descriptive,
original-gate, cost, adoption or release acceptance. Native use still requires
the fixed trusted entry, full manifest/admission/reader and whole-main reviews,
remaining actual tool/config/SDK/resource checks and native qualification.

My first targeted run reached the original-source mutation control, then the test
caught its expected refusal inside a context which deliberately still held the
mutated input. Normal fixture teardown correctly refused custody a second time.
I retain that failure and move expected source/fatal exceptions outside the
fixture context, so teardown receives the actual primary instead of a fabricated
normal exit. I clear no fatal latch and weaken no source check. Every normal
fixture continues to verify disk custody at exit.

I found that prepared_unchanged does not revisit fixed-preparation/restore-intent.json.
I therefore snapshot and validate it explicitly against restored.evidence()'s
original plan, with complete=False/files={} and its exact root, and snapshot the
original retained resource JSON against the admitted resource document. Both are
0600/one-link owned regular files. I compare metadata/bytes/SHA before every
native control/product and final envelope, record both references, and model
post-live mutation of each preventing the next control and product. This fulfills
the approved intent-preservation requirement; I do not change prepare or restoration.

My new run body does not establish safety of every instruction inside its legacy
control dependencies. Source inspection found a remaining live-control tail issue:
finish_owned may return unclosed forensics with an existing primary, then
live_fixture_control calls prepared_unchanged (including Git) unconditionally
before _raise_control_error escalates. I retain fixed-run-live-tail-finding.json
as a source-path finding, not native reproduction, and put its targeted model/
reviewed repair before whole-main/native use on the roadmap. I leave the core
unchanged in this component's agreed scope and claim only the run body's own
between-action abort policy. The whole positive entry remains unapproved.

My first implementation review requests the planned full fatal matrix. I retain
its exact pre-correction source/test/receipts in fixed-run-before-review-index.json.
I add direct and suppressed-context actual private ownership failures before EVERY
independently enumerated fixed stage, one post-document fatal case, and exact
trace-to-boundary-entry equality. I preserve the existing ordinary before/after
matrix, real file/publication controls and source bodies. The run-body/bootstrap
code does not change. Whole-entry still must qualify actual nested native result
serialization and .test_output parent ownership/non-group/world-write; I record
these limits instead of presenting the tiny model dicts as full native shape proof.
