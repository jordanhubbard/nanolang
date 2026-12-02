**Verdict: no blocking source defect found in the adapter. One low-severity saved-verdict defect, plus two things I can't confirm from the diff.**

**What checks out**
- **Scope:** The step calls `NativeShadowEmitter.run_command` directly with the exact `bin/nanoc_c tests/selfhost_shadow_emitter.nano -o <binary>` argv at 300 s. It bypasses `setUpClass`, so `nanoc_stage2` is not built, and no `check()` method runs. Both suite and release flags are hard-false.
- **Helper wiring:** Setting `NativeShadowEmitter.directory` before the call is enough for `run_command`. It uses `cls.directory` for `TMPDIR`, and the temp-dir prefix matches the original.
- **Timeout:** The Python-level 300 s timeout fires before the 7-minute step limit. The original process-group kill is reused.
- **Guards:** The four inputs are hashed before and after, and `guards_equal` is asserted after the JSON is written, so the verdict is saved before the step fails. The `finally` block also saves stdout and stderr on a nonzero exit.
- **Evidence:** The image is copied out and hashed before the temp directory goes away.
- **YAML:** The heredoc indentation and terminator are valid under `run: |`.
- **Path filter and branch list:** The added paths and branch cover the new inputs.
- **Roadmap entry:** It is correctly unchecked and keeps native36/emitter12/platform/release open.

**Defect: the saved verdict can say "passed" while the step failed**
- `factory_command_passed = True` is set inside the `with TemporaryDirectory` block.
- If temp-dir cleanup then raises, `except` records `exception`, but the `finally` block still computes `factory_command_passed` as true. The JSON ends up with both `exception` and `factory_command_passed: true`.
- The step still goes red, so this is not an acceptance hole. A later reader or checker of `original-factory.json` alone could be misled.
- Fix: set the flag after the `with` block exits, or compute it as `... and 'exception' not in state`.

**Minor and unverifiable from the diff**
- `ordinary_seconds=10` and the `NANO_SHADOW_TIMEOUT_SECONDS` absence assertion are recorded or asserted constants. They are not derived from, or exercised against, the helper. The shown helper is truncated before `check()`, so I can't confirm default10.
- `require-headroom.py before-original-factory` assumes that script accepts the new label. Your roadmap mentions an admission-only argument refusal, so if it whitelists labels, this call fails closed before the factory runs.
- A zero-length or non-executable image would still pass, because only `copy2` and the hash are checked. That is fine if you treat the image strictly as component evidence, as you stated.

I did not re-review the four typecheck hunks, per your note.
