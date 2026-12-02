I found one definite blocking error in the workflow. I had no shell or file-read tool in this session, so I reviewed only the YAML and embedded Python you pasted. I did not re-verify the b73 helper hashes, the `qualify_original_map_pair.py` flags, the `instrument()` output, or the `setup-capture-assembler` action.

**Blocking: the evidence upload will silently drop `.test_output/`**

`actions/upload-artifact@v4` resolves to the latest 4.x, which excludes hidden files by default (`include-hidden-files: false`). Every evidence path lives under `.test_output/`, which is a hidden directory. That covers `result.json`, `phase-readback.json`, `cleanup-gc.json`, the stdout and stderr files, `clone-proof.json`, the identity files, the emitter and `capture-assembler-*`.

The `bin/*` and `lib/*` paths aren't hidden. The step therefore succeeds and `if-no-files-found: error` never fires, but the artifact holds only binaries and none of the diagnostic evidence. The run's stored output would be useless.

Fix: add this to the upload step.

```yaml
        with:
          include-hidden-files: true
```

I would also pin the action to a SHA, as you did for checkout, so the behaviour can't change under you.

**Checked and found no definite blockers:**
- YAML block-scalar indentation and heredoc terminators (`PY`, `PYRESTORE`, `PYCLONE`, `PYPROVIDERS`) are correct. No line inside `run.py` equals `PY`.
- The `.test_output/shadow-completion-diagnostic` directory is created before the restore step writes into it.
- The `gh api .../zip > file` pattern is valid and `actions: read` is sufficient for it.
- The restore step's `before['inputs_before']` key hardcodes `/home/runner/work/nanolang/nanolang`. That matches the repo name on hosted runners.
- The run.py ordering holds together. The seed hash is asserted against `observed-seed.sha256`, which the observer-build step writes. `before`/`after` identities are taken around the run, and the single-GC-row check is tied to `child_pid`.
- The `finally`-block `assert before==after` can mask the original exception. That is cosmetic, not blocking.

**Dependencies on the unverified items above** (not code errors I can assert):
- Stderr JSON prefixes must be compact, exactly `{"event":"cseed-shadow-phase"`.
- The instrumented source must emit `cseed-cleanup-gc`.
- `make bin/nanoc_c` must leave the other four providers byte-identical.

I left the old `EXPECTED_DERIVATIVE` mismatch and the missing hermetic release proof out of this review, as you asked. Qualification stays false.
