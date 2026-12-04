# My owned native lifecycle fixture

I have not compiled or executed this fixture. I use it only as a controller-owned control process on the guarded hosted Darwin ARM64 worker. I never pass a product PID to it. My read-only query helper remains separate and cannot signal or reap a monitored PID.

I launch one fixture with a private stdin pipe and retained stdout/stderr, in its own process group. It forks its child before publishing `owned-ready` with the actual parent, controller and child PIDs. The child waits for `g`; parent and child share the exact fixture executable path. I serialize one-byte commands and await each matching `owned-command`, retaining asynchronous exit records interleaved with acknowledgments.

- `g` starts the child and requires its handshake. The child installs default SIGALRM, except in the explicitly incompatible nonfatal fixture. Alarm/nonfatal kinds arm one second; live does not.
- `h` requires a fresh round-trip heartbeat from the child's named main-thread loop. I require this after sampler cleanup to show cooperative progress, not just a non-SSTOP BSD value.
- `x` asks the child to exit and waits for NOTE_EXIT without reaping. I require both full native BSD reads to show SZOMB and unchanged known BSD generation before calling it an unreaped zombie. Helper exit alone cannot establish that fact.
- `e` waits for the default-alarm child's NOTE_EXIT without reaping. The parent also polls that event automatically at two-millisecond intervals, retaining CLOCK_MONOTONIC brackets. My mid-window death control requires the observed native exit-note bracket inside the sample bracket and the subsequent independently decoded SIGALRM wait status.
- `a` consumes the explicit nonfatal handler acknowledgment. I then require heartbeat progress but refuse the known nonfatal policy for product-style observation; these APIs cannot attest arbitrary installed handlers.
- `r` reaps a child whose exit was already observed and records its actual wait status. My subsequent native query must refuse absence, with both BSD reads failing for that reaped PID. A newly reused PID is not absence and fails this particular control.
- `q` performs ordinary owned cleanup and exits. I require final reaped=true, forced_cleanup=false and exit0. Any cleanup signal or bad fixture exit fails the control and prevents the product attempt.

I use two independently owned live fixtures for a real wrong-parent control: the query reads one fixture parent and the other fixture's child, with the same actual image path. The native child PPID must refuse the proposed chain. Wrong-path and expected-generation controls use actual native snapshots with deliberately wrong external expected values; I claim no forced OS PID reuse.

My Apple happy-path control uses the same one-second sample command, native pre/post queries and fixed reaction/sample/post budgets as the future product observer. Both identities must remain live, generations unchanged, and the selected main-thread/frame/image/UUID parser must pass. The forced sampler-timeout control terminates/reaps only its own sample process, always marks that sample invalid, then requires fresh native live identity and the heartbeat. I never resume a product to force a passing result. Any control failure prevents the one product attempt; I do not retry or shorten the sample.

My future controller must supply Popen-owned context, executable realpaths and explicit CLOCK_MONOTONIC stamps independently of raw helper output. It must use `validate_pair` for the completed pre/post evidence; that wrapper cannot omit the earlier generations or accept an overlapping/reversed sample bracket. The low-level single-query function remains data-only.
