# My explicit Git execution residual

I continue #1298 from 2b1327ba805d438d966d2ce82b7132e1bf4b0a25. I choose the ordered roadmap's record-only alternative. I do not constrain configuration, run a Git fixture, infer that a particular key executes for these commands, or qualify transitive tools. My current broad open-boundaries string stays in place. No runtime source is edited and no candidate has run.

I add git_configuration_execution inside repo_tree_execution. Its exact schema is:

```
kind: unqualified_git_configuration_execution
policy: record_only_no_key_policy
route_inventory: declared_source_routes_only
unowned_git_routes_present: true
configuration_policy_enforced: false
configuration_child_census_checked: false
transitive_execution_qualified: false
absence_of_configuration_execution_established: false
fingerprints_establish_execution_policy: false
configuration_keys_exported: false
configuration_values_exported: false
routes:
  - file: native_admission.py
    symbol: git
    argv0: /usr/bin/git
    root_process_owned: false
  - file: guard_commands.py
    symbol: PinnedCommands.check_output
    argv0: /usr/bin/git
    root_process_owned: false
  - file: main_git_context.py
    symbol: GitContext._query
    argv0: /usr/bin/git
    root_process_owned: true
```

These are declarations about three identified source routes, not observed invocation records or a complete dynamic/transitive route census. The adapter row selects only Git calls; its sysctl/vm_stat calls are outside this row. The configuration collector owns the root process, not a qualified census of descendants. The frozen guard's admitted source_guard invokes Git through that adapter; provider_bytes itself has no Git call. My static audit binds the actual frozen Git blob rather than attributing unrelated current-script calls to the frozen execution path. Fingerprints remain useful identity data and do not establish an execution policy. New data includes only fixed source identifiers and fixed argv0, never actual configuration keys, values, origins, HOME, credentials or environment contents.

Only observer_run.py and observer_entry.py may change runtime source. FixedRun.execution_residuals adds the fixed nested literal declaration as a keyword of its original return dict. I retain every old source row, digest predicate, false qualification flag and open-boundaries string. In _Entry._execution_residuals I extend the outer exact keyset by one and add a call to a new _git_configuration_execution method before the old whole-value comparison. That method independently validates exact dict/list/string/bool types, exact keys/values/order and the three fixed route rows. It checks every new mapping key is exact str before creating a set or indexing; it checks exact value string types before equality and uses bool identity. Unknown keys/rows, reordered/duplicated/missing rows, scalar aliases and subclass values refuse. Existing _exact_json(e) remains before envelope use; I do not retrofit old unrelated schema in this task.

I preserve byte-exact before images from the anchor. A structural whole-module inverse removes only the new producer keyword, consumer key/call/helper. It omits positions/comments/None fields and is not byte-identity or dominance proof. I retain a complete original/new call census keyed by line,column,canonical AST SHA and enclosing symbol. Two existing calls change AST syntax through the producer keyword/consumer keyset; I explicitly reconstruct their old forms, never count them as unchanged byte calls. Every other original expression, assertion, deadline, environment, argv and execution digest stays exact. Six native/provider execution pins and Puck C remain unchanged. My successor retains the96files/31code roles with no new IO/import/pure-library exclusions and all broader boundaries closed=False. Pure unchanged developer-scanner authoring/reproduction parses bytes only before candidate authorization; I use its exact canonical JSON encoder and inspect all site changes.

Actual restricted design approval precedes runtime edits. Complete implementation/source/harness/input review precedes one fresh no-retry four-mode fake/source/in-memory-JSON batch, 3.15.2/3.12.3 normal/-O,180seconds each. Selected definitions compile optimize0; no target module/loader/provider/native/owned child/signal or real Git command is executed. Trusted tooling interpreter/stdlib remain externally trusted and unsealed. I precheck selected-definition names/defaults/bases and explicit fake bindings, without claiming general attribute/behavior proof.

My finite checks execute selected producer/consumer methods over fake context/core/provider/run objects and real in-memory JSON. They independently compare the exact expected descriptor, reject mutations of each field/type/key/row/order, check callback traps on new foreign keys/values, and force agreement between a faulty producer and consumer peer so independent schema validation cannot be replaced by equality. Existing source-row digests/flags/order and open boundaries retain rejection controls. Real JSON roundtrip and source AST wiring check the nested envelope path without executing whole main. An old-source countermodel shows only the broad label exists, not a prior key policy. Static route checks bind native subprocess argv/timeout, guard COMMANDS/adapter binding, collector ARGV/owned_command, frozen source_guard SHA and call. They establish source declarations, not runtime execution or descendant coverage.

I preserve authoring/review/run failures. Independent source/receipt readback reconstructs inverses/call census/manifest/execution pins; classification/exclusion reproduction is separately credited to scanner authoring and child static checks. Actual results review, final source/stream sealing, roadmap/issue evidence, commit/pull-rebase/push/live synchronization follow. Full5.1/all55commitments33/20/1/1/allthree#1322/original9d/failed-provider/every original assertion/deadline/Puck/native/host/provider/tree/serializer/FD/security/platform/release remain intact and open. Fatal fallback adjudication and whole-main re-review are next, not resolved by this declaration.
