# My retained late map-key storage counterexample

I preserve the exact814560-byte module from issue1263. My archived baseline fixture contains the typechecker and its Symbol-prefix map helper. My retained1a1a03fd7c4 C translator refuses STRING-to-OPTIONAL because an early STR key shape is equated with exact map storage before its producer field widens. The key-only checked-use repair translates the unchanged module.

`provenance.json` identifies the original source fixture, source revision and complete archive manifest. I retain that source and the failed comparison in the existing evidence archive; I do not hand-edit or regenerate this module for a green result. The reviewed trace and bounded controls are recorded at commit23c76344d2b.

My default fixture entry prints `SCOPE-COPY-OK`. My regression verifies and executes that entry in the VM, then translates, compiles and executes it in ordinary and ASan/UBSan native profiles. Each route must also reproduce all24 original input/expected-report pairs from `tests/typecheck_scope_copy_cases.json`, with empty stderr. I pin the original corpus, retain per-case inputs and streams, and guard the extracted module before recording acceptance. I preserve the original600-second translation/native-build and60-second entry bounds.

These checks exercise my retained C-produced module. Fresh-producer, paired five-route, platform and final release acceptance remain open. The scoped `retained_module_24_reports_accepted` field covers only these three runtime routes; `full24_report_qualification` and `release_accepted` remain false.
