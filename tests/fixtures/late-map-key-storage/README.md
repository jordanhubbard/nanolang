# My retained late map-key storage counterexample

I preserve the exact814560-byte module from issue1263. My archived baseline fixture contains the typechecker and its Symbol-prefix map helper. At current1a1a03fd7c4, C translation refuses STRING-to-OPTIONAL because an early STR key shape is equated with exact map storage before its producer field widens. The key-only checked-use proposal translates the unchanged module.

`provenance.json` identifies the original source fixture, source revision and complete archive manifest. I retain that source and the failed comparison in the existing evidence archive; I do not hand-edit or regenerate this module for a green result. The reviewed trace and bounded controls are recorded at commit23c76344d2b.

My default fixture entry prints `SCOPE-COPY-OK`. The regression verifies and executes that entry in the current VM, then translates, compiles and executes it in ordinary and ASan/UBSan native profiles. It preserves the original600-second translation/native-build and60-second entry bounds. I retain absent-host metadata and do not provision replacement foreign libraries or invoke the external report arguments. This regression does not establish the original24-report, genuine-producer, platform or final release acceptance.
