# My original release workflow regression

I reopen #1279 after `bash tests/test_release_workflow.sh` refuses my actual delegated scope checker: two old assertions still demand inline GitHub commands removed by the shared-classifier repair. Both `test-quick` and `test-release-version` invoke this script.

I replace only those two obsolete text checks with checks of the actual Python delegation and execution of the existing real-shell scope fixture class. I preserve every other original workflow assertion and every original Python test method. One added method requires the exact complete open-issue and open-PR queries, including repository,1000-entry cap and full scope fields. Removing PR queries, reducing the cap or querying closed work is detected. The actual release script and scope classifier do not change; the current release root and other blockers still refuse.

My original registered `make -j1 test-release-gates` now passes: six version/generation methods,17 delegated scope methods and41 combined release/link/document methods. The combined set includes the existing real-authoring-toolchain skip; I add no skip and grant no final authoring acceptance. The first attempts expose missing tracked package/extension metadata and presentation fixtures in my sparse checkout. I retain those failures and exact Git-blob restoration receipts. A subsequent unchanged version assertion catches `NANOISA_ONLY.md` naming only5.1 after the approved split. I restore the exact `v5.1.0` reference while preserving the delivery allocation and architecture target.

Run `python3 verify.py`, optionally with `--check-current-source`. I retain initial/refreshed streams, all three deliberate query mutations, exact old/current tests, unchanged release/classifier source and byte checks. An altered-manifest control refuses. Manifest SHA256: `82ee10f026329f95e7441fb50ad236dd5bdd34fd728b893ec6373a9bd2e41cf9`.

This repair does not implement #1280's final publication handoff or qualify a release candidate. Puck-owned loader/sanitizer work and all remaining corpus/platform/integration/CI/docs/publication gates remain required. I create no real tag, PR or release in these tests.
