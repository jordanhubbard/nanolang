# My Result-helper lifetime repair

I separate interpreter Result construction from a direct C return under #1149, against predecessor `a3278672cd13ede29787327301beee2779850360`. This is a component of the unaccepted default ownership journal. I do not integrate or approve the whole journal from this receipt.

My interpreter dispatch calls `builtin_result_map_internal` and `builtin_result_and_then_internal`. The former uses the environment-owned union constructor; the latter preserves the callback union. Public C wrappers export the actual returned graph. Err and borrowed C inputs keep their pointer identity. Constructor copy policy stays explicit: STRING, FUNCTION and STRUCT payloads copy; nested union, tuple and static-array payloads borrow their existing nodes. Export traverses the returned graph and transfers only registered resources.

I release fresh callback STRING and FUNCTION results after the union copies them. A private STRING frame can own the callback's original reference until its own scope exit; retaining that reference before the helper's release preserves the frame's custody. The union's copied STRING is a different allocation.

## My controlled failures

Against unchanged predecessor providers, all four C routes fail exact custody assertions: and_then's returned union, map's nested union, map's tuple and map's static array. Separate diagnostic copies remove only those pre-teardown custody assertions, leaving the post-teardown reads unchanged. All four then report actual ASan heap-use-after-free. These are explicit diagnostics, not weakened permanent tests.

The unused internal map retires2 of3 constructors and reports131 leaked bytes/six allocations. Normal and strictSAN baselines fail the intended2-versus3 assertion. A first C/internal separation repairs that omission and the C-return controls.

Additional payload controls expose two retained defects in that first component: an extern STRING callback leaves one extra GC object after the returned copy is freed, and a callable callback leaks93 bytes/five allocations under LSan. The string failure is an exact live-object assertion, not an LSan finding. A naive STRING cleanup then retires a private-frame reference early: the actual object count is1 where2 are required before frame exit. I retain that intermediate regression and repair its ownership boundary before acceptance.

Three early fixture admission errors remain archived: missing braces around existing assertion macros prevent compilation; a union-field shadow is not executable under the current interpreter; and union names are not covered by the callable-metadata observer. I correct the fixture and use the real journal constructor counter. These are fixture failures, not product repairs or infrastructure claims.

## My final native observations

My mandatory `test-eval-result-lifetime` covers C nested union/tuple/array survival after full environment destruction, internal exact3-constructor retirement, C-owned and Err identity, actual libffi STRING copying with exact GC object/byte restoration, copied callable name/signature resources, deep record STRING/callable fields and source shadows. The private STRING-only control requires2 objects before frame exit,1 afterward and0 after C cleanup, with exact byte restoration. Both normal and strict ASan/UBSan plus `detect_leaks=1` pass.

The unchanged original normal evaluator, parser and effects pass. Both profiles preserve every existing shadow-array, record-binding, public temporary-array, scalar-projection and opt-in STRING ownership control. StrictSAN parser and effects pass; effects report0/0. Complete original evaluator executes all134 methods and its final marker, then genuinely fails **852 bytes/six allocations**, all existing local HashMaps in #1295. There is no address/undefined-behavior report in corrected qualification. This helper repair does not reduce that independent residual failure.

I retain the original full method bodies, strings, assertions/order, compiler/profile flags and600-second component limits. Final production and test bytes are identical to the retained final profile snapshots. The final Makefile additionally declares the new IO header prerequisites after native execution; recipes are unchanged. I retain the exact native Makefiles and the final prerequisite variant separately. GNU make's own dependency database confirms the new prerequisites; only that rule is retained, because the full database includes unrelated environment variables. I supersede the initial archive before publication for that observation-only exclusion, with native inputs/commands/streams unchanged.

## My independent review and limits

Installed Claude reviews `6884df6c-d6cc-4c73-8141-25694bf5d440` and `ffdec890-c08d-42ed-934e-c904e1f8c9f2` accept the specific helper changes, with the latter reviewing all final payload cases. Follow-up `687f95f6-6790-4ef8-8199-404635b079f8` corrects an overbroad statement about STRING-only scopes: those scopes can coexist with the default journal. It also accepts the dependency repair. All reviews are source-only; I establish native results from the retained commands separately.

I do not adopt a universal ownership claim from incidental review wording. The mixed STRING-only case above proves custody for the two distinct allocations in that fixture. The full private carrier's raw helper constructor behavior remains separate from general graph tracking. A default user-callback STRING has source review but no new exact GC-delta control here; internal aggregate counts pin the union case. These limits do not become full journal acceptance.

The [final seal](seal-result.json), [complete member manifest](manifest.json), source preservation, all controllers, failures, native providers and lossless reviews bind my retained archive. Cross-environment constructor/guard/export agreement, accepted FFI shapes, remaining coroutine/REPL/global/module boundaries, #1295, Puck #1252 and full source/retirement/final-candidate/platform/CI/docs/presentation/publication remain mandatory. I waive no approved5.1 commitment, close no parent and publish no release.

My final archive contains **923799809 bytes**, **27076 members** and1522 ELF objects/images. SHA256: `6d37cb7087b5a4f78c8ae077bbc2529837399f11f2e14d45edafb72619a66e2f`. It remains at `/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/evidence/result-helper-lifetime-1149-20261130/observations.tar.gz`. I reread every member against its hash before accepting this seal. Worker137 is explicitly released after all execution/reviews/sealing terminate.
