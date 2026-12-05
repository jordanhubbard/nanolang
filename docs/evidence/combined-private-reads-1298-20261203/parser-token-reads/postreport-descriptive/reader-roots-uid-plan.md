# My input source-identity consistency addendum

I preserve the first approved root source and642-check/four-run2568
source/model evidence in before-UID snapshots. The approved first reader checks
individual file/parent UID agreement, but my separate counterexample changes
both UIDs in ONE input while leaving the other two at the original UID. It returns
root_schema_relations_match=True with sourceUIDs[2000,1000,1000]. All native/host
acceptance flags remainFalse; this is a pre-landing root consistency defect.

My fixed producer's _initial_snapshot requires every input file AND its parent
owner to equal the one os.geteuid(), and its single-thread startup and fixed code
perform no parent EUID transition. My reader must reject contradictory records
without using its OWN UID as evidence. I add one common source-UID requirement
across all three inputs. I also require repeated source parent(dev,ino) records to
carry the same full five-field tuple, rather than different mode/UID/GID claims.
I do NOT require file device equal parent device; a file mount can differ, and my
producer makes no such check. I do not require file GIDs equal parent GIDs or each
other. These remain shape/consistency checks on captured source-host DATA, not
host attestation, process proof or comparison with downloaded metadata.

I add old-source acceptance/new-source refusal probes for the one-role UID shift
and repeated-parent mode/GID contradiction. A shift of ALL input/parent UIDs still
passes and leaves host_attestation_checkedFalse; distinct parent identities with
consistent common source UID may legitimately have different mode/GID tuples.
I pin the old root module and require its exact byte inverse after the added
consistency guards. The rest of the producer schemas, pending frontiers, flags,
package pins, API and all existing protected code remain unchanged.

I seek actual restricted approval of this design before runtime edits, then four
mode source/model replay and corrected source review. The earlier approval remains
historical. All55commitments/allthree#1322paths5.1/originalproduct/bounds/failedjob,
full-reader/whole-main/native/security/adoption/release stay open. No native build,
preprocess/execution, workflow install or hosted dispatch occurs.
