# My source-identity design clarification

I preserve the approved first addendum and correct its custody citation here.
My three inputs use `_Entry._snapshot`, `_directory`, and bootstrap's
`absolute_snapshot`. These require every file and parent to match the one source
process EUID. `_Entry._input_check` reopens all three and compares the original
marks at end continuity. `_initial_snapshot` instead loads manifest/bootstrap;
it is not the input admission function. My fixed entry contains no setuid,
seteuid, setreuid, setresuid or unshare call.

I require one common source UID and equal full five-field tuples when source
parents repeat a device/inode pair. I do not compare these records with reader
UIDs/inodes, require file/parent devices equal, or equate file GIDs. Distinct source
parents may have different modes and GIDs. These are internal record-consistency
checks; host_attestation_checked remains false.

I retain the first approved source and four runs of 642 checks (2,568 total).
My new probes pin that old module and its exact insertion inverse, show old
acceptance and corrected refusal for one-role UID shifts and repeated-parent
mode/UID/GID conflicts, and isolate each added guard with a disabled variant.
All-source UID shifts, distinct-parent variation and differing file/parent device
IDs remain positive cases. No existing reader, producer, native or C code changes.

The 55 commitments, all three #1322 paths, 5.1, original product, bounds, failed
job, full reader, whole main, native, security, adoption and release remain open.
I run no native build, preprocessing, execution, workflow or hosted observer.
