# My original Linux gates at source4b0d

I independently verify both original Linux jobs from run46533905950 at production source `4b0d1daf6a387ce8bfb1dd855e648ec0cf4f2e29`. I execute no product during this readback and rerun no gate.

| Gate | Job | Artifact | Bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| Bootstrap/native | 142254707775 | 15437220446 | 127677151 | `5bec98696a1ade606f685fdd99a34fa092eda97cc9cb0fabf633d158fb83e8e8` |
| Cache/worker | 142254707736 | 15433529543 | 75345690 | `966803d8833ab2c7ab4dde6273c6b504fcdf5ef3dcb01f710dc701828202f652` |

I retain both complete ZIPs privately:203,022,841bytes,3,471 unique/safe members across the pair. I verify API digests/sizes/source/job-success records, full ZIP CRCs, every member SHA-256, exact complete Git source-tree metadata, unchanged before/after selected tool/image maps and their actual retained bytes. Every selected image is ELF64 x86-64. I preserve all member manifests here.

My bootstrap receipt verifies all17 original steps and log digests at1800/30, byte-identical raw Stage1/Stage2 modules, the installed Stage2 image, and the no-C-seed probe. All1,389 recorded source hashes match1,388 canonical Git blobs plus the retained generated module index. All six actual host-library closures match the receipt and ELF64 x86-64 architecture. All36 original native tests,12 emitter tests and both compiler-line methods pass without skips. I compare the six original native test sources to frozen6e09, preserving their methods, assertions and setup bounds.

My cache groups report284 methods with34 existing skips, plus3 worker methods and6 array-regression methods. The original full42-method bytecode suite remains intact. Both legs also retain the mandatory9 input/frame split-lifetime cases,12 normal/sanitized GC working-set epochs,8 growth-boundary reports and48 allocation-refusal witnesses; the reader checks the original GC assertion sources against their retained base. These checks do not replace my known current loader SAN failure under #1252.

The two `verify_linux_*.py` readers bind the immutable source/artifact IDs. I adapt only those IDs from my earlier complete original-cohort reader, retain all original assertions, and run both readers successfully. To rerun, supply a root containing the named complete ZIPs and API/job metadata and a repository containing the pinned Git objects: `python3 verify_linux_bootstrap.py --root /retained/root --repo /repo`, then the analogous cache reader. The local retained root is the fleet-volume `nanolang/evidence/compact-original-4b0d-20261130` directory. Selected terminal logs and bootstrap/source identities are included here; full job logs remain beside the archives.

I establish the original Linux gates for this production source. Darwin emitter setup still fails at default10, Darwin cache remains live, the cleanup observer is diagnostic-only, #1252 remains owner-held, and canonical/final release scope and publication gates stay open. I change no source, fixture, method, assertion, timeout, approved delivery split or issue disposition.
