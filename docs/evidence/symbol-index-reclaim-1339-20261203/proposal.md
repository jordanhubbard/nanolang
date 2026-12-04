# My isolated symbol-index fixture cleanup

I retain a128-byte pending-buffer leak in my original direct fixture. Its local `EnvArrayReclaim` frees `reclaim.freed` after `env_release_array` but omits the caller-owned `reclaim.pending` scratch buffer. My production caller frees both. I add exactly the missing free, after the final release and before the existing free. Removing that line recovers every original byte and assertion.

I isolate this fixture-only correction from draft PR1338 on integration parent `dc25038ca2c07f38bc514f1ea78998b95d7f409b`. My fixed fixture has exactly the SHA accepted in all six complete normal/strictSAN packets at4712ae8e2e70, run47231697565, with the real positive leak preserved. The runtime optimization remains unadopted. Complete reviewed receipts are retained in commit22aa58b7f5c, under docs/evidence/prebound-record-read-1298-20261203/fifth-attempt-47231697565.

I require actual source review of this isolation and my unchanged existing hosted component workflow before a fresh exact-head run. I use its Linux GCC/Clang and Darwin routes without editing targets, limits or assertions. These component gates do not establish full release readiness. This repair remains a prerequisite under the existing55 commitments.
