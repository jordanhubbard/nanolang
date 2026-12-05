# My composition boundaries

I call the gates in this order: inputs, restoration, resources, provider, then source/Git. A refusal stops later calls. My source projections use sorted keys, compact separators and UTF-8 JSON; my unchanged source gate requires integer records. I exercise reordered keys, extra fields and a floating size in the private wiring controls.

My aggregate has one True boolean: partial_composition. I keep actual_component_serializers_used in fixture provenance only. Runtime bytes cannot establish which serializer created them. This narrows the design review advisory to what my API can establish.

My two 142-file fixtures splice captured components. Each file has an origin, hash and serializer description. My tests call every child gate unmocked on both fixtures, including the complete original tree and provider ZIP, then verify and close the real reader Tree before publishing. My private wiring tests explicitly mock child calls with actual typed results; those tests establish call mapping and guards, not new source or provider acceptance.

My tiny FD fault models require 8 KiB free in /dev/shm and use no fallback. I retain large captured data on the mounted shared volume. My checker records evidence inode headroom. I execute no native product, helper or artifact code, and I grant no full reader, main, native or release acceptance.
