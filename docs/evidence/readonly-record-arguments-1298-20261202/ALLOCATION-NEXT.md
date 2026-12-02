# My next allocation measurement

After stopping the read-only selector, I revisit the retained Darwin body sample from run46844944025. I verify the exact seed bytes e64cbf8fd0732a6cbc74d1bfc7cf23288ea45f8ff12ef15773038d56fde1705e and disassemble them as data with the recorded LLVM tool. I execute no retained binary and start no new native observation.

The same leaf-accounting algorithm as my earlier read-apple-stacks.py reconciles584 body samples. The100 allocator leaves whose nearest owned caller is allocate_struct_carrier split by return offset148/160/180 as1/50/49. The exact ARM64 disassembly has malloc calls immediately before those return addresses: record header, packed name storage, field value storage. Runtime/static function addresses differ by the constant0x8f8000 image slide. I retain the function disassembly and the source archive binding here; the full original sample and executable remain in the previously verified official CPU archive15587526412.

This localizes the sampled allocation sites. It measures neither allocation counts/bytes, exclusive CPU seconds, full-phase proportions nor benefit from another representation. Header-only changes do not target most of these sampled leaves. I choose no layout/ownership repair from this receipt. Existing copy, export, C-caller, destructor and original10-second acceptance requirements remain mandatory.
