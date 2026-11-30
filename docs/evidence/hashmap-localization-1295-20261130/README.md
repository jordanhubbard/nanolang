# My local interpreter HashMap leak localization

At d5c13c6da536fd8d4c87cbc723875126aff72ae8 I independently run each unchanged original method without the fatal-match child. Both complete all assertions normally. Under real leak-enabled ASan/UBSan, operations completes its assertions then reports428 bytes/four allocations; has/remove completes then reports424 bytes/two allocations. Neither reports an address/undefined-behavior error. These are genuine product leaks independent of the fatal-child harness failure.

The NanoLang functions return scalar results; the map handles remain local. I do not classify these as missing C-caller result cleanup. Issue #1295 owns constructor-proven cleanup with alias, return, global, C-input and key/value-output controls. No implementation repair or full-suite acceptance is established here.

My manifest binds the permanent10,337,507-byte archive, both actual ARM64 observer images, driver source, exact argv and all streams. The observations reuse the qualified normal/SAN source/object profiles in the preceding literal-call receipt and retain their source guards. My component deadline remains600 seconds. This localization closes no release gate.
