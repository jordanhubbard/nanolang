# My reserved function-definition policy

I share my C definition policy through `spec/reserved_builtin_names.json`.
My former 144-entry table excluded `map` and `reduce` through its
higher-order array-operation guard. My specification preserves the 142 names
that the former lookup reserved. Names such as `exp`, `str_trim`,
`array_pop` and `array_reverse` remain available for ordinary definitions.

I reject non-extern definitions with these exact names during source type
checking, before I publish output. Module-qualified identities follow my
existing binding rules. Local function values named `print` or `format` and
explicit extern declarations remain legal.

I check both generated tables with
`python3 scripts/gen_reserved_builtins.py --check`. My production checker
component exercises the definition diagnostic and the accepted cases. My
original print suite checks the diagnostic and preserves the bytes of prior
output on failure. My native consumer separately checks host capabilities
and the declared FFI ABI before admitting an import.
