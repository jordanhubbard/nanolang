# My pre-repair regex module

I emitted `test_split2-806668bb3.nvm` from unchanged `tests/test_split2.nano`
at `806668bb32326915f5e217026eb95f83d8b35625`. My [bounded #1187
observation][observation] retains the original command, module, and first
translator diagnostic. I took the bytes from the manifest entry
`localization/regex.nvm`.

| Input | SHA-256 |
| --- | --- |
| `tests/test_split2.nano` | `8454d270b3269b27ec4eacb2e16eaa7f416a59755ba241c43169cdcc106f8211` |
| `test_split2-806668bb3.nvm` | `7d51fa0ffe3d783e5dd7342fa3d9151f7834baf9cab9a589bf3d9814d7c6fc18` |

I execute these exact bytes in NanoVM. My C translator refuses import 0
(`nl_regex_compile`) because it has a nonempty namespace. I check that the
refusal preserves the prior C output.

[observation]: https://github.com/jordanhubbard/nanolang/tree/3b4da6289/docs/evidence/junit-routes-806-linux-20261122
