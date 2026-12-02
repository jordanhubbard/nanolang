Review of the `nl_cstr_substring` change and `tests/test_cstr_substring_bounds.py`: I found no correctness, overflow or ownership defects. I read the code only and ran nothing, so I haven't confirmed that the test passes or that the sanitizer baseline fails the way you describe.

**Production change (`src/runtime/nl_string.c:391-402`)**
- **Overflow:** At line 396 `start` is in `[0, slen)` after lines 394-395, so `slen - start` is in `[1, slen]` and cannot overflow. The old `start + len` overflowed for `start>=1` with `len=INT64_MAX`. The new form compares `len` against a value that cannot overflow, and `len` is positive at that point.
- **Allocation size:** After the clamp `len <= slen`, so `(size_t)len + 1` cannot wrap. `r[len]` indexes with an `int64_t` that is non-negative and in range.
- **Behaviour preserved:** Every in-range case gives the same result as before. Only the overflowing `start + len` cases change.
- **Failure contract:** The `malloc` failure path returns `strdup("")`, as before. If `strdup` also fails it returns NULL. That was already true and is outside this change. `src/eval/eval_string.c:83` handles NULL by returning `create_void()`.
- **Caller reach:** `eval_string.c:64-80` already rejects a negative `start` or `length`. The overflow was therefore reachable from the interpreter with any `start>=1` and a huge `length`.

**`tests/test_cstr_substring_bounds.py`**
- **Allocation hook:** `-Dmalloc=nano_cstr_test_malloc` applies only to the `nl_string.c` object. The substring function has a single `malloc`, so `fail_next` is consumed by exactly that call. The `strdup("")` fallback goes through libc, not the hook, so the fallback itself is not fault-injected. That matches the contract being tested.
- **Hook linkage:** The hook is defined in `bounds.c`, which is linked after `nl_string.c`, so it resolves. Using `INT64_MIN` and `INT64_MAX` literals needs `<stdint.h>`, which the test includes.
- **Case coverage:** The cases cover the signed extremes, exact and over-length slices, negative inputs, empty and NULL input, and UTF-8 byte slices. `{"abcdef",7,1,""}` and `INT64_MAX` as `start` hit the `start >= slen` branch.
- **Ownership checks:** The test confirms the result is a fresh allocation by checking `recovered != caller+1`, and that mutating it leaves `caller` unchanged. `free` is called on every result.
- **Build flags:** `-std=c11` works for `nl_string.c` because it defines `_POSIX_C_SOURCE 200809L` at line 5. The `bounds.c` file does not use `strdup`.

**Minor observations (none blocking)**
1. The hash guard includes the test file itself and covers files that don't change, so it only catches mutation during the run. That is fine as evidence, but it does not prove the library contains the fixed line.
2. Evidence goes to `.test_output/…` under the repo root by default, creating a new `run-*` directory on every run with no cleanup. Check that `.test_output` is gitignored.
3. The test never exercises the `strdup` failure path (NULL return). That is a pre-existing gap and consistent with your "no allocator policy change".
4. `INT64_MIN` as `start` and `len` is covered. A `len==1` boundary at `start==slen-1` is covered indirectly by `{"abcdef",5,INT64_MAX,"f"}`.

**`tests/test_eval_string_buffer_failures.c`**
It is unaffected. Its substring calls use `("left", 1, 2)` and expect `"ef"`. Line 25 expects `""` after a failed scratch allocation, and the allocation count at line 27 is `failures==2`. The Makefile at `Makefile.gnu:1782-1786` builds it with its own `-Dmalloc=nano_string_buffer_malloc` object, independent of the new test. The change adds no extra `malloc` call, so those assertions hold.

I have not approved anything for release, as instructed.