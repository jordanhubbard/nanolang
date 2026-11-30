#ifndef NANOLANG_STD_PEG_H
#define NANOLANG_STD_PEG_H

#include <stdint.h>

#include "nanolang.h"

/* Compile a PEG pattern. Returns NULL on error. */
void* nl_peg_compile(const char* pattern);

/* Full match: returns 1 on match, 0 on no match, -1 on error. */
int64_t nl_peg_match(void* peg, const char* input);

/* I return copied captures from a fresh full match, an empty array on no
 * match/invalid input, or NULL on capture allocation failure. Native copied
 * string ownership after successful return remains a runtime contract. */
DynArray* nl_peg_captures(void* peg, const char* input);
/* I release unique marked capture snapshots after foreign copying. Existing
 * C callers retain manual string cleanup followed by gc_release. */
bool nl_peg_captures__nano_array_release_v1(void *result);

/* Free compiled PEG. */
void nl_peg_free(void* peg);

#endif
