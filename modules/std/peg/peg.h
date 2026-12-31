#ifndef NANOLANG_STD_PEG_H
#define NANOLANG_STD_PEG_H

#include <stdint.h>

#include "nanolang.h"

/* Compile a PEG pattern. Returns NULL on error. */
void* nl_peg_compile(const char* pattern);

/* Full match: returns 1 on match, 0 on no match, -1 on error. */
int64_t nl_peg_match(void* peg, const char* input);

/* I return copied captures from a fresh full match, an empty array on no
 * match/invalid input, or NULL on capture allocation failure. My companion
 * releases an unchanged capture array and its strings after a native copy. */
DynArray* nl_peg_captures(void* peg, const char* input);
bool nl_peg_captures__nano_array_release_v1(DynArray* captures);

/* Free compiled PEG. */
void nl_peg_free(void* peg);

#endif
