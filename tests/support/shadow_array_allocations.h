#ifndef NANO_TEST_SHADOW_ARRAY_ALLOCATIONS_H
#define NANO_TEST_SHADOW_ARRAY_ALLOCATIONS_H
#include <stdlib.h>
void *nano_shadow_test_calloc(size_t count, size_t width);
void *nano_shadow_test_realloc(void *pointer, size_t bytes);
#define calloc nano_shadow_test_calloc
#define realloc nano_shadow_test_realloc
#endif
