#ifndef NANO_EVAL_READONLY_RECORD_CENSUS_H
#define NANO_EVAL_READONLY_RECORD_CENSUS_H
#include "../nanolang.h"
#ifdef NANO_TEST_READONLY_RECORD_CENSUS
bool nano_test_readonly_journal_private(Environment *env, Value value);
void nano_test_readonly_record_census_reset(void);
void nano_test_readonly_record_census_named(const char *name,size_t *calls,size_t *eligible);
void nano_test_readonly_record_census_emit(Environment *env);
int nano_test_readonly_record_census_selector(const char *name);
#endif
#endif
