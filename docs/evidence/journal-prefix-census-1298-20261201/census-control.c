#include <assert.h>
#include "source/src/env.c"
int g_argc = 0;
char **g_argv = NULL;
int main(void) {
    const size_t count = 262144;
    JournalValue *values = calloc(count, sizeof *values);
    assert(values);
    values[0] = (JournalValue){.value.type=VAL_STRUCT, .owned=true, .resources=(JournalResource *)(uintptr_t)1, .count=2, .capacity=8, .child_count=3};
    values[1] = (JournalValue){.value.type=VAL_STRUCT};
    values[2] = (JournalValue){.value.type=VAL_TUPLE, .owned=true, .resources=(JournalResource *)(uintptr_t)1, .count=17, .capacity=32, .child_count=4};
    values[3] = (JournalValue){.value.type=VAL_HASHMAP, .resources=(JournalResource *)(uintptr_t)1, .count=1, .capacity=8};
    values[4] = (JournalValue){.value.type=VAL_UNION, .shared=(JournalValue *)(uintptr_t)1};
    struct EnvValueJournal journal = {.values=(JournalValue *)(uintptr_t)1, .count=count-1, .capacity=count, .slot_count=16, .array_ref_capacity=4};
    Environment env = {.value_journal=&journal}, other = {0};
    env_cleanup_observe_enable(&other);
    observer_census_checkpoint(&env);
    assert(!observer_census_emitted);
    env_cleanup_observe_enable(&env);
    env_journal_record(NULL, (Value){0}, false);
    observer_census_checkpoint(&env);
    assert(!observer_census_emitted);
    journal.values = values;
    journal.count = count;
    observer_census_checkpoint(&env);
    assert(observer_census_emitted);
    journal.values = (JournalValue *)(uintptr_t)1;
    observer_census_checkpoint(&env);
    env_cleanup_observe_enable(NULL);
    observer_census_checkpoint(&env);
    size_t sum = SIZE_MAX - 3;
    assert(!observer_census_bytes(&sum, 2, 2) && sum == SIZE_MAX - 3);
    assert(observer_census_bytes(&sum, 3, 1) && sum == SIZE_MAX);
    assert(observer_census_bytes(&sum, SIZE_MAX, 0) && sum == SIZE_MAX);
    assert(!observer_census_bytes(&sum, 1, 1) && sum == SIZE_MAX);
    free(values);
    return 0;
}
