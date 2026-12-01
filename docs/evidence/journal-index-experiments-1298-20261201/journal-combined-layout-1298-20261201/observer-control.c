#include <assert.h>
#include "/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/journal-combined-layout-1298-20261201/observer/source/src/env.c"

int g_argc = 0;
char **g_argv = NULL;
int main(void) {
    assert(sizeof(JournalResource)==16 && sizeof(JournalResourceQuad)==64 && sizeof(JournalValue)==104);
    JournalValue values[5] = {0};
    values[0] = (JournalValue){.type=VAL_STRUCT, .owned=true, .resources=(JournalResource *)(uintptr_t)1, .count=2, .capacity=8, .child_count=3};
    values[1] = (JournalValue){.type=VAL_STRUCT};
    values[2] = (JournalValue){.type=VAL_TUPLE, .owned=true, .resources=(JournalResource *)(uintptr_t)1, .count=17, .capacity=32, .child_count=4};
    values[3] = (JournalValue){.type=VAL_HASHMAP, .resources=(JournalResource *)(uintptr_t)1, .count=1, .capacity=8};
    values[4] = (JournalValue){.type=VAL_UNION, .shared=(JournalValue *)(uintptr_t)1};
    struct EnvValueJournal journal = {.values=values, .count=5, .capacity=8, .slot_count=16, .array_ref_capacity=4};
    observer_journal_census(&journal);
    size_t sum = SIZE_MAX - 3;
    assert(!observer_census_bytes(&sum, 2, 2) && sum == SIZE_MAX - 3);
    assert(observer_census_bytes(&sum, 3, 1) && sum == SIZE_MAX);
    assert(observer_census_bytes(&sum, SIZE_MAX, 0) && sum == SIZE_MAX);
    assert(!observer_census_bytes(&sum, 1, 1) && sum == SIZE_MAX);
    return 0;
}
