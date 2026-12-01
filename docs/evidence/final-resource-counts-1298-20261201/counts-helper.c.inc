/* I count recorded metadata only; my ordinary constructors and cleanup remain unchanged. */
typedef struct {
    size_t retire_calls, owned_entries, pooled_entries, resource_items, child_items;
    size_t owned[32], unowned[32];
    size_t string_calls, managed_hits, unmanaged_misses, null_calls;
    size_t ref_zero, ref_one, ref_many;
    GCStats cleanup_start, journal_start, journal_end;
} ObserverResourceCounts;
static ObserverResourceCounts observer_counts;
static void observer_count_failure(void) {
    fputs("I cannot trust my diagnostic resource counters.\n", stderr);
    abort();
}
static void observer_count_add(size_t *count, size_t amount) {
    if (amount > SIZE_MAX - *count) observer_count_failure();
    *count += amount;
}
static void observer_count_entry(const JournalValue *entry) {
    observer_count_add(&observer_counts.retire_calls, 1);
    if (entry->owned) observer_count_add(&observer_counts.owned_entries, 1);
    if (entry->resources_pooled) observer_count_add(&observer_counts.pooled_entries, 1);
    observer_count_add(&observer_counts.resource_items, entry->count);
    observer_count_add(&observer_counts.child_items, entry->child_count);
    for (size_t i = 0; i < entry->count; ++i) {
        JournalResource resource = entry->resources[i];
        if ((unsigned)resource.release >= 4 || (unsigned)resource.part >= 4)
            observer_count_failure();
        size_t index = ((size_t)resource.release * 4 + (size_t)resource.part) * 2 +
                       (resource.field >= 0 ? 1 : 0);
        observer_count_add(resource.owned ? &observer_counts.owned[index] :
                                           &observer_counts.unowned[index], 1);
    }
}
static void observer_counted_gc_release(void *pointer) {
    observer_count_add(&observer_counts.string_calls, 1);
    if (!pointer) observer_count_add(&observer_counts.null_calls, 1);
    if (gc_is_managed(pointer)) {
        observer_count_add(&observer_counts.managed_hits, 1);
        uint32_t refs = gc_get_header(pointer)->ref_count;
        observer_count_add(refs == 0 ? &observer_counts.ref_zero :
                           refs == 1 ? &observer_counts.ref_one :
                                       &observer_counts.ref_many, 1);
    } else observer_count_add(&observer_counts.unmanaged_misses, 1);
    gc_release(pointer);
}
static void observer_counts_report(void) {
    int saved_errno = errno;
    fprintf(stderr, "{\"event\":\"cseed-shadow-resource-counts\",\"pid\":%ld,"
        "\"retire_calls\":%zu,\"owned_entries\":%zu,\"pooled_entries\":%zu,"
        "\"resource_items\":%zu,\"child_items\":%zu,\"string_calls\":%zu,"
        "\"managed_hits\":%zu,\"unmanaged_misses\":%zu,\"null_calls\":%zu,"
        "\"ref_zero\":%zu,\"ref_one\":%zu,\"ref_many\":%zu,\"owned\":[",
        (long)getpid(), observer_counts.retire_calls, observer_counts.owned_entries,
        observer_counts.pooled_entries, observer_counts.resource_items,
        observer_counts.child_items, observer_counts.string_calls,
        observer_counts.managed_hits, observer_counts.unmanaged_misses,
        observer_counts.null_calls, observer_counts.ref_zero, observer_counts.ref_one,
        observer_counts.ref_many);
    for (size_t i = 0; i < 32; ++i)
        fprintf(stderr, "%s%zu", i ? "," : "", observer_counts.owned[i]);
    fputs("],\"unowned\":[", stderr);
    for (size_t i = 0; i < 32; ++i)
        fprintf(stderr, "%s%zu", i ? "," : "", observer_counts.unowned[i]);
    GCStats points[] = {observer_counts.cleanup_start, observer_counts.journal_start,
                       observer_counts.journal_end};
    const char *names[] = {"cleanup_start", "journal_start", "journal_end"};
    fputs("]", stderr);
    for (size_t i = 0; i < 3; ++i)
        fprintf(stderr, ",\"%s\":{\"num_objects\":%zu,\"current_usage\":%zu,"
            "\"total_freed\":%zu}", names[i], points[i].num_objects,
            points[i].current_usage, points[i].total_freed);
    fputs("}\n", stderr);
    errno = saved_errno;
}
