/* I inspect live journal metadata and integer keys, never payload pointees. */
typedef struct { size_t unique, displacement, maximum, histogram[65]; } ObserverProbeStats;
static size_t observer_probe_hash(uintptr_t key, size_t capacity, bool alternative) {
    if (!alternative) return journal_hash((const void *)key, capacity);
    /* I simulate my existing GC pointer mixer; I change no runtime hash. */
    size_t h = (size_t)key;
    h ^= h >> 16; h *= 0x85ebca6b;
    h ^= h >> 13; h *= 0xc2b2ae35;
    h ^= h >> 16;
    return h & (capacity - 1);
}
static bool observer_probe_table(const struct EnvValueJournal *journal,
                                 bool alternative, ObserverProbeStats *stats) {
    *stats = (ObserverProbeStats){0};
    if (!journal || !journal->slot_count ||
        (journal->slot_count & (journal->slot_count - 1)) ||
        journal->slot_count > SIZE_MAX / sizeof(uintptr_t) ||
        journal->count > journal->capacity || !journal->slots ||
        (journal->count && !journal->values)) return false;
    size_t capacity = journal->slot_count;
    for (size_t i = 0; i < capacity; ++i)
        if (journal->slots[i] > journal->count) return false;
    uintptr_t *slots = calloc(capacity, sizeof *slots);
    if (!slots) return false;
    bool valid = true;
    for (size_t i = 0; i < journal->count; ++i) {
        uintptr_t key = (uintptr_t)journal_key(journal->values[i].value);
        if (!key) { valid = false; break; }
        size_t slot = observer_probe_hash(key, capacity, alternative), distance = 0;
        while (slots[slot] && slots[slot] != key) {
            slot = (slot + 1) & (capacity - 1);
            if (++distance == capacity) { valid = false; break; }
        }
        if (!valid) break;
        if (!slots[slot]) {
            if (distance > SIZE_MAX - stats->displacement) { valid = false; break; }
            ++stats->unique; stats->displacement += distance;
            if (distance > stats->maximum) stats->maximum = distance;
            ++stats->histogram[distance < 64 ? distance : 64];
            slots[slot] = key;
        }
    }
    if (valid && !alternative) {
        for (size_t i = 0; i < capacity; ++i) {
            size_t encoded = journal->slots[i];
            uintptr_t actual = encoded ? (uintptr_t)journal_key(journal->values[encoded - 1].value) : 0;
            if (actual != slots[i]) { valid = false; break; }
        }
    }
    free(slots);
    return valid;
}
static Environment *observer_probe_target;
static bool observer_probe_emitted;
void env_index_probe_enable(Environment *env) {
    observer_probe_target = env;
    observer_probe_emitted = false;
}
static void observer_probe_emit(const char *kind, const ObserverProbeStats *stats) {
    fprintf(stderr, "{\"event\":\"journal-index-probes\",\"kind\":\"%s\",\"unique\":%zu,\"displacement\":%zu,\"maximum\":%zu,\"histogram_0_to_63_then_64plus\":[", kind, stats->unique, stats->displacement, stats->maximum);
    for (size_t i = 0; i < 65; ++i) fprintf(stderr, "%s%zu", i ? "," : "", stats->histogram[i]);
    fputs("]}\n", stderr);
}
static void observer_probe_checkpoint(Environment *env) {
    if (!env || env != observer_probe_target || observer_probe_emitted ||
        !env->value_journal || env->value_journal->count < 262144) return;
    observer_probe_emitted = true;
    struct EnvValueJournal *journal = env->value_journal;
    nl_shadow_observe_phase(true, "journal-index-probes-start", (int)journal->count);
    ObserverProbeStats current, alternative;
    bool matched = observer_probe_table(journal, false, &current);
    bool alternate_valid = matched && observer_probe_table(journal, true, &alternative);
    fprintf(stderr, "{\"event\":\"journal-index-probes\",\"kind\":\"status\",\"entries\":%zu,\"slots\":%zu,\"current_table_match\":%s,\"alternative_valid\":%s}\n", journal->count, journal->slot_count, matched ? "true" : "false", alternate_valid ? "true" : "false");
    if (matched) observer_probe_emit("current", &current);
    if (alternate_valid) observer_probe_emit("gc-mixer-simulation", &alternative);
    nl_shadow_observe_phase(true, "journal-index-probes-done", (int)journal->count);
}
