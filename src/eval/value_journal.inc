/* I own only allocations registered by an explicit runtime constructor.
 * Resource snapshots survive field replacement; retirement never walks live
 * aggregate fields. Export transfers only resources still in the live value. */
typedef enum { JOURNAL_FREE, JOURNAL_STRING, JOURNAL_SIGNATURE, JOURNAL_HASHMAP, JOURNAL_SLOT } JournalRelease;
typedef enum { JOURNAL_BODY, JOURNAL_TEXT, JOURNAL_NAME, JOURNAL_SIG } JournalPart;
/* I bound only my private tags; pointers and signed field indices stay exact. */
typedef char JournalReleaseFitsInByte[(JOURNAL_SLOT <= UINT8_MAX) ? 1 : -1];
typedef char JournalPartFitsInByte[(JOURNAL_SIG <= UINT8_MAX) ? 1 : -1];
typedef struct {
    void *pointer;
    int field;
    uint8_t release;
    uint8_t part;
    bool owned;
} JournalResource;
typedef struct { StructValue *record; uint64_t generation; } JournalChild;
typedef struct JournalValue {
    Value value;
    uint64_t generation;
    bool owned;
    bool resources_pooled;
    JournalResource *resources;
    size_t count, capacity;
    JournalChild *record_children;
    size_t child_count;
    struct JournalValue *shared;
    EnvValueOwners owners;
} JournalValue;
typedef struct EnvSharedArray EnvSharedArray;
typedef struct { Array *array; EnvSharedArray *shared; } EnvArrayReference;
/* I reuse bookkeeping slots only. Payload allocations stay independent. */
typedef union JournalResourceQuad {
    JournalResource resources[4];
    union JournalResourceQuad *next;
} JournalResourceQuad;
#define JOURNAL_RESOURCE_CHUNK_QUADS 32
typedef struct JournalResourceChunk {
    struct JournalResourceChunk *next;
    size_t used;
    JournalResourceQuad quads[JOURNAL_RESOURCE_CHUNK_QUADS];
} JournalResourceChunk;
struct EnvValueJournal {
    RecordStorageArena *record_arena;
    JournalValue *values;
    size_t count, capacity;
    size_t *slots;
    size_t slot_count;
    EnvArrayReference *array_refs;
    size_t array_ref_count, array_ref_capacity;
    JournalResourceChunk *resource_chunks;
    JournalResourceQuad *free_resources;
};
static size_t s_journal_reclaimed;
/* A scalar identity spans journals without retaining any allocation. */
static uint64_t s_journal_generation;

static void journal_failure(void) {
    fputs("I cannot track my runtime value allocations.\n", stderr);
    abort();
}
/* A pooled vector never leaves its journal: sharing and growth copy it first. */
static void journal_return_resource_slot(Environment *env, JournalResource *resources) {
    if (!env || !env->value_journal || !resources) journal_failure();
    JournalResourceQuad *slot = (void *)resources;
    slot->next = env->value_journal->free_resources;
    env->value_journal->free_resources = slot;
}
static const void *journal_key(Value value) {
    switch (value.type) {
        case VAL_STRUCT: return value.as.struct_val;
        case VAL_UNION: return value.as.union_val;
        case VAL_TUPLE: return value.as.tuple_val;
        case VAL_HASHMAP: return (void *)(intptr_t)value.as.int_val;
        default: return NULL;
    }
}
static size_t journal_hash(const void *pointer, size_t capacity) {
    uintptr_t bits = (uintptr_t)pointer >> 3;
    bits ^= bits >> 16;
    return (size_t)(bits * (uintptr_t)0x9e3779b1u) & (capacity - 1);
}
static size_t journal_slot(struct EnvValueJournal *journal, const void *key) {
    size_t slot = journal_hash(key, journal->slot_count);
    while (journal->slots[slot] && journal_key(journal->values[journal->slots[slot] - 1].value) != key)
        slot = (slot + 1) & (journal->slot_count - 1);
    return slot;
}
static JournalValue *journal_find_handle(const Environment *env, Value value) {
    const void *key = journal_key(value);
    if (!env || !env->value_journal || !key) return NULL;
    struct EnvValueJournal *journal = env->value_journal;
    if (!journal->slot_count) return NULL;
    size_t index = journal->slots[journal_slot(journal, key)];
    if (!index || journal->values[index - 1].value.type != value.type) return NULL;
    return &journal->values[index - 1];
}
static JournalValue *journal_resolve(JournalValue *handle) {
    return handle && handle->shared ? handle->shared : handle;
}
static JournalValue *journal_find(const Environment *env, Value value) {
    return journal_resolve(journal_find_handle(env, value));
}
bool env_journal_owns(const Environment *env, Value value) {
    JournalValue *entry = journal_find(env, value);
    return entry && entry->owned;
}
size_t env_journal_reclaimed_values(void) { return s_journal_reclaimed; }
static void journal_resource(Environment *env, JournalValue *entry, void *pointer, int field,
                             JournalRelease release, JournalPart part) {
    if (!pointer) return;
    if (entry->count == entry->capacity) {
        size_t next = entry->capacity ? entry->capacity * 2 : 8;
        if (next < entry->capacity || next > SIZE_MAX / sizeof *entry->resources) journal_failure();
        JournalResource *grown;
        if (entry->resources_pooled) {
            grown = malloc(next * sizeof *grown);
            if (grown) {
                memcpy(grown, entry->resources, entry->count * sizeof *grown);
                journal_return_resource_slot(env, entry->resources);
            }
        } else grown = realloc(entry->resources, next * sizeof *grown);
        if (!grown) journal_failure();
        entry->resources = grown; entry->capacity = next;
        entry->resources_pooled = false;
    }
    entry->resources[entry->count++] = (JournalResource){pointer, field, release, part, true};
}
static void journal_fields(Value value, Value **fields, int *count) {
    *fields = NULL; *count = 0;
    if (value.type == VAL_STRUCT) { *fields = value.as.struct_val->field_values; *count = value.as.struct_val->field_count; }
    else if (value.type == VAL_UNION) { *fields = value.as.union_val->field_values; *count = value.as.union_val->field_count; }
    else if (value.type == VAL_TUPLE) { *fields = value.as.tuple_val->elements; *count = value.as.tuple_val->element_count; }
}
/* This API requires a completed constructor's exact copy policy. It never
 * registers descendants by inspecting their pointer shape or current value. */
static struct EnvValueJournal *journal_get(Environment *env) {
    if (!env->value_journal) {
        env->value_journal = calloc(1, sizeof *env->value_journal);
        if (!env->value_journal) journal_failure();
    }
    return env->value_journal;
}
static JournalValue *journal_new_handle(Environment *env, Value value) {
    struct EnvValueJournal *journal = journal_get(env);
    const void *key = journal_key(value);
    size_t slot = journal->slot_count ? journal_slot(journal, key) : 0;
    size_t encoded = journal->slot_count ? journal->slots[slot] : 0;
    JournalValue *old = encoded && journal->values[encoded - 1].value.type == value.type ?
                        &journal->values[encoded - 1] : NULL;
    if (old && journal_resolve(old)->owned) journal_failure();
    size_t old_index = old ? (size_t)(old - journal->values) : 0;
    bool reuse = old && !old->shared && !old->owned && !old->count && !old->child_count;
    if (journal->count == journal->capacity) {
        size_t next = journal->capacity ? journal->capacity * 2 : 16;
        if (next < journal->capacity || next > SIZE_MAX / sizeof *journal->values) journal_failure();
        JournalValue *grown = realloc(journal->values, next * sizeof *grown);
        if (!grown) journal_failure();
        journal->values = grown; journal->capacity = next;
    }
    if (!journal->slot_count || journal->count >= journal->slot_count / 2) {
        size_t next = journal->slot_count ? journal->slot_count * 2 : 32;
        if (next < journal->slot_count || next > SIZE_MAX / sizeof *journal->slots) journal_failure();
        size_t *slots = calloc(next, sizeof *slots);
        if (!slots) journal_failure();
        free(journal->slots); journal->slots = slots; journal->slot_count = next;
        for (size_t i = 0; i < journal->count; ++i)
            journal->slots[journal_slot(journal, journal_key(journal->values[i].value))] = i + 1;
        /* I preserve the original post-rehash selection, including history. */
        slot = journal_slot(journal, key);
        encoded = journal->slots[slot];
        old = encoded && journal->values[encoded - 1].value.type == value.type ?
              &journal->values[encoded - 1] : NULL;
        old_index = old ? (size_t)(old - journal->values) : 0;
        reuse = old && !old->shared && !old->owned && !old->count && !old->child_count;
    }
    /* Only scalar indices and reuse facts span a value-vector relocation. */
    size_t index = reuse ? old_index : journal->count++;
    JournalValue *entry = &journal->values[index];
    *entry = (JournalValue){.value = value};
    journal->slots[slot] = index + 1;
    return entry;
}
/* I size metadata from the same non-null constructor inputs I append below.
 * Later field writes retain the original checked growth path. */
static void journal_count_resource(size_t *count, const void *pointer) {
    if (!pointer) return;
    if (*count == SIZE_MAX) journal_failure();
    ++*count;
}
static size_t journal_reserve_constructor_resources(Environment *env, JournalValue *entry, Value value, RecordStorageBlock *storage) {
    size_t needed = 0;
    journal_count_resource(&needed, journal_key(value));
    if (value.type != VAL_HASHMAP) {
        Value *fields; int count;
        journal_fields(value, &fields, &count);
        if (count < 0 || (count && !fields)) journal_failure();
        if (storage) journal_count_resource(&needed, storage);
        else {
            journal_count_resource(&needed, fields);
            if (value.type == VAL_STRUCT) {
                StructValue *record = value.as.struct_val;
                if (!record->packed_names) {
                    journal_count_resource(&needed, record->struct_name);
                    for (int i = 0; i < count; ++i)
                        journal_count_resource(&needed, record->field_names[i]);
                }
                journal_count_resource(&needed, record->field_names);
            } else if (value.type == VAL_UNION) {
                UnionValue *record = value.as.union_val;
                journal_count_resource(&needed, record->union_name);
                journal_count_resource(&needed, record->variant_name);
                for (int i = 0; i < count; ++i)
                    journal_count_resource(&needed, record->field_names[i]);
                journal_count_resource(&needed, record->field_names);
            }
        }
        for (int i = 0; i < count; ++i) {
            if (fields[i].type == VAL_STRING)
                journal_count_resource(&needed, fields[i].as.string_val);
            else if (fields[i].type == VAL_FUNCTION) {
                journal_count_resource(&needed, fields[i].as.function_val.function_name);
                journal_count_resource(&needed, fields[i].as.function_val.signature);
            }
        }
    }
    if (entry->resources || entry->count || entry->capacity ||
        needed > SIZE_MAX / sizeof *entry->resources) journal_failure();
    if (!needed) journal_failure();
    JournalResource *resources;
    if (needed <= 4) {
        struct EnvValueJournal *journal = env->value_journal;
        JournalResourceQuad *slot = journal->free_resources;
        if (slot) journal->free_resources = slot->next;
        else {
            JournalResourceChunk *chunk = journal->resource_chunks;
            if (!chunk || chunk->used == JOURNAL_RESOURCE_CHUNK_QUADS) {
                chunk = malloc(sizeof *chunk);
                if (!chunk) journal_failure();
                chunk->next = journal->resource_chunks;
                chunk->used = 0;
                journal->resource_chunks = chunk;
            }
            slot = &chunk->quads[chunk->used++];
        }
        resources = slot->resources;
        entry->resources_pooled = true;
    } else {
        resources = realloc(NULL, needed * sizeof *resources);
        if (!resources) journal_failure();
    }
    entry->resources = resources;
    entry->capacity = needed;
    return needed;
}
static void env_journal_record_storage(Environment *env, Value value, bool managed_strings, RecordStorageBlock *storage) {
    if (storage && (!env || env_carrier_enabled(env) || value.type != VAL_STRUCT)) journal_failure();
    if (!env || (env_carrier_enabled(env) && value.type != VAL_HASHMAP) || !journal_key(value)) return;
    JournalValue *entry = journal_new_handle(env, value);
    if (s_journal_generation == UINT64_MAX) journal_failure();
    entry->generation = ++s_journal_generation;
    entry->owned = true;
    size_t constructor_resources = journal_reserve_constructor_resources(env, entry, value, storage);
    if (value.type == VAL_HASHMAP) {
        journal_resource(env, entry, (void *)(intptr_t)value.as.int_val, -1, JOURNAL_HASHMAP, JOURNAL_BODY);
        if (entry->count != constructor_resources || entry->capacity != constructor_resources) journal_failure();
        return;
    }
    journal_resource(env, entry, (void *)journal_key(value), -1, JOURNAL_FREE, JOURNAL_BODY);
    Value *fields; int count;
    journal_fields(value, &fields, &count);
    if (count < 0 || (count && !fields)) journal_failure();
    if (storage) journal_resource(env, entry, storage, -1, JOURNAL_SLOT, JOURNAL_BODY);
    else {
        journal_resource(env, entry, fields, -1, JOURNAL_FREE, JOURNAL_BODY);
        if (value.type == VAL_STRUCT) {
            StructValue *record = value.as.struct_val;
            if (!record->packed_names) {
                journal_resource(env, entry, record->struct_name, -1, JOURNAL_FREE, JOURNAL_BODY);
                for (int i = 0; i < count; ++i)
                    journal_resource(env, entry, record->field_names[i], -1, JOURNAL_FREE, JOURNAL_BODY);
            }
            journal_resource(env, entry, record->field_names, -1, JOURNAL_FREE, JOURNAL_BODY);
        } else if (value.type == VAL_UNION) {
            UnionValue *record = value.as.union_val;
            journal_resource(env, entry, record->union_name, -1, JOURNAL_FREE, JOURNAL_BODY);
            journal_resource(env, entry, record->variant_name, -1, JOURNAL_FREE, JOURNAL_BODY);
            for (int i = 0; i < count; ++i)
                journal_resource(env, entry, record->field_names[i], -1, JOURNAL_FREE, JOURNAL_BODY);
            journal_resource(env, entry, record->field_names, -1, JOURNAL_FREE, JOURNAL_BODY);
        }
    }
    size_t record_slots = 0;
    if (managed_strings && value.type != VAL_TUPLE) {
        for (int i = 0; i < count; ++i)
            if (fields[i].type == VAL_STRUCT) ++record_slots;
    }
    for (int i = 0; i < count; ++i) {
        Value field = fields[i];
        /* Only the deep constructor variants clone record children. A tuple
         * and a shallow return/list copy borrow their aggregate fields. */
        if (record_slots && field.type == VAL_STRUCT) {
            JournalValue *child = journal_find(env, field);
            if (child && child->owned) {
                if (!entry->record_children) {
                    if (record_slots > SIZE_MAX / sizeof *entry->record_children) journal_failure();
                    entry->record_children = malloc(record_slots * sizeof *entry->record_children);
                    if (!entry->record_children) journal_failure();
                }
                entry->record_children[entry->child_count++] = (JournalChild){field.as.struct_val, child->generation};
            }
        }
        if (field.type == VAL_STRING)
            journal_resource(env, entry, field.as.string_val, i,
                             managed_strings ? JOURNAL_STRING : JOURNAL_FREE, JOURNAL_TEXT);
        else if (field.type == VAL_FUNCTION) {
            journal_resource(env, entry, field.as.function_val.function_name, i, JOURNAL_FREE, JOURNAL_NAME);
            journal_resource(env, entry, field.as.function_val.signature, i, JOURNAL_SIGNATURE, JOURNAL_SIG);
        }
    }
    if (entry->count != constructor_resources || entry->capacity != constructor_resources) journal_failure();
}
void env_journal_record(Environment *env, Value value, bool managed_strings) {
    env_journal_record_storage(env, value, managed_strings, NULL);
}
static void env_journal_share_node(Environment *from, Environment *to, Value value) {
    JournalValue *source = journal_find_handle(from, value);
    JournalValue *body = journal_resolve(source);
    if (!body || !body->owned) return;
    JournalValue *other = journal_find(to, value);
    if (other && other->owned) {
        if (other != body) journal_failure();
        return;
    }
    JournalValue *target = journal_new_handle(to, value);
    if (!source->shared) {
        JournalValue *shared = malloc(sizeof *shared);
        if (!shared) journal_failure();
        *shared = *source;
        JournalResource *pooled = source->resources_pooled ? source->resources : NULL;
        if (pooled) {
            JournalResource *resources = NULL;
            if (shared->count) {
                if (shared->count > SIZE_MAX / sizeof *resources) journal_failure();
                resources = malloc(shared->count * sizeof *resources);
                if (!resources) journal_failure();
                memcpy(resources, pooled, shared->count * sizeof *resources);
            }
            shared->resources = resources;
            shared->capacity = shared->count;
            shared->resources_pooled = false;
        }
        shared->owners = (EnvValueOwners){0};
        env_value_owner_add(&shared->owners, from);
        *source = (JournalValue){.value = value, .generation = shared->generation, .shared = shared};
        if (pooled) journal_return_resource_slot(from, pooled);
        body = shared;
    }
    env_value_owner_add(&body->owners, to);
    *target = (JournalValue){.value = value, .generation = body->generation, .shared = body};
}
/* A field write acquires only explicit references. I never adopt a borrowed
 * plain string or infer ownership of a nested aggregate from this store. */
void env_journal_store_field(Environment *env, Value owner, int field, Value value, bool fresh_string) {
    JournalValue *entry = journal_find(env, owner);
    if (!entry || !entry->owned) return;
    env_share_owned_store(env, owner, value);
    if (value.type == VAL_STRING && gc_is_managed(value.as.string_val)) {
        if (!fresh_string) gc_retain(value.as.string_val);
        journal_resource(env, entry, value.as.string_val, field, JOURNAL_STRING, JOURNAL_TEXT);
    } else if (value.type == VAL_FUNCTION) {
        journal_resource(env, entry, value.as.function_val.function_name, field, JOURNAL_FREE, JOURNAL_NAME);
        journal_resource(env, entry, value.as.function_val.signature, field, JOURNAL_SIGNATURE, JOURNAL_SIG);
    }
}
static bool journal_live_resource(JournalResource resource, Value field) {
    if (resource.part == JOURNAL_TEXT)
        return field.type == VAL_STRING && field.as.string_val == resource.pointer;
    if (resource.part == JOURNAL_NAME)
        return field.type == VAL_FUNCTION && field.as.function_val.function_name == resource.pointer;
    if (resource.part == JOURNAL_SIG)
        return field.type == VAL_FUNCTION && field.as.function_val.signature == resource.pointer;
    return false;
}
static void env_journal_export_node(Environment *env, Value value) {
    JournalValue *entry = journal_find(env, value);
    if (!entry || !entry->owned) return;
    if (value.type == VAL_STRUCT) {
        for (size_t i = 0; i < entry->count; ++i) {
            if (entry->resources[i].release != JOURNAL_SLOT) continue;
            if (!entry->resources[i].owned) journal_failure();
            StructValue *record = value.as.struct_val;
            StructValue *ordinary = allocate_struct_carrier(record->struct_name, record->field_names, record->field_count);
            memcpy(ordinary->field_values, record->field_values, (size_t)record->field_count * sizeof(Value));
            *record = *ordinary;
            free(ordinary);
            break;
        }
    }
    Value *fields; int count;
    journal_fields(value, &fields, &count);
    unsigned char *given = count ? calloc((size_t)count, 1) : NULL;
    if (count && !given) journal_failure();
    /* Repeated writes may hold several acquired references to one string.
     * The caller receives one reference per live field, never the history. */
    for (size_t i = entry->count; i > 0; --i) {
        JournalResource *resource = &entry->resources[i - 1];
        if (resource->release == JOURNAL_SLOT) continue;
        if (resource->field < 0) { resource->owned = false; continue; }
        if (resource->field >= count || !resource->owned) continue;
        unsigned char bit = (unsigned char)(1u << resource->part);
        if (!(given[resource->field] & bit) && journal_live_resource(*resource, fields[resource->field])) {
            resource->owned = false;
            given[resource->field] |= bit;
        }
    }
    free(given);
    entry->owned = false;
}
/* I release immutable resources without dereferencing an aggregate body. */
static void journal_retire_entry(Environment *env, JournalValue *entry) {
    if (entry->owned) ++s_journal_reclaimed;
    entry->owned = false;
    for (size_t i = 0; i < entry->count; ++i) {
        JournalResource resource = entry->resources[i];
        if (!resource.owned) continue;
        if (resource.release == JOURNAL_SLOT) record_storage_release(resource.pointer);
        else if (resource.release == JOURNAL_STRING) gc_release(resource.pointer);
        else if (resource.release == JOURNAL_SIGNATURE) free_function_signature(resource.pointer);
        else if (resource.release == JOURNAL_HASHMAP) eval_hm_free(resource.pointer);
        else free(resource.pointer);
    }
    if (entry->resources_pooled) journal_return_resource_slot(env, entry->resources);
    else free(entry->resources);
    free(entry->record_children);
    entry->resources_pooled = false;
    entry->resources = NULL; entry->count = entry->capacity = 0;
    entry->record_children = NULL; entry->child_count = 0;
}

/* My caller proves this is a completed fresh literal whose owned graph was
 * copied. I retire only constructor-recorded deep children, never live fields. */
bool env_journal_discard_fresh(Environment *env, Value value) {
    JournalValue *root = journal_find(env, value);
    if (!root || !root->owned) return false;
    JournalChild *pending = NULL;
    Value current = value;
    uint64_t generation = root->generation;
    size_t count = 0, capacity = 0;
    for (;;) {
        JournalValue *entry = journal_find(env, current);
        if (entry && entry->owned && entry->generation == generation && entry->owners.count <= 1) {
            size_t needed = count + entry->child_count;
            if (needed < count || needed > SIZE_MAX / sizeof *pending) journal_failure();
            if (needed > capacity) {
                size_t next = capacity ? capacity : 16;
                while (next < needed) {
                    if (next > SIZE_MAX / 2) journal_failure();
                    next *= 2;
                }
                if (next > SIZE_MAX / sizeof *pending) journal_failure();
                JournalChild *grown = realloc(pending, next * sizeof *grown);
                if (!grown) journal_failure();
                pending = grown; capacity = next;
            }
            for (size_t i = 0; i < entry->child_count; ++i)
                pending[count++] = entry->record_children[i];
            journal_retire_entry(env, entry);
        }
        if (!count) break;
        JournalChild child = pending[--count];
        current = (Value){.type = VAL_STRUCT, .as.struct_val = child.record};
        generation = child.generation;
    }
    free(pending);
    return true;
}

static void env_journal_clear(Environment *env) {
    struct EnvValueJournal *journal = env->value_journal;
    if (!journal) return;
    for (size_t i = 0; i < journal->count; ++i) {
        JournalValue *handle = &journal->values[i];
        if (!handle->shared) { journal_retire_entry(env, handle); continue; }
        JournalValue *body = handle->shared;
        env_value_owner_remove(&body->owners, env);
        if (!body->owners.count) {
            journal_retire_entry(env, body);
            free(body->owners.items); free(body);
        }
    }
    JournalResourceChunk *chunk = journal->resource_chunks;
    while (chunk) {
        JournalResourceChunk *next = chunk->next;
        free(chunk);
        chunk = next;
    }
    record_storage_detach(journal->record_arena);
    free(journal->array_refs); free(journal->slots); free(journal->values); free(journal);
    env->value_journal = NULL;
}
