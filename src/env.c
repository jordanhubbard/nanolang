#include "nanolang.h"
#include "eval/eval_hashmap.h"
#include "eval/carrier_runtime.h"
#include "eval/evaluated_binding.h"
#include "checked_borrow_facts.h"
#include "nanoisa/file_source_snapshot.h"
#include "service_namespace.h"
#include "service_bodies.h"
#include "service_ownership.h"
#include "builtins_registry.h"
#include "runtime/gc.h"
#include <string.h>

typedef struct {
    uint64_t hash;
    int previous; /* I encode slot + 1; -1 marks a slot without a name. */
} EnvSymbolLink;

struct EnvSymbolIndex {
    int *heads;
    EnvSymbolLink *links;
    size_t bucket_count, capacity;
    int count;
};

void env_symbol_index_invalidate(Environment *env) {
    if (!env || !env->symbol_index) return;
    free(env->symbol_index->heads);
    free(env->symbol_index->links);
    free(env->symbol_index);
    env->symbol_index = NULL;
}

static uint64_t symbol_name_hash(const char *name) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
        hash ^= *p;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

/* I store indices and hashes, not borrowed names or Symbol pointers. Scope
 * cleanup may free names before lowering symbol_count; popping only needs the
 * saved links. Normal insertion synchronizes before reusing a popped slot. */
static struct EnvSymbolIndex *symbol_index_sync(Environment *env) {
    struct EnvSymbolIndex *index = env->symbol_index;
    if (!index) {
        index = calloc(1, sizeof *index);
        if (!index) return NULL;
        env->symbol_index = index;
    }
    while (index->count > env->symbol_count) {
        EnvSymbolLink *link = &index->links[--index->count];
        if (link->previous >= 0)
            index->heads[link->hash & (index->bucket_count - 1)] = link->previous;
    }
    size_t needed = (size_t)env->symbol_count;
    if (needed > index->capacity) {
        size_t capacity = index->capacity ? index->capacity : 16;
        while (capacity < needed) {
            if (capacity > SIZE_MAX / 2) goto unavailable;
            capacity *= 2;
        }
        if (capacity > SIZE_MAX / sizeof *index->links) goto unavailable;
        EnvSymbolLink *links = realloc(index->links, capacity * sizeof *links);
        if (!links) goto unavailable;
        index->links = links;
        index->capacity = capacity;
    }
    if (!index->bucket_count || needed > index->bucket_count / 2) {
        size_t buckets = index->bucket_count ? index->bucket_count : 32;
        while (needed > buckets / 2) {
            if (buckets > SIZE_MAX / 2) goto unavailable;
            buckets *= 2;
        }
        if (buckets > SIZE_MAX / sizeof *index->heads) goto unavailable;
        int *heads = calloc(buckets, sizeof *heads);
        if (!heads) goto unavailable;
        for (int i = 0; i < index->count; ++i) {
            EnvSymbolLink *link = &index->links[i];
            if (link->previous < 0) continue;
            size_t bucket = link->hash & (buckets - 1);
            link->previous = heads[bucket];
            heads[bucket] = i + 1;
        }
        free(index->heads);
        index->heads = heads;
        index->bucket_count = buckets;
    }
    while (index->count < env->symbol_count) {
        int slot = index->count++;
        EnvSymbolLink *link = &index->links[slot];
        const char *name = env->symbols[slot].name;
        link->previous = -1;
        if (!name) continue;
        link->hash = symbol_name_hash(name);
        size_t bucket = link->hash & (index->bucket_count - 1);
        link->previous = index->heads[bucket];
        index->heads[bucket] = slot + 1;
    }
    return index;

unavailable:
    /* I retain correct lookup when an optional index allocation fails. */
    env_symbol_index_invalidate(env);
    return NULL;
}

static Symbol *symbol_lookup(Environment *env, const char *name, bool same_file) {
    if (!env || !name) return NULL;
    struct EnvSymbolIndex *index = symbol_index_sync(env);
    uint64_t hash = symbol_name_hash(name);
    int next = index ? index->heads[hash & (index->bucket_count - 1)] : env->symbol_count;
    const char *file = env->current_file, *compared_file = NULL;
    bool file_equal = false;
    while (next) {
        int slot = next - 1;
        Symbol *sym = &env->symbols[slot];
        next = index ? index->links[slot].previous : slot;
        if (index && index->links[slot].hash != hash) continue;
        if (!sym->name) continue;
        if (same_file && sym->def_file != file) {
            if (!sym->def_file || !file) continue;
            /* I reuse only this query's comparison of the same live pointer. */
            if (sym->def_file != compared_file) {
                compared_file = sym->def_file;
                file_equal = strcmp(compared_file, file) == 0;
            }
            if (!file_equal) continue;
        }
        if (safe_strcmp(sym->name, name) == 0) return sym;
    }
    return NULL;
}

/* I keep function slots in reverse declaration order within each name bucket.
 * Names do not change after registration; module ownership and bodies remain
 * live slot data and are never cached. Reallocation cannot stale slot indices. */
static void function_index_free(Environment *env) {
    struct EnvSymbolIndex *index = env->function_index;
    if (!index) return;
    free(index->heads); free(index->links); free(index);
    env->function_index = NULL;
}

static struct EnvSymbolIndex *function_index_sync(Environment *env) {
    struct EnvSymbolIndex *index = env->function_index;
    size_t needed = (size_t)env->function_count;
    if (index && (index->count > env->function_count || needed > index->capacity)) {
        function_index_free(env);
        index = NULL;
    }
    if (!index) {
        size_t capacity = 16;
        while (capacity < needed) {
            if (capacity > SIZE_MAX / 2) return NULL;
            capacity *= 2;
        }
        if (capacity > SIZE_MAX / (2 * sizeof(int)) ||
            capacity > SIZE_MAX / sizeof(EnvSymbolLink)) return NULL;
        index = calloc(1, sizeof *index);
        if (!index) return NULL;
        index->capacity = capacity;
        index->bucket_count = capacity * 2;
        index->heads = calloc(index->bucket_count, sizeof *index->heads);
        index->links = calloc(capacity, sizeof *index->links);
        env->function_index = index;
        if (!index->heads || !index->links) { function_index_free(env); return NULL; }
    }
    while (index->count < env->function_count) {
        int slot = index->count++;
        const char *name = env->functions[slot].name;
        if (!name) continue;
        EnvSymbolLink *link = &index->links[slot];
        link->hash = symbol_name_hash(name);
        size_t bucket = link->hash & (index->bucket_count - 1);
        link->previous = index->heads[bucket];
        index->heads[bucket] = slot + 1;
    }
    return index;
}

static Function *function_named(Environment *env, const char *name,
                                 const char *owner, bool owned_only, bool body_only, int line, int column) {
    struct EnvSymbolIndex *index = function_index_sync(env);
    uint64_t hash = symbol_name_hash(name);
    int next = index ? index->heads[hash & (index->bucket_count - 1)] : env->function_count;
    Function *first = NULL;
    while (next) {
        int slot = next - 1;
        next = index ? index->links[slot].previous : slot;
        if (index && index->links[slot].hash != hash) continue;
        Function *function = &env->functions[slot];
        if (!function->name || strcmp(function->name, name)) continue;
        if (body_only && (function->is_extern || !function->body)) continue;
        if (owned_only && !((!owner && !function->module_name) ||
            (owner && function->module_name && !strcmp(owner, function->module_name)))) continue;
        if (line > 0 && function->lexical_scope) {
            ASTNode *scope = function->lexical_scope;
            ASTNode *body = function->body;
            if (function->source_file && env->current_file &&
                strcmp(function->source_file, env->current_file)) continue;
            if (body && (line < body->line ||
                (line == body->line && column > 0 && column < body->column))) continue;
            if (scope->scope_end_line > 0 && (line > scope->scope_end_line ||
                (line == scope->scope_end_line && column >= scope->scope_end_column))) continue;
            return function; /* I prefer the nearest visible lexical declaration. */
        }
        first = function; /* I retain the earliest matching module declaration. */
    }
    return first;
}

/* I bind imported spellings to stable declaring slots, never table pointers.
 * I index owner/name queries independently of declaration and insertion order. */
typedef struct EnvFunctionBinding {
    char *name;
    char *owner;
    int target;
    uint64_t hash;
    struct EnvFunctionBinding *next;
    struct EnvFunctionBinding *bucket_next;
} EnvFunctionBinding;

struct EnvFunctionImport {
    EnvFunctionBinding *entries;
    EnvFunctionBinding **buckets;
    size_t count;
    size_t capacity;
};

static bool function_owner_matches(const char *left, const char *right) {
    return (!left && !right) || (left && right && !strcmp(left, right));
}

static uint64_t function_import_hash(const char *name, const char *owner) {
    uint64_t owner_hash = owner ? symbol_name_hash(owner) : UINT64_C(0x9e3779b97f4a7c15);
    return symbol_name_hash(name) ^ ((owner_hash << 1) | (owner_hash >> 63));
}

static EnvFunctionBinding *function_import_binding(Environment *env, const char *name, const char *owner) {
    struct EnvFunctionImport *table = env->function_imports;
    if (!table) return NULL;
    uint64_t hash = function_import_hash(name, owner);
    for (EnvFunctionBinding *entry = table->buckets[hash & (table->capacity - 1)];
         entry; entry = entry->bucket_next) {
        if (entry->hash == hash && function_owner_matches(entry->owner, owner) &&
            !strcmp(entry->name, name)) return entry;
    }
    return NULL;
}

static Function *function_imported(Environment *env, const char *name, const char *owner) {
    EnvFunctionBinding *entry = function_import_binding(env, name, owner);
    return entry ? &env->functions[entry->target] : NULL;
}

Function *env_get_function_owned(Environment *env, const char *name, const char *owner) {
    Function *local = function_named(env, name, owner, true, false, 0, 0);
    if (local && (local->body || local->is_extern)) return local;
    Function *imported = function_imported(env, name, owner);
    return imported ? imported : local;
}

bool env_import_function(Environment *env, const char *name, Function *target) {
    if (!env || !name || !target) return false;
    int slot = (int)(target - env->functions);
    if (slot < 0 || slot >= env->function_count) return false;
    EnvFunctionBinding *prior = function_import_binding(env, name, env->current_module);
    if (prior) return prior->target == slot;
    struct EnvFunctionImport *table = env->function_imports;
    if (!table) {
        table = calloc(1, sizeof *table);
        if (!table) return false;
        table->capacity = 16;
        table->buckets = calloc(table->capacity, sizeof *table->buckets);
        if (!table->buckets) { free(table); return false; }
        env->function_imports = table;
    }
    if (table->count == SIZE_MAX) return false;
    if (table->count / 2 >= table->capacity) {
        if (table->capacity > SIZE_MAX / 2 / sizeof *table->buckets) return false;
        size_t capacity = table->capacity * 2;
        EnvFunctionBinding **buckets = calloc(capacity, sizeof *buckets);
        if (!buckets) return false;
        for (EnvFunctionBinding *entry = table->entries; entry; entry = entry->next) {
            size_t bucket = entry->hash & (capacity - 1);
            entry->bucket_next = buckets[bucket];
            buckets[bucket] = entry;
        }
        free(table->buckets);
        table->buckets = buckets;
        table->capacity = capacity;
    }
    EnvFunctionBinding *entry = calloc(1, sizeof *entry);
    if (!entry) return false;
    entry->name = strdup(name);
    entry->owner = env->current_module ? strdup(env->current_module) : NULL;
    if (!entry->name || (env->current_module && !entry->owner)) {
        free(entry->name); free(entry->owner); free(entry); return false;
    }
    entry->target = slot;
    entry->hash = function_import_hash(name, env->current_module);
    size_t bucket = entry->hash & (table->capacity - 1);
    entry->bucket_next = table->buckets[bucket];
    table->buckets[bucket] = entry;
    entry->next = table->entries;
    table->entries = entry;
    table->count++;
    return true;
}

bool env_import_module_functions(Environment *env, const char *owner) {
    /* I preserve legacy first-import precedence and implicit module exports.
     * Explicit selective aliases below still reject conflicting targets. */
    for (int i = 0; i < env->function_count; ++i) {
        Function *target = &env->functions[i];
        if (!function_owner_matches(target->module_name, owner) ||
            (!target->body && !target->is_extern)) continue;
        if (!env_get_function_owned(env, target->name, env->current_module) &&
            !env_import_function(env, target->name, target)) return false;
    }
    /* Newly inserted entries belong to my caller, not this target module. */
    struct EnvFunctionImport *table = env->function_imports;
    EnvFunctionBinding *first = table ? table->entries : NULL;
    for (EnvFunctionBinding *entry = first; entry; entry = entry->next) {
        if (!function_owner_matches(entry->owner, owner)) continue;
        if (!env_get_function_owned(env, entry->name, env->current_module) &&
            !env_import_function(env, entry->name, &env->functions[entry->target])) return false;
    }
    return true;
}

/* I retain checker allocations independently of mutable symbol/function slots.
 * Untyped blocks are shallowly freed. Only explicitly copied TypeInfo roots
 * use recursive retirement; ordinary borrowed AST annotations stay borrowed. */
struct EnvCheckerAllocation {
    void *allocation;
    void (*release)(void *);
    struct EnvCheckerAllocation *next;
};
static void *own_checker_payload(Environment *env, void *allocation, void (*release)(void *)) {
    if (!allocation) return NULL;
    struct EnvCheckerAllocation *entry = malloc(sizeof *entry);
    if (!entry) {
        fprintf(stderr, "I could not allocate checker ownership metadata\n");
        exit(1);
    }
    entry->allocation = allocation;
    entry->release = release;
    entry->next = env->checker_allocations;
    env->checker_allocations = entry;
    return allocation;
}

void *env_own_checker_allocation(Environment *env, void *allocation) {
    return own_checker_payload(env, allocation, free);
}
static void release_checker_type_info(void *allocation) {
    free_payload_type_info(allocation);
}
TypeInfo *env_own_checker_type_info(Environment *env, TypeInfo *info) {
    return own_checker_payload(env, info, release_checker_type_info);
}

/* Create environment */
Environment *create_environment(void) {
    /* calloc, not malloc: every field below is set explicitly, but zeroing
     * first means a field added to Environment without a matching line here
     * defaults to false/NULL/0 instead of holding allocator garbage. Four
     * fields had already drifted that way -- see the diagnostics block. */
    Environment *env = calloc(1, sizeof(Environment));
    env->symbols = malloc(sizeof(Symbol) * 8);
    env->symbol_count = 0;
    env->symbol_capacity = 8;
    env->functions = malloc(sizeof(Function) * 8);
    env->function_count = 0;
    env->function_capacity = 8;
    env->structs = malloc(sizeof(StructDef) * 8);
    env->struct_count = 0;
    env->struct_capacity = 8;
    env->enums = calloc(8, sizeof(EnumDef));  /* Use calloc to zero-initialize */
    env->enum_count = 0;
    env->enum_capacity = 8;
    env->unions = malloc(sizeof(UnionDef) * 8);
    env->union_count = 0;
    env->union_capacity = 8;
    env->opaque_types = malloc(sizeof(OpaqueTypeDef) * 8);
    env->opaque_type_count = 0;
    env->opaque_type_capacity = 8;
    env->effects = NULL;
    env->effect_count = 0;
    env->effect_capacity = 0;
    env->generic_instances = malloc(sizeof(GenericInstantiation) * 8);
    env->generic_instance_count = 0;
    env->generic_instance_capacity = 8;
    env->generic_func_instances = malloc(sizeof(GenericFuncInstance) * 8);
    env->generic_func_instance_count = 0;
    env->generic_func_instance_capacity = 8;
    env->namespaces = malloc(sizeof(ModuleNamespace) * 8);
    env->namespace_count = 0;
    env->namespace_capacity = 8;
    env->current_module = NULL;  /* Start in global scope */
    
    /* Initialize module tracking for introspection */
    env->modules = NULL;
    env->module_count = 0;
    env->module_capacity = 0;
    env->emit_module_metadata = true;
    env->emit_c_main = true;
    env->current_module_is_unsafe = false;
    
    /* Initialize Phase 3: Module safety warning flags */
    env->warn_unsafe_imports = false;
    env->warn_unsafe_calls = false;
    env->warn_ffi = false;
    env->forbid_unsafe = false;
    env->profile = false;
    env->profile_gprof = false;
    env->profile_output_path = NULL;
    env->trace = false;
    env->profile_runtime = false;
    env->profile_flamegraph_path = NULL;
    env->gpu_target = false;
    env->suppress_shadow_warnings = false;
    
    /* Initialize import tracker */
    env->import_tracker = malloc(sizeof(ImportTracker));
    env->import_tracker->imports = malloc(sizeof(SelectiveImport) * 8);
    env->import_tracker->import_count = 0;
    env->import_tracker->import_capacity = 8;
    
    env->builtins_registered = false;
    env->effect_registry = NULL;

    return env;
}

/* I distinguish non-owning views from the bindings that retire storage. */
static bool env_type_borrows_value(Type type) {
    return type == TYPE_BORROW_SHARED || type == TYPE_BORROW_MUT;
}

static void env_free_value(Value v) {
    if (v.type == VAL_STRING) {
        /* Release GC-managed string if applicable */
        if (gc_is_managed(v.as.string_val)) {
            gc_release(v.as.string_val);
        } else {
            free(v.as.string_val);
        }
        return;
    }
    /* Note: Opaque pointers stored as VAL_INT are NOT released here in interpreter mode
     * because interpreter function-local variables persist in global environment.
     * GC cycle collection will clean them up when the program ends.
     * Compiled code handles opaque lifetimes correctly via scope-based cleanup. */
    if (v.type == VAL_STRUCT) {
        StructValue *sv = v.as.struct_val;
        if (!sv) return;

        for (int j = 0; j < sv->field_count; j++) {

            if (sv->field_values[j].type == VAL_STRING) {
                /* Release GC-managed strings in struct fields */
                if (gc_is_managed(sv->field_values[j].as.string_val)) {
                    gc_release(sv->field_values[j].as.string_val);
                } else {
                    free(sv->field_values[j].as.string_val);
                }
            } else if (sv->field_values[j].type == VAL_FUNCTION) {
                /* I own direct callable copies in normalized record bindings.
                 * Nested records and raw array carriers retain their old policy. */
                env_free_value(sv->field_values[j]);
            }
        }
        release_struct_carrier_names(sv);
        free(sv->field_values);
        free(sv);
        return;
    }
    if (v.type == VAL_FUNCTION) {
        if (v.as.function_val.function_name) {
            free((char*)v.as.function_val.function_name);
        }
        if (v.as.function_val.signature) {
            free_function_signature(v.as.function_val.signature);
        }
        return;
    }
}

/* My shared handles name live environments only until each clears. I use
 * them in this sequential interpreter, never as a persistent root registry. */
typedef struct {
    Environment **items;
    size_t count, capacity;
} EnvValueOwners;
static void journal_failure(void);
static bool env_value_owner_has(const EnvValueOwners *owners, const Environment *env) {
    for (size_t i = 0; i < owners->count; ++i) if (owners->items[i] == env) return true;
    return false;
}
static void env_value_owner_add(EnvValueOwners *owners, Environment *env) {
    if (env_value_owner_has(owners, env)) journal_failure();
    if (owners->count == owners->capacity) {
        size_t next = owners->capacity ? owners->capacity * 2 : 2;
        if (next < owners->capacity || next > SIZE_MAX / sizeof *owners->items) journal_failure();
        Environment **grown = realloc(owners->items, next * sizeof *grown);
        if (!grown) journal_failure();
        owners->items = grown; owners->capacity = next;
    }
    owners->items[owners->count++] = env;
}
static void env_value_owner_remove(EnvValueOwners *owners, Environment *env) {
    for (size_t i = 0; i < owners->count; ++i) {
        if (owners->items[i] != env) continue;
        owners->items[i] = owners->items[--owners->count];
        return;
    }
    journal_failure();
}

#include "eval/record_storage.inc"
#include "eval/value_journal.inc"

/* I defer only explicitly registered binding storage to its owner. */
static void env_release_binding_value(Environment *env, Value value) {
    if (!env_carrier_owns(env, value) && !env_journal_owns(env, value)) env_free_value(value);
}

/* ── Alias-safe static-array reclamation ─────────────────────────────────
 * Static arrays are owned by the interpreter environment, not by one binding:
 * a container and its owned record/string elements can be referenced from
 * several symbols and nested fields at once. At the interpreter lifetime
 * boundary I release each distinct container exactly once, so shared storage
 * is reclaimed without a double free. The type checker separately owns a few
 * placeholder arrays and keeps them out of this pass.
 */
typedef struct {
    const void **freed;
    size_t freed_count, freed_cap;
    Environment *env;
    bool registered_only;
    Array **pending;
    size_t pending_count, pending_capacity;
} EnvArrayReclaim;

struct EnvSharedArray { bool owned; EnvValueOwners owners; };
/* I preserve the original registry allocation layout and refusal contract. */
typedef struct { Array *array; bool owned; } EnvShadowArray;
struct EnvShadowArrays {
    EnvShadowArray *arrays;
    size_t count, capacity, owned_count;
};

static void env_array_ownership_failure(void) {
    fputs("I could not track array reclamation.\n", stderr);
    exit(1);
}

static size_t env_array_pointer_hash(const void *pointer, size_t capacity) {
    uintptr_t bits = (uintptr_t)pointer >> 3;
    bits ^= bits >> 16;
    return (size_t)(bits * (uintptr_t)0x9e3779b1u) & (capacity - 1);
}

static size_t env_shadow_array_slot(const EnvShadowArray *arrays, size_t capacity,
                                   const Array *array) {
    size_t slot = env_array_pointer_hash(array, capacity);
    while (arrays[slot].array && arrays[slot].array != array)
        slot = (slot + 1) & (capacity - 1);
    return slot;
}

static EnvShadowArray *env_shadow_array_entry(const Environment *env, const Array *array) {
    if (!env || !env->shadow_arrays || !array) return NULL;
    struct EnvShadowArrays *owner = env->shadow_arrays;
    if (!owner->capacity) return NULL;
    EnvShadowArray *entry = &owner->arrays[env_shadow_array_slot(owner->arrays, owner->capacity, array)];
    return entry->array ? entry : NULL;
}

static EnvArrayReference *env_array_reference(Environment *env, Array *array, bool create) {
    struct EnvValueJournal *journal = env ? env->value_journal : NULL;
    if (!journal && !create) return NULL;
    if (!journal) {
        journal = calloc(1, sizeof *journal);
        if (!journal) env_array_ownership_failure();
        env->value_journal = journal;
    }
    if (create && (!journal->array_ref_capacity || journal->array_ref_count >= journal->array_ref_capacity / 2)) {
        size_t next = journal->array_ref_capacity ? journal->array_ref_capacity * 2 : 32;
        if (next < journal->array_ref_capacity || next > SIZE_MAX / sizeof *journal->array_refs) env_array_ownership_failure();
        EnvArrayReference *grown = calloc(next, sizeof *grown);
        if (!grown) env_array_ownership_failure();
        for (size_t i = 0; i < journal->array_ref_capacity; ++i) {
            EnvArrayReference old = journal->array_refs[i];
            if (!old.array) continue;
            size_t slot = env_array_pointer_hash(old.array, next);
            while (grown[slot].array) slot = (slot + 1) & (next - 1);
            grown[slot] = old;
        }
        free(journal->array_refs); journal->array_refs = grown; journal->array_ref_capacity = next;
    }
    if (!journal->array_ref_capacity) return NULL;
    size_t slot = env_array_pointer_hash(array, journal->array_ref_capacity);
    while (journal->array_refs[slot].array && journal->array_refs[slot].array != array)
        slot = (slot + 1) & (journal->array_ref_capacity - 1);
    EnvArrayReference *entry = &journal->array_refs[slot];
    if (!entry->array && create) { entry->array = array; ++journal->array_ref_count; }
    return entry->array ? entry : NULL;
}
static EnvSharedArray *env_shared_array(const Environment *env, const Array *array) {
    EnvArrayReference *ref = env_array_reference((Environment *)env, (Array *)array, false);
    return ref ? ref->shared : NULL;
}
static bool env_shadow_array_owned(const Environment *env, const EnvShadowArray *entry) {
    if (!entry) return false;
    EnvSharedArray *shared = env_shared_array(env, entry->array);
    return shared ? shared->owned : entry->owned;
}
static void env_shadow_array_detach(Environment *env, Array *array) {
    EnvArrayReference *entry = env_array_reference(env, array, false);
    if (!entry || !entry->shared) return;
    EnvSharedArray *shared = entry->shared;
    env_value_owner_remove(&shared->owners, env);
    if (!shared->owners.count) { free(shared->owners.items); free(shared); }
    entry->shared = NULL;
}
static EnvShadowArray *env_shadow_array_new_handle(Environment *env, Array *array) {
    if (!env->shadow_arrays) {
        env->shadow_arrays = calloc(1, sizeof *env->shadow_arrays);
        if (!env->shadow_arrays) env_array_ownership_failure();
    }
    struct EnvShadowArrays *owner = env->shadow_arrays;
    EnvShadowArray *existing = env_shadow_array_entry(env, array);
    if (existing) return existing;
    if (!owner->capacity || owner->count >= owner->capacity / 2) {
        if (owner->capacity > SIZE_MAX / 2) env_array_ownership_failure();
        size_t next = owner->capacity ? owner->capacity * 2 : 32;
        if (next > SIZE_MAX / sizeof *owner->arrays) env_array_ownership_failure();
        EnvShadowArray *grown = calloc(next, sizeof *grown);
        if (!grown) env_array_ownership_failure();
        for (size_t i = 0; i < owner->capacity; ++i)
            if (owner->arrays[i].array)
                grown[env_shadow_array_slot(grown, next, owner->arrays[i].array)] = owner->arrays[i];
        free(owner->arrays); owner->arrays = grown; owner->capacity = next;
    }
    EnvShadowArray *entry = &owner->arrays[env_shadow_array_slot(owner->arrays, owner->capacity, array)];
    *entry = (EnvShadowArray){.array = array}; ++owner->count;
    return entry;
}
static void env_shadow_array_disown(Environment *env, EnvShadowArray *entry) {
    if (!entry) return;
    EnvSharedArray *shared = env_shared_array(env, entry->array);
    if (shared) shared->owned = false;
    if (entry->owned) { entry->owned = false; --env->shadow_arrays->owned_count; }
}
void env_register_shadow_array(Environment *env, Array *array) {
    if (!env || !array || env_carrier_enabled(env)) return;
    EnvShadowArray *entry = env_shadow_array_new_handle(env, array);
    if (env_shadow_array_owned(env, entry)) return;
    env_shadow_array_detach(env, array);
    if (!entry->owned) ++env->shadow_arrays->owned_count;
    entry->owned = true;
}
static void env_share_array_node(Environment *from, Environment *to, Array *array) {
    EnvShadowArray *source = env_shadow_array_entry(from, array);
    if (!env_shadow_array_owned(from, source)) return;
    EnvSharedArray *shared = env_shared_array(from, array);
    EnvShadowArray *other = env_shadow_array_entry(to, array);
    if (env_shadow_array_owned(to, other)) {
        if (!shared || shared != env_shared_array(to, array)) env_array_ownership_failure();
        return;
    }
    EnvShadowArray *target = env_shadow_array_new_handle(to, array);
    env_shadow_array_detach(to, array);
    if (!shared) {
        shared = calloc(1, sizeof *shared);
        if (!shared) env_array_ownership_failure();
        shared->owned = true; env_value_owner_add(&shared->owners, from);
        env_array_reference(from, array, true)->shared = shared;
    }
    env_value_owner_add(&shared->owners, to);
    env_array_reference(to, array, true)->shared = shared;
    if (!target->owned) ++to->shadow_arrays->owned_count;
    target->owned = true;
}
bool env_owns_shadow_array(const Environment *env, const Array *array) {
    return env_shadow_array_owned(env, env_shadow_array_entry(env, array));
}

static size_t s_static_array_reclaims;

size_t env_static_array_reclaim_count(void) {
    return s_static_array_reclaims + nl_carrier_values_reclaimed_arrays();
}

/* The type checker owns a few placeholder arrays through the explicit checker
 * allocation list; those are freed there and must not be reclaimed twice. */
static bool env_is_checker_allocation(Environment *env, const void *ptr) {
    if (!ptr) return false;
    for (struct EnvCheckerAllocation *entry = env->checker_allocations;
         entry; entry = entry->next) {
        if (entry->allocation == ptr) return true;
    }
    return false;
}

static size_t env_ptrset_slot(const void **set, size_t capacity, const void *ptr) {
    size_t slot = env_array_pointer_hash(ptr, capacity);
    while (set[slot] && set[slot] != ptr) slot = (slot + 1) & (capacity - 1);
    return slot;
}

static bool env_ptrset_has(const void **set, size_t capacity, const void *ptr) {
    return capacity && ptr && set[env_ptrset_slot(set, capacity, ptr)] == ptr;
}

static void env_ptrset_add(const void ***set, size_t *count, size_t *cap, const void *ptr) {
    if (!ptr || env_ptrset_has(*set, *cap, ptr)) return;
    if (!*cap || *count >= *cap / 2) {
        if (*cap > SIZE_MAX / 2) env_array_ownership_failure();
        size_t next = *cap ? *cap * 2 : 32;
        if (next > SIZE_MAX / sizeof(**set)) env_array_ownership_failure();
        const void **grown = calloc(next, sizeof *grown);
        if (!grown) env_array_ownership_failure();
        for (size_t i = 0; i < *cap; ++i)
            if ((*set)[i]) grown[env_ptrset_slot(grown, next, (*set)[i])] = (*set)[i];
        free((void *)*set);
        *set = grown;
        *cap = next;
    }
    (*set)[env_ptrset_slot(*set, *cap, ptr)] = ptr;
    ++*count;
}

static void env_shadow_push_value(Value **pending, size_t *count, size_t *capacity,
                                  Value value) {
    if (value.type != VAL_ARRAY && value.type != VAL_STRUCT &&
        value.type != VAL_UNION && value.type != VAL_TUPLE && value.type != VAL_HASHMAP) return;
    if (*count == *capacity) {
        if (*capacity > SIZE_MAX / 2) env_array_ownership_failure();
        size_t next = *capacity ? *capacity * 2 : 16;
        if (next > SIZE_MAX / sizeof **pending) env_array_ownership_failure();
        Value *grown = realloc(*pending, next * sizeof *grown);
        if (!grown) env_array_ownership_failure();
        *pending = grown; *capacity = next;
    }
    (*pending)[(*count)++] = value;
}

/* I transfer constructor custody at an actual unmanaged write. Integer fields
 * are scalars here; typed list writes export their payload before hiding it. */
static void env_transfer_shadow_graph(Environment *env, Environment *to, Value root, bool export_arrays) {
    if (!env || ((!env->shadow_arrays || !env->shadow_arrays->owned_count) && !env->value_journal)) return;
    Value *pending = NULL;
    size_t count = 0, capacity = 0;
    EnvArrayReclaim seen = {0};
    env_shadow_push_value(&pending, &count, &capacity, root);
    while (count) {
        Value value = pending[--count];
        const void *key = value.type == VAL_ARRAY ? (void *)value.as.array_val :
            value.type == VAL_STRUCT ? (void *)value.as.struct_val :
            value.type == VAL_UNION ? (void *)value.as.union_val :
            value.type == VAL_HASHMAP ? (void *)(intptr_t)value.as.int_val : (void *)value.as.tuple_val;
        if (!key || env_ptrset_has(seen.freed, seen.freed_cap, key)) continue;
        env_ptrset_add(&seen.freed, &seen.freed_count, &seen.freed_cap, key);
        if (to) env_journal_share_node(env, to, value);
        else if (value.type != VAL_HASHMAP || export_arrays) env_journal_export_node(env, value);
        Value *fields = NULL;
        int field_count = 0;
        if (value.type == VAL_ARRAY) {
            Array *array = value.as.array_val;
            EnvShadowArray *entry = env_shadow_array_entry(env, array);
            if (to) env_share_array_node(env, to, array);
            else if (export_arrays) env_shadow_array_disown(env, entry);
            if (array->length < 0 || array->length > array->capacity ||
                (array->length && !array->data)) env_array_ownership_failure();
            for (int i = 0; i < array->length; ++i) {
                Value child = create_void();
                child.type = array->element_type;
                switch (array->element_type) {
                    case VAL_ARRAY: child = ((Value *)array->data)[i]; break;
                    case VAL_STRUCT: child.as.struct_val = ((StructValue **)array->data)[i]; break;
                    case VAL_UNION: child.as.union_val = ((UnionValue **)array->data)[i]; break;
                    case VAL_TUPLE: child.as.tuple_val = ((TupleValue **)array->data)[i]; break;
                    case VAL_HASHMAP: child.as.int_val = ((long long *)array->data)[i]; break;
                    default: continue;
                }
                env_shadow_push_value(&pending, &count, &capacity, child);
            }
        } else if (value.type == VAL_STRUCT) {
            fields = value.as.struct_val->field_values;
            field_count = value.as.struct_val->field_count;
        } else if (value.type == VAL_UNION) {
            fields = value.as.union_val->field_values;
            field_count = value.as.union_val->field_count;
        } else if (value.type == VAL_TUPLE) {
            fields = value.as.tuple_val->elements;
            field_count = value.as.tuple_val->element_count;
        }
        if (field_count < 0 || (field_count && !fields)) env_array_ownership_failure();
        for (int i = 0; i < field_count; ++i)
            env_shadow_push_value(&pending, &count, &capacity, fields[i]);
    }
    free(pending);
    free(seen.freed);
}

static void env_export_shadow_graph(Environment *env, Value value, bool export_arrays) {
    env_transfer_shadow_graph(env, NULL, value, export_arrays);
}
void env_share_value_graph(Environment *from, Environment *to, Value value) {
    if (!from || !to || from == to) return;
    /* Private carriers retain their separate transfer policy. A default node
     * passed to one leaves default custody rather than acquiring a second
     * owner in a disabled registry. */
    if (env_carrier_enabled(from) || env_carrier_enabled(to)) {
        env_export_shadow_graph(from, value, true);
        return;
    }
    env_transfer_shadow_graph(from, to, value, true);
}
void env_share_owned_store(Environment *env, Value container, Value value) {
    if (!env || (value.type != VAL_ARRAY && value.type != VAL_STRUCT &&
                 value.type != VAL_UNION && value.type != VAL_TUPLE && value.type != VAL_HASHMAP)) return;
    EnvValueOwners *owners = NULL;
    if (container.type == VAL_ARRAY) {
        EnvShadowArray *entry = env_shadow_array_entry(env, container.as.array_val);
        EnvSharedArray *shared = env_shared_array(env, container.as.array_val);
        if (env_shadow_array_owned(env, entry) && shared) owners = &shared->owners;
    } else {
        JournalValue *body = journal_find(env, container);
        if (body && body->owned && body->owners.count) owners = &body->owners;
    }
    if (!owners) return;
    for (size_t i = 0; i < owners->count; ++i)
        if (owners->items[i] != env) env_share_value_graph(env, owners->items[i], value);
}

void env_export_shadow_value(Environment *env, Value value) {
    env_export_shadow_graph(env, value, true);
}

/* I preserve legacy C integer map views after transferring their typed graph. */
void env_export_c_value(Environment *env, Value *root) {
    if (!env || !root) return;
    env_export_shadow_value(env, *root);
    if (root->type == VAL_HASHMAP) { root->type = VAL_INT; return; }
    Value *pending = NULL; size_t count = 0, capacity = 0;
    EnvArrayReclaim seen = {0};
    env_shadow_push_value(&pending, &count, &capacity, *root);
    while (count) {
        Value value = pending[--count];
        const void *key = value.type == VAL_ARRAY ? (void *)value.as.array_val : journal_key(value);
        if (!key || env_ptrset_has(seen.freed, seen.freed_cap, key)) continue;
        env_ptrset_add(&seen.freed, &seen.freed_count, &seen.freed_cap, key);
        if (value.type == VAL_ARRAY) {
            Array *array = value.as.array_val;
            if (array->length < 0 || array->length > array->capacity ||
                (array->length && !array->data)) env_array_ownership_failure();
            if (array->element_type == VAL_HASHMAP) { array->element_type = VAL_INT; continue; }
            for (int i = 0; i < array->length; ++i) {
                Value child = create_void();
                switch (array->element_type) {
                    case VAL_ARRAY: child = ((Value *)array->data)[i]; break;
                    case VAL_STRUCT: child.type = VAL_STRUCT; child.as.struct_val = ((StructValue **)array->data)[i]; break;
                    case VAL_UNION: child.type = VAL_UNION; child.as.union_val = ((UnionValue **)array->data)[i]; break;
                    case VAL_TUPLE: child.type = VAL_TUPLE; child.as.tuple_val = ((TupleValue **)array->data)[i]; break;
                    default: continue;
                }
                env_shadow_push_value(&pending, &count, &capacity, child);
            }
        } else {
            Value *fields; int fields_count; journal_fields(value, &fields, &fields_count);
            if (fields_count < 0 || (fields_count && !fields)) env_array_ownership_failure();
            for (int i = 0; i < fields_count; ++i) {
                if (fields[i].type == VAL_HASHMAP) fields[i].type = VAL_INT;
                else env_shadow_push_value(&pending, &count, &capacity, fields[i]);
            }
        }
    }
    free(pending); free(seen.freed);
}

/* A retained global/C binding preserves the old environment-owned array
 * lifetime. Its record/union/tuple views keep their separate C lifetime. */
static void env_export_journal_value(Environment *env, Value value) {
    if (env && env->value_journal) env_export_shadow_graph(env, value, false);
}

/* I release one static array's storage, its owned elements and any nested
 * arrays. The freed set keeps shared containers from being released twice. */
static void env_queue_array(EnvArrayReclaim *ctx, Array *array) {
    if (!array) return;
    if (ctx->pending_count == ctx->pending_capacity) {
        if (ctx->pending_capacity > SIZE_MAX / 2) env_array_ownership_failure();
        size_t next = ctx->pending_capacity ? ctx->pending_capacity * 2 : 16;
        if (next > SIZE_MAX / sizeof *ctx->pending) env_array_ownership_failure();
        Array **grown = realloc(ctx->pending, next * sizeof *grown);
        if (!grown) env_array_ownership_failure();
        ctx->pending = grown; ctx->pending_capacity = next;
    }
    ctx->pending[ctx->pending_count++] = array;
}

static void env_release_array(EnvArrayReclaim *ctx, Array *root) {
    env_queue_array(ctx, root);
    while (ctx->pending_count) {
        Array *arr = ctx->pending[--ctx->pending_count];
        EnvShadowArray *entry = env_shadow_array_entry(ctx->env, arr);
        if (ctx->registered_only && !env_shadow_array_owned(ctx->env, entry)) continue;
        EnvSharedArray *shared = env_shared_array(ctx->env, arr);
        if (shared && shared->owners.count > 1 && shared->owned) continue;
        if (env_ptrset_has(ctx->freed, ctx->freed_cap, arr)) continue;
        env_ptrset_add(&ctx->freed, &ctx->freed_count, &ctx->freed_cap, arr);
        env_shadow_array_disown(ctx->env, entry);
        s_static_array_reclaims++;

        if (arr->element_type == VAL_ARRAY) {
            Value *elems = (Value *)arr->data;
            for (int i = 0; i < arr->length; i++) {
                if (elems[i].type == VAL_ARRAY) env_queue_array(ctx, elems[i].as.array_val);
            }
        } else if (arr->element_type == VAL_STRUCT) {
            StructValue **elems = (StructValue **)arr->data;
            for (int i = 0; i < arr->length; i++) {
                StructValue *sv = elems[i];
                if (!sv) continue;
                for (int j = 0; j < sv->field_count; j++) {
                    if (sv->field_values[j].type == VAL_ARRAY)
                        env_queue_array(ctx, sv->field_values[j].as.array_val);
                }
                Value element = create_void(); element.type = VAL_STRUCT; element.as.struct_val = sv;
                if (env_journal_owns(ctx->env, element)) continue;
                for (int j = 0; j < sv->field_count; j++) {

                    Value f = sv->field_values[j];
                    if (f.type == VAL_STRING) {
                        if (gc_is_managed(f.as.string_val)) gc_release(f.as.string_val);
                        else free(f.as.string_val);
                    }
                }
                release_struct_carrier_names(sv);
                free(sv->field_values);

                free(sv);
            }
        } else if (arr->element_type == VAL_FUNCTION) {
            Value *elems = (Value *)arr->data;
            for (int i = 0; i < arr->length; ++i) env_free_value(elems[i]);
        } else if (arr->element_type == VAL_STRING) {
            char **elems = (char **)arr->data;
            for (int i = 0; i < arr->length; i++) free(elems[i]);
        }
        free(arr->data);
        free(arr);
    }
}

/* I release arrays reachable through an owning value without freeing that
 * value's own container; the ordinary value teardown still owns the record,
 * union or tuple header. */
static void env_release_value_arrays(EnvArrayReclaim *ctx, Value root) {
    Value *pending = NULL;
    size_t count = 0, capacity = 0;
    const void **seen = NULL;
    size_t seen_count = 0, seen_capacity = 0;
    env_shadow_push_value(&pending, &count, &capacity, root);
    while (count) {
        Value value = pending[--count];
        if (value.type == VAL_ARRAY) { env_release_array(ctx, value.as.array_val); continue; }
        const void *key = journal_key(value);
        if (!key || env_ptrset_has(seen, seen_capacity, key)) continue;
        env_ptrset_add(&seen, &seen_count, &seen_capacity, key);
        Value *fields; int fields_count;
        journal_fields(value, &fields, &fields_count);
        for (int i = 0; i < fields_count; ++i)
            env_shadow_push_value(&pending, &count, &capacity, fields[i]);
    }
    free(pending); free(seen);
}

void env_reclaim_static_arrays(Environment *env) {
    if (!env || env_carrier_enabled(env)) return;
    EnvArrayReclaim ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.env = env;
    for (int i = 0; i < env->symbol_count; i++) {
        if (env_type_borrows_value(env->symbols[i].type)) continue;
        Value v = env->symbols[i].value;
        if (v.type == VAL_ARRAY && env_is_checker_allocation(env, v.as.array_val))
            continue;
        env_release_value_arrays(&ctx, v);
    }
    if (env->shadow_arrays) {
        ctx.registered_only = true;
        for (size_t i = 0; i < env->shadow_arrays->capacity; ++i)
            if (env_shadow_array_owned(env, &env->shadow_arrays->arrays[i]))
                env_release_array(&ctx, env->shadow_arrays->arrays[i].array);
        for (size_t i = 0; i < env->shadow_arrays->capacity; ++i)
            env_shadow_array_detach(env, env->shadow_arrays->arrays[i].array);
        free(env->shadow_arrays->arrays);
        free(env->shadow_arrays);
        env->shadow_arrays = NULL;
    }
    free(ctx.freed);
    free(ctx.pending);
}

/* I clear variable owners between evaluations without retiring declarations. */
void env_clear_variables(Environment *env) {
    if (!env) return;
    env_symbol_index_invalidate(env);
    env_reclaim_static_arrays(env);
    for (int i = 0; i < env->symbol_count; i++) {
        free(env->symbols[i].name);
        free(env->symbols[i].struct_type_name);
        if (!env_type_borrows_value(env->symbols[i].type))
            env_release_binding_value(env, env->symbols[i].value);
    }
    env->symbol_count = 0;
    env_journal_clear(env);
}

/* Free environment */
void free_environment(Environment *env) {
    checked_borrow_end(env);
    nl_service_ownership_free(env->service_ownership);
    nl_service_body_check_free(env->service_bodies);
    nl_service_namespace_free(env->service_namespace);
    nl_file_source_snapshots_free(env->service_inputs);
    for (int i = 0; i < env->service_origin_count; ++i) free(env->service_origins[i]);
    env_symbol_index_invalidate(env);
    env_clear_variables(env);
    env_carrier_close(env);
    free(env->symbols);
    if (env->import_tracker) {
        free(env->import_tracker->imports);
        free(env->import_tracker);
    }

    for (int i = 0; i < env->function_count; i++) {
        /* Note: function names are not owned by environment - they point to AST */
        /* Freeing them causes double-free crashes */
    }
    if (env->function_imports) {
        EnvFunctionBinding *entry = env->function_imports->entries;
        while (entry) {
            EnvFunctionBinding *next = entry->next;
            free(entry->name); free(entry->owner); free(entry);
            entry = next;
        }
        free(env->function_imports->buckets);
        free(env->function_imports);
    }
    function_index_free(env);
    free(env->functions);
    
    for (int i = 0; i < env->struct_count; i++) {
        free(env->structs[i].name);
        free(env->structs[i].original_name);
        for (int j = 0; j < env->structs[i].field_count; j++) {
            free(env->structs[i].field_names[j]);
        }
        free(env->structs[i].field_names);
        free(env->structs[i].field_types);
        if (env->structs[i].field_type_names) {
            for (int j = 0; j < env->structs[i].field_count; j++)
                free(env->structs[i].field_type_names[j]);
            free(env->structs[i].field_type_names);
        }
        free(env->structs[i].field_element_types);
        free(env->structs[i].module_name);
    }
    free(env->structs);

    /* I own these registered copies. Complete parameter/result annotations
     * remain borrowed from the AST; original_name is checker-owned below. */
    for (int i = 0; i < env->effect_count; i++) {
        EffectDef *effect = &env->effects[i];
        for (int j = 0; j < effect->op_count; j++) {
            EffectOp *operation = &effect->ops[j];
            for (int k = 0; k < operation->param_count; k++)
                free(operation->params[k].name);
            free(operation->params);
            free(operation->name);
            free(operation->return_type_name);
        }
        free(effect->ops);
        free(effect->name);
        free(effect->module_name);
    }
    free(env->effects);
    
    while (env->effect_imports) {
        EffectImport *item = env->effect_imports;
        env->effect_imports = item->next;
        free(item->name); free(item->owner_module); free(item->target_name); free(item);
    }
    while (env->enum_imports) {
        EnumImport *item = env->enum_imports;
        env->enum_imports = item->next;
        free(item->name); free(item->owner_module); free(item->target_name); free(item);
    }
    for (int i = 0; i < env->enum_count; i++) {
        free(env->enums[i].name);
        free(env->enums[i].original_name);
        for (int j = 0; j < env->enums[i].variant_count; j++) {
            free(env->enums[i].variant_names[j]);
        }
        free(env->enums[i].variant_names);
        free(env->enums[i].variant_values);
    }
    free(env->enums);
    
    /* Free unions */
    for (int i = 0; i < env->union_count; i++) {
        free(env->unions[i].name);
        free(env->unions[i].original_name);
        for (int j = 0; j < env->unions[i].variant_count; j++) {
            free(env->unions[i].variant_names[j]);
            if (env->unions[i].variant_field_type_info && env->unions[i].variant_field_type_info[j]) {
                for (int k = 0; k < env->unions[i].variant_field_counts[j]; ++k)
                    free_payload_type_info(env->unions[i].variant_field_type_info[j][k]);
                free(env->unions[i].variant_field_type_info[j]);
            }
            if (env->unions[i].variant_field_names && env->unions[i].variant_field_names[j]) {
                for (int k = 0; k < env->unions[i].variant_field_counts[j]; k++) {
                    free(env->unions[i].variant_field_names[j][k]);
                }
                free(env->unions[i].variant_field_names[j]);
            }
            if (env->unions[i].variant_field_types && env->unions[i].variant_field_types[j]) {
                free(env->unions[i].variant_field_types[j]);
            }
            if (env->unions[i].variant_field_type_names && env->unions[i].variant_field_type_names[j]) {
                for (int k = 0; k < env->unions[i].variant_field_counts[j]; k++)
                    free(env->unions[i].variant_field_type_names[j][k]);
                free(env->unions[i].variant_field_type_names[j]);
            }
        }
        free(env->unions[i].variant_field_type_info);
        if (env->unions[i].variant_names) free(env->unions[i].variant_names);
        if (env->unions[i].variant_field_counts) free(env->unions[i].variant_field_counts);
        if (env->unions[i].variant_field_names) free(env->unions[i].variant_field_names);
        if (env->unions[i].variant_field_types) free(env->unions[i].variant_field_types);
        free(env->unions[i].variant_field_type_names);
        for (int j = 0; j < env->unions[i].generic_param_count; j++)
            free(env->unions[i].generic_params[j]);
        free(env->unions[i].generic_params);
        free(env->unions[i].module_name);
    }
    free(env->unions);
    
    /* Free generic instantiations */
    for (int i = 0; i < env->generic_instance_count; i++) {
        free(env->generic_instances[i].generic_name);
        free(env->generic_instances[i].type_args);
        free(env->generic_instances[i].concrete_name);
        free_payload_type_info(env->generic_instances[i].type_info);
        if (env->generic_instances[i].type_arg_names) {
            for (int j = 0; j < env->generic_instances[i].type_arg_count; j++) {
                if (env->generic_instances[i].type_arg_names[j]) {
                    free(env->generic_instances[i].type_arg_names[j]);
                }
            }
            free(env->generic_instances[i].type_arg_names);
        }
    }
    free(env->generic_instances);

    /* Free generic function instances */
    if (env->generic_func_instances) {
        for (int i = 0; i < env->generic_func_instance_count; i++) {
            GenericFuncInstance *inst = &env->generic_func_instances[i];
            free(inst->orig_name);
            free(inst->mono_name);
            free_function_signature(inst->signature);
            for (int j = 0; j < inst->binding_count; j++) {
                free(inst->var_names[j]);
                if (inst->bound_type_names[j]) free(inst->bound_type_names[j]);
            }
            free(inst->var_names);
            free(inst->bound_types);
            free(inst->bound_type_names);
        }
        free(env->generic_func_instances);
    }

    /* Free opaque types */
    for (int i = 0; i < env->opaque_type_count; i++) {
        free(env->opaque_types[i].name);
        free(env->opaque_types[i].c_type_name);
    }
    free(env->opaque_types);

    /* Free namespaces */
    for (int i = 0; i < env->namespace_count; i++) {
        free(env->namespaces[i].alias);
        free(env->namespaces[i].owner_module);
        free(env->namespaces[i].module_name);
        for (int j = 0; j < env->namespaces[i].function_count; j++) {
            free(env->namespaces[i].function_names[j]);
        }
        free(env->namespaces[i].function_names);
        for (int j = 0; j < env->namespaces[i].struct_count; j++) {
            free(env->namespaces[i].struct_names[j]);
        }
        free(env->namespaces[i].struct_names);
        for (int j = 0; j < env->namespaces[i].enum_count; j++) {
            free(env->namespaces[i].enum_names[j]);
        }
        free(env->namespaces[i].enum_names);
        for (int j = 0; j < env->namespaces[i].union_count; j++) {
            free(env->namespaces[i].union_names[j]);
        }
        free(env->namespaces[i].union_names);
    }
    free(env->namespaces);

    /* Free module metadata */
    if (env->modules) {
        for (int i = 0; i < env->module_count; i++) {
            free(env->modules[i].name);
            free(env->modules[i].path);
            if (env->modules[i].exported_functions) {
                for (int j = 0; j < env->modules[i].function_count; j++) {
                    free(env->modules[i].exported_functions[j]);
                }
                free(env->modules[i].exported_functions);
            }
            if (env->modules[i].exported_structs) {
                for (int j = 0; j < env->modules[i].struct_count; j++) {
                    free(env->modules[i].exported_structs[j]);
                }
                free(env->modules[i].exported_structs);
            }
        }
        free(env->modules);
    }

    while (env->checker_allocations) {
        struct EnvCheckerAllocation *entry = env->checker_allocations;
        env->checker_allocations = entry->next;
        entry->release(entry->allocation);
        free(entry);
    }
    free(env);
}

/* I separate a failed importer's aliases from successfully loaded dependencies.
 * Declaration checking then appends to those retained dependency tables. */
struct EnvModuleCheckpoint {
    char *owner, *path;
    int namespaces;
    EnvFunctionBinding *function_imports;
    EnumImport *enum_imports;
    EffectImport *effect_imports;
    GlobalImport *global_imports;
    Environment before;
    Symbol *symbols;
    Function *functions;
    ModuleInfo *modules;
    bool declarations;
};

struct EnvModuleCheckpoint *env_module_checkpoint(Environment *env, const char *owner, const char *path) {
    struct EnvModuleCheckpoint *mark = calloc(1, sizeof *mark);
    if (!mark) return NULL;
    mark->owner = owner ? strdup(owner) : NULL;
    mark->path = path ? strdup(path) : NULL;
    if ((owner && !mark->owner) || (path && !mark->path)) { env_module_commit(mark); return NULL; }
    mark->namespaces = env->namespace_count;
    mark->function_imports = env->function_imports ? env->function_imports->entries : NULL;
    mark->enum_imports = env->enum_imports;
    mark->effect_imports = env->effect_imports;
    mark->global_imports = env->global_imports;
    return mark;
}

bool env_module_checkpoint_declarations(Environment *env, struct EnvModuleCheckpoint *mark) {
    mark->before = *env;
    if (env->function_count) {
        mark->functions = malloc((size_t)env->function_count * sizeof *mark->functions);
        if (!mark->functions) return false;
        memcpy(mark->functions, env->functions, (size_t)env->function_count * sizeof *mark->functions);
    }
    if (env->module_count) {
        mark->modules = malloc((size_t)env->module_count * sizeof *mark->modules);
        if (!mark->modules) return false;
        memcpy(mark->modules, env->modules, (size_t)env->module_count * sizeof *mark->modules);
    }
    if (env->symbol_count) {
        mark->symbols = calloc((size_t)env->symbol_count, sizeof *mark->symbols);
        if (!mark->symbols) return false;
        for (int i = 0; i < env->symbol_count; ++i) {
            mark->symbols[i] = env->symbols[i];
            mark->symbols[i].name = env->symbols[i].name ? strdup(env->symbols[i].name) : NULL;
            mark->symbols[i].struct_type_name = env->symbols[i].struct_type_name ? strdup(env->symbols[i].struct_type_name) : NULL;
            if ((env->symbols[i].name && !mark->symbols[i].name) ||
                (env->symbols[i].struct_type_name && !mark->symbols[i].struct_type_name)) return false;
        }
    }
    mark->declarations = true;
    return true;
}

void env_module_commit(struct EnvModuleCheckpoint *mark) {
    if (!mark) return;
    if (mark->symbols) for (int i = 0; i < mark->before.symbol_count; ++i) {
        free(mark->symbols[i].name); free(mark->symbols[i].struct_type_name);
    }
    free(mark->symbols); free(mark->functions); free(mark->modules);
    free(mark->owner); free(mark->path); free(mark);
}

/* I fail closed if I cannot retain the ownership required for rollback. */
static void *module_rollback_copy(const void *table, int count, size_t width) {
    if (!count) return NULL;
    if (count < 0 || (size_t)count > SIZE_MAX / width) abort();
    void *copy = malloc((size_t)count * width);
    if (!copy) {
        fprintf(stderr, "I cannot allocate module rollback ownership.\n");
        exit(1);
    }
    memcpy(copy, table, (size_t)count * width);
    return copy;
}

void env_module_rollback(Environment *env, struct EnvModuleCheckpoint *mark) {
    if (!mark) return;
    if (mark->declarations) {
        Environment *retired = calloc(1, sizeof *retired);
        if (!retired) { fprintf(stderr, "I cannot allocate module rollback ownership.\n"); exit(1); }
        /* My ordinary environment destructor owns every appended declaration.
         * I copy table suffixes, never free an interior allocation pointer. */
#define RETIRE_TABLE(field, count) do { \
    int first = mark->before.count; \
    if (env->count < first) abort(); \
    retired->count = env->count - first; \
    retired->field = module_rollback_copy(retired->count ? env->field + first : NULL, \
                                         retired->count, sizeof *env->field); \
    env->count = first; \
} while (0)
        RETIRE_TABLE(symbols, symbol_count);
        RETIRE_TABLE(functions, function_count);
        RETIRE_TABLE(structs, struct_count);
        RETIRE_TABLE(enums, enum_count);
        RETIRE_TABLE(unions, union_count);
        RETIRE_TABLE(opaque_types, opaque_type_count);
        RETIRE_TABLE(effects, effect_count);
        RETIRE_TABLE(generic_instances, generic_instance_count);
        RETIRE_TABLE(generic_func_instances, generic_func_instance_count);
        RETIRE_TABLE(namespaces, namespace_count);
        RETIRE_TABLE(modules, module_count);
#undef RETIRE_TABLE
        env_symbol_index_invalidate(env);
        function_index_free(env);
        for (int i = 0; i < env->symbol_count; ++i) {
            free(env->symbols[i].name); free(env->symbols[i].struct_type_name);
            env->symbols[i] = mark->symbols[i];
            mark->symbols[i].name = mark->symbols[i].struct_type_name = NULL;
        }
        if (env->function_count)
            memcpy(env->functions, mark->functions, (size_t)env->function_count * sizeof *env->functions);
        for (int i = 0; i < env->module_count; ++i) {
            ModuleInfo *live = &env->modules[i], *saved = &mark->modules[i];
            while (live->function_count > saved->function_count) free(live->exported_functions[--live->function_count]);
            while (live->struct_count > saved->struct_count) free(live->exported_structs[--live->struct_count]);
            live->has_ffi = saved->has_ffi; live->is_unsafe = saved->is_unsafe;
        }
        env->builtins_registered = mark->before.builtins_registered;
        env->current_module_is_unsafe = mark->before.current_module_is_unsafe;
        /* All new checker payloads leave with the retired declaration suffix. */
        struct EnvCheckerAllocation **tail = &env->checker_allocations;
        while (*tail != mark->before.checker_allocations) tail = &(*tail)->next;
        retired->checker_allocations = env->checker_allocations == mark->before.checker_allocations ? NULL : env->checker_allocations;
        *tail = NULL;
        env->checker_allocations = mark->before.checker_allocations;
        env->global_imports = mark->before.global_imports;
        free_environment(retired);
    }
    /* I withdraw only this failed importer's new aliases. Child modules and
     * aliases that preceded this load retain their source and slot identities. */
    struct EnvFunctionImport *imports = env->function_imports;
    if (imports) {
        EnvFunctionBinding **entry = &imports->entries;
        while (*entry != mark->function_imports) {
            EnvFunctionBinding *item = *entry;
            if (function_owner_matches(item->owner, mark->owner)) {
                *entry = item->next; free(item->name); free(item->owner); free(item); --imports->count;
            } else entry = &item->next;
        }
        memset(imports->buckets, 0, imports->capacity * sizeof *imports->buckets);
        for (EnvFunctionBinding *item = imports->entries; item; item = item->next) {
            size_t bucket = item->hash & (imports->capacity - 1);
            item->bucket_next = imports->buckets[bucket]; imports->buckets[bucket] = item;
        }
    }
#define WITHDRAW_ALIASES(field, type, stop) do { \
    type **entry = &env->field; \
    while (*entry != mark->stop) { \
        type *item = *entry; \
        if (function_owner_matches(item->owner_module, mark->owner)) { \
            *entry = item->next; free(item->name); free(item->owner_module); free(item->target_name); free(item); \
        } else entry = &item->next; \
    } \
} while (0)
    WITHDRAW_ALIASES(enum_imports, EnumImport, enum_imports);
    WITHDRAW_ALIASES(effect_imports, EffectImport, effect_imports);
#undef WITHDRAW_ALIASES
    GlobalImport **global = &env->global_imports;
    while (*global != mark->global_imports) {
        GlobalImport *item = *global;
        if (mark->path && !strcmp(item->owner_file, mark->path)) {
            *global = item->next;
            struct EnvCheckerAllocation **owned = &env->checker_allocations;
            while (*owned && (*owned)->allocation != item) owned = &(*owned)->next;
            if (*owned) { struct EnvCheckerAllocation *found = *owned; *owned = found->next; found->release(found->allocation); free(found); }
        } else global = &item->next;
    }
    for (int i = mark->namespaces; i < env->namespace_count;) {
        if (!function_owner_matches(env->namespaces[i].owner_module, mark->owner)) { ++i; continue; }
        Environment *retired = calloc(1, sizeof *retired);
        if (!retired) { fprintf(stderr, "I cannot allocate module rollback ownership.\n"); exit(1); }
        retired->namespace_count = 1;
        retired->namespaces = module_rollback_copy(&env->namespaces[i], 1, sizeof *env->namespaces);
        memmove(env->namespaces + i, env->namespaces + i + 1,
                (size_t)(--env->namespace_count - i) * sizeof *env->namespaces);
        free_environment(retired);
    }
    env_module_commit(mark);
}

/* Define variable */
void env_define_var(Environment *env, const char *name, Type type, bool is_mut, Value value) {
    env_define_var_with_element_type(env, name, type, TYPE_UNKNOWN, is_mut, value);
}

void env_define_var_with_element_type(Environment *env, const char *name, Type type, Type element_type, bool is_mut, Value value) {
    env_define_var_with_type_info(env, name, type, element_type, NULL, is_mut, value);
}

/* I skip only an allocation that no environment binding has ever held.
 * All publication paths mark before another evaluated binding can observe it.
 * A set bit is conservative across scopes and environments; I still scan. */
static bool env_string_binding_seen(Value value) {
    return value.type == VAL_STRING && value.as.string_val &&
        gc_is_managed(value.as.string_val) &&
        (gc_get_header(value.as.string_val)->flags & GC_FLAG_ENV_STRING_BOUND) != 0;
}

void env_note_string_binding(Value value) {
    if (value.type == VAL_STRING && value.as.string_val && gc_is_managed(value.as.string_val))
        gc_get_header(value.as.string_val)->flags |= GC_FLAG_ENV_STRING_BOUND;
}

/* The most recent symbol with this name defined in the file currently being
 * processed. Used where "the same variable, seen again" is the question --
 * which is only ever true within one file. Matching by name alone lets a
 * definition inherit metadata from an unrelated symbol in another module,
 * which is the same cross-file confusion that made source-position lookups
 * wrong. */
static Symbol *env_get_var_same_file(Environment *env, const char *name) {
    return symbol_lookup(env, name, true);
}

static Value create_struct_owned_impl(Environment *owner, const char *name, char **fields, Value *values, int count, bool private_storage, const StructValue *metadata_source);

static void env_define_var_impl(Environment *env, const char *name, Type type, Type element_type, TypeInfo *type_info, bool is_mut, Value value, bool retain_string_aliases, bool adopt_record_literal, bool runtime_binding) {
    /* A declared map view does not register or adopt its C-owned payload. */
    if (type == TYPE_HASHMAP && value.type == VAL_INT) value.type = VAL_HASHMAP;
    /* Borrowed parameters retain their caller's identity and do not own its storage. */
    if (value.type == VAL_STRUCT && value.as.struct_val &&
        type != TYPE_BORROW_SHARED && type != TYPE_BORROW_MUT) {
        if (!adopt_record_literal) {
            StructValue *sv = value.as.struct_val;
            bool private_storage = runtime_binding && !env_carrier_enabled(env);
#ifdef NANO_DISABLE_PRIVATE_RECORD_STORAGE
            private_storage = false;
#endif
            value = runtime_binding ? create_struct_owned_impl(env, sv->struct_name, sv->field_names, sv->field_values, sv->field_count, private_storage, sv) :
                create_struct(sv->struct_name, sv->field_names, sv->field_values, sv->field_count);
        }
        if (adopt_record_literal && env_carrier_owns(env, value))
            env_carrier_hold(env, nl_carrier_value(value));
        else
            env_carrier_track_binding(env, value);
    }
    if (env->symbol_count >= env->symbol_capacity) {
        env->symbol_capacity *= 2;
        env->symbols = realloc(env->symbols, sizeof(Symbol) * env->symbol_capacity);
    }

    if (!env_type_borrows_value(type) && env_carrier_retain_string(env, value))
        retain_string_aliases = false;
    Symbol sym;
    sym.name = strdup(name);
    sym.type = type;
    sym.struct_type_name = NULL;  /* Initialize to NULL (set later for struct types) */
    sym.element_type = element_type;  /* Store element type for arrays */
    sym.type_info = type_info;  /* Store full type info for complex types (tuples, etc.) */
    sym.is_mut = is_mut;
    sym.value = value;
    sym.runtime_binding = runtime_binding;
    sym.is_global = false;
    sym.global_declaration = NULL;
    sym.is_used = false;  /* Initialize as unused */
    sym.is_resource = false;  /* Will be set by type checker if type is a resource struct */
    sym.resource_state = RESOURCE_UNUSED;  /* Initialize resource state */
    sym.from_c_header = false;  /* Not from C header (normal nanolang variable) */
    sym.def_line = 0;     /* Will be set by type checker if needed */
    sym.def_column = 0;
    sym.flow_start_line = 0;
    sym.flow_start_column = 0;
    sym.scope_end_line = 0;
    sym.scope_end_column = 0;
    sym.def_file = env->current_file;   /* NULL when no file is in scope */

    /* WORKAROUND: Check if symbol already exists and preserve/update metadata */
    /* This handles a bug where symbols are added multiple times during type-checking.
     * When a symbol is re-added, preserve or update struct_type_name to maintain type information. */
    Symbol *existing = env_get_var_same_file(env, name);
    if (existing) {
        /* If existing has struct_type_name but new one doesn't, preserve it */
        if (existing->struct_type_name && !sym.struct_type_name) {
            sym.struct_type_name = strdup(existing->struct_type_name);
        }
        /* If new one has struct_type_name but existing doesn't, update the existing symbol instead */
        else if (!existing->struct_type_name && sym.struct_type_name) {
            /* Update the existing symbol with the new metadata */
            existing->struct_type_name = strdup(sym.struct_type_name);
            existing->type = sym.type;
            existing->element_type = sym.element_type;
            existing->type_info = sym.type_info;
            existing->is_mut = sym.is_mut;
            existing->value = sym.value;
            env_note_string_binding(sym.value);
            /* Don't add a new symbol - we updated the existing one */
            return;
        }
    }
    
    /* GC refcount fix: If this string value is already referenced by another
     * variable in the environment, increment refcount to prevent use-after-free
     * when one variable is later reassigned. Handles: let s = (func); let mut r = s */
    if (retain_string_aliases && !env_type_borrows_value(type) &&
        env_string_binding_seen(value)) {
        for (int i = 0; i < env->symbol_count; i++) {
            if (env->symbols[i].value.type == VAL_STRING &&
                env->symbols[i].value.as.string_val == value.as.string_val) {
                gc_retain(value.as.string_val);
                break;
            }
        }
    }

    env->symbols[env->symbol_count++] = sym;
    env_note_string_binding(value);
}

/* I elide alias scans only for completed STRING constructors in my evaluator. */
static bool evaluated_string_is_fresh(ASTNode *expression, Value value) {
    if (!expression || value.type != VAL_STRING || value.is_return || value.is_break || value.is_continue)
        return false;
    if (expression->type == AST_STRING) return true;
    return expression->type == AST_PREFIX_OP && expression->as.prefix_op.op == TOKEN_PLUS &&
           expression->as.prefix_op.arg_count == 2;
}

/* I adopt a completed literal after its constructor has copied owned fields.
 * Identifiers, calls and propagated control flow keep their copying policy. */
static bool evaluated_record_is_fresh(ASTNode *expression, Value value) {
    return expression && expression->type == AST_STRUCT_LITERAL &&
        value.type == VAL_STRUCT && value.as.struct_val &&
        !value.is_return && !value.is_break && !value.is_continue;
}

void env_define_var_with_type_info(Environment *env, const char *name, Type type, Type element_type, TypeInfo *type_info, bool is_mut, Value value) {
    env_define_var_impl(env, name, type, element_type, type_info, is_mut, value, true, false, false);
}

void env_define_evaluated_var(Environment *env, const char *name, Type type, Type element_type,
                              TypeInfo *type_info, bool is_mut, Value value, ASTNode *expression) {
    env_define_var_impl(env, name, type, element_type, type_info, is_mut, value,
                        !evaluated_string_is_fresh(expression, value),
                        evaluated_record_is_fresh(expression, value), false);
}

/* I construct a fresh allocation here; an existing binding cannot alias it. */
void env_define_string_copy(Environment *env, const char *name, Type type, bool is_mut, const char *text) {
    env_define_var_impl(env, name, type, TYPE_UNKNOWN, NULL, is_mut, create_string(text), false, false, false);
}

void env_define_runtime_var(Environment *env, const char *name, Type type, bool is_mut, Value value) {
    env_define_var_impl(env, name, type, TYPE_UNKNOWN, NULL, is_mut, value, true, false, true);
}

void env_define_evaluated_runtime_var(Environment *env, const char *name, Type type, Type element_type,
                                     TypeInfo *info, bool is_mut, Value value, ASTNode *expression, bool runtime_binding) {
    env_define_evaluated_runtime_var_with_record_origin(env, name, type, element_type,
        info, is_mut, value, expression, runtime_binding, false);
}

void env_define_evaluated_runtime_var_with_record_origin(Environment *env, const char *name,
        Type type, Type element_type, TypeInfo *info, bool is_mut, Value value,
        ASTNode *expression, bool runtime_binding, bool record_snapshot) {
    /* My evaluator's explicit snapshot proof cannot adopt a C/global/borrowed
     * binding or an unregistered root. Other callers keep their copy policy. */
    bool adopt_snapshot = record_snapshot && runtime_binding && expression &&
        expression->type == AST_CALL && value.type == VAL_STRUCT && value.as.struct_val &&
        !value.is_return && !value.is_break && !value.is_continue &&
        type != TYPE_BORROW_SHARED && type != TYPE_BORROW_MUT &&
        (env_carrier_owns(env, value) || env_journal_owns(env, value));
    env_define_var_impl(env, name, type, element_type, info, is_mut, value,
                        !evaluated_string_is_fresh(expression, value),
                        evaluated_record_is_fresh(expression, value) || adopt_snapshot, runtime_binding);
    if (!runtime_binding) env_export_journal_value(env, env->symbols[env->symbol_count - 1].value);
}

/* Get variable */
Symbol *env_get_var(Environment *env, const char *name) {
    return symbol_lookup(env, name, false);
}

/* I select current storage by declaration identity, independent of caller names. */
Symbol *env_get_declared_global(Environment *env, const ASTNode *declaration) {
    if (!env || !declaration) return NULL;
    for (int i = env->symbol_count - 1; i >= 0; --i)
        if (env->symbols[i].global_declaration == declaration) return &env->symbols[i];
    return NULL;
}

void env_set_current_file(Environment *env, const char *path) {
    if (env) env->current_file = path;
}

const char *env_current_file(Environment *env) {
    return env ? env->current_file : NULL;
}

/* I retain import spellings separately from the declaration and runtime storage. */
bool env_import_global(Environment *env, const char *owner_file, const char *name, ASTNode *declaration) {
    if (!env || !owner_file || !name || !declaration) return false;
    for (GlobalImport *item = env->global_imports; item; item = item->next) {
        if (!strcmp(item->owner_file, owner_file) && !strcmp(item->name, name))
            return item->declaration == declaration;
    }
    size_t owner_size = strlen(owner_file) + 1, name_size = strlen(name) + 1;
    GlobalImport *item = calloc(1, sizeof *item + owner_size + name_size);
    if (!item) return false;
    char *strings = (char *)(item + 1);
    memcpy(strings, owner_file, owner_size);
    memcpy(strings + owner_size, name, name_size);
    item->owner_file = strings;
    item->name = strings + owner_size;
    item->declaration = declaration;
    item->next = env->global_imports;
    env->global_imports = env_own_checker_allocation(env, item);
    return true;
}

const GlobalImport *env_lookup_global_import_at(Environment *env, const char *owner_file, const char *name) {
    if (!env || !owner_file || !name) return NULL;
    for (GlobalImport *item = env->global_imports; item; item = item->next) {
        if (!strcmp(item->name, name) && !strcmp(item->owner_file, owner_file)) return item;
    }
    return NULL;
}

Symbol *env_global_import_symbol_at(Environment *env, const char *owner_file, const char *name) {
    const GlobalImport *import = env_lookup_global_import_at(env, owner_file, name);
    if (!import) return NULL;
    for (int i = env->symbol_count - 1; i >= 0; --i) {
        if (env->symbols[i].global_declaration == import->declaration) return &env->symbols[i];
    }
    return NULL;
}

const GlobalImport *env_lookup_global_import(Environment *env, const char *name) {
    return env_lookup_global_import_at(env, env_current_file(env), name);
}

Symbol *env_global_import_symbol(Environment *env, const char *name) {
    return env_global_import_symbol_at(env, env_current_file(env), name);
}

/* I resolve immutable literals by declaration identity, never by a module's
 * unqualified symbol name. A visible receiver still denotes an ordinary value. */
ASTNode *env_qualified_import_literal(Environment *env, ASTNode *expr) {
    if (!expr || expr->type != AST_FIELD_ACCESS) return NULL;
    ASTNode *receiver = expr->as.field_access.object;
    const char *field = expr->as.field_access.field_name;
    if (!receiver || receiver->type != AST_IDENTIFIER || !field ||
        env_get_var_visible_at(env, receiver->as.identifier, receiver->line, receiver->column)) return NULL;
    const char *owner = env_current_file(env);
    if (!owner) return NULL;
    size_t prefix_length = strlen(receiver->as.identifier);
    for (const GlobalImport *item = env->global_imports; item; item = item->next) {
        if (strcmp(item->owner_file, owner) ||
            strncmp(item->name, receiver->as.identifier, prefix_length) ||
            item->name[prefix_length] != '.' ||
            strcmp(item->name + prefix_length + 1, field)) continue;
        ASTNode *declaration = item->declaration;
        if (!declaration || declaration->type != AST_LET || declaration->as.let.is_mut) return NULL;
        ASTNode *value = declaration->as.let.value;
        if (!value) return NULL;
        switch (value->type) {
            case AST_NUMBER:
            case AST_FLOAT:
            case AST_BOOL:
            case AST_STRING:
                return value;
            default:
                return NULL;
        }
    }
    return NULL;
}

Symbol *env_get_var_visible_at(Environment *env, const char *name, int line, int column) {
    if (!env || !name) return NULL;
    if (line <= 0) return env_get_var(env, name);

    /* Pick the most recently-defined symbol that is "visible" at this source location.
     * "Visible" here is a best-effort approximation used by later compilation stages
     * (e.g., transpilation) to avoid picking locals from later functions.
     */
    /* Prefer symbols that have a real source location (def_line > 0).
     * Some symbols are inserted without locations (def_line == 0), and if we keep all
     * function-locals across the compilation unit, those "unknown location" symbols can
     * incorrectly shadow well-scoped locals in earlier functions.
     */
    Symbol *best_unknown = NULL;
    /* I visit only this name's hash chain, in the original newest-first order.
     * Locations and files remain live symbol facts, never cached decisions. */
    struct EnvSymbolIndex *index = symbol_index_sync(env);
    uint64_t hash = symbol_name_hash(name);
    int head = index ? index->heads[hash & (index->bucket_count - 1)] : env->symbol_count;

    /* Pass 1: from most-recent to oldest, return first visible symbol WITH a source location. */
    for (int next = head; next;) {
        int slot = next - 1;
        Symbol *sym = &env->symbols[slot];
        next = index ? index->links[slot].previous : slot;
        if (index && index->links[slot].hash != hash) continue;
        if (!sym->name) continue;
        if (safe_strcmp(sym->name, name) != 0) continue;

        int sline = sym->flow_start_line > 0 ? sym->flow_start_line : sym->def_line;
        int scol = sym->flow_start_line > 0 ? sym->flow_start_column : sym->def_column;
        if (sline <= 0) {
            continue;
        }

        /* Line numbers only mean something inside one file. Comparing a
         * position in the file being processed against a definition in some
         * other module returns whichever unrelated symbol happens to sit at a
         * lower line there -- which is how an imported function's parameter
         * `a` picked up an `a` from the main program and inherited its type,
         * silently lowering float arithmetic to integer opcodes. A symbol from
         * another file is not visible here at all; one with no file recorded
         * still reaches the fallback below, which is what keeps builtins and
         * anything registered without a location working. */
        if (sym->def_file && env->current_file
                && strcmp(sym->def_file, env->current_file) != 0) {
            continue;
        }

        if (sline > line) continue;
        if (sline == line && column > 0 && scol > column) continue;
        if (sym->scope_end_line > 0 &&
            (line > sym->scope_end_line ||
             (line == sym->scope_end_line && column >= sym->scope_end_column))) continue;

        return sym;
    }

    Symbol *imported = env_global_import_symbol(env, name);
    if (imported) return imported;

    /* Pass 2: fall back to most-recent symbol without a source location. */
    for (int next = head; next;) {
        int slot = next - 1;
        Symbol *sym = &env->symbols[slot];
        next = index ? index->links[slot].previous : slot;
        if (index && index->links[slot].hash != hash) continue;
        if (!sym->name) continue;
        if (safe_strcmp(sym->name, name) != 0) continue;

        if (sym->def_line > 0) continue;
        if (sym->scope_end_line > 0 &&
            (line > sym->scope_end_line ||
             (line == sym->scope_end_line && column >= sym->scope_end_column))) continue;

        best_unknown = sym;
        break;
    }

    return best_unknown;
}

/* Set variable value */
static void env_set_binding_impl(Environment *env, Symbol *sym, Value value, bool retain_string_aliases) {
    if (sym) {
        /* I rebind a non-owning view without retiring or retaining its target.
         * Mutability/type permission remains the checker's existing contract. */
        if (env_type_borrows_value(sym->type)) {
            sym->value = value;
            env_note_string_binding(value);
            return;
        }
        /* I keep the binding's ownership when its STRING pointer is unchanged. */
        if (value.type == VAL_STRING && sym->value.type == VAL_STRING &&
            value.as.string_val == sym->value.as.string_val) {
            sym->value = value;
            env_note_string_binding(value);
            return;
        }
        /* I copy before releasing the old binding, including self-assignment
         * and a record field borrowed from that binding. */
        if (value.type == VAL_STRUCT && value.as.struct_val) {
            StructValue *sv = value.as.struct_val;
            value = sym->runtime_binding ? env_create_owned_struct(env, sv->struct_name, sv->field_names, sv->field_values, sv->field_count) :
                create_struct(sv->struct_name, sv->field_names, sv->field_values, sv->field_count);
        env_carrier_track_binding(env, value);
        }
        if (env_carrier_retain_string(env, value)) retain_string_aliases = false;
        env_release_binding_value(env, sym->value);
        sym->value = value;
        if (!sym->runtime_binding) env_export_journal_value(env, value);

        /* GC refcount fix: If the new string value is already referenced by
         * another variable, increment refcount to prevent use-after-free.
         * Handles: set x y where y is a string variable */
        if (retain_string_aliases && env_string_binding_seen(value)) {
            for (int i = 0; i < env->symbol_count; i++) {
                if (&env->symbols[i] != sym &&
                    env->symbols[i].value.type == VAL_STRING &&
                    env->symbols[i].value.as.string_val == value.as.string_val) {
                    gc_retain(value.as.string_val);
                    break;
                }
            }
        }
        env_note_string_binding(value);
    }
}

void env_set_var(Environment *env, const char *name, Value value) {
    env_set_binding_impl(env, env_get_var(env, name), value, true);
}

void env_set_evaluated_var(Environment *env, const char *name, Value value, ASTNode *expression) {
    env_set_evaluated_binding(env, env_get_var(env, name), value, expression);
}

void env_set_evaluated_binding(Environment *env, Symbol *binding, Value value, ASTNode *expression) {
    env_set_binding_impl(env, binding, value, !evaluated_string_is_fresh(expression, value));
}

/* Check if a name is a built-in function (known to the typechecker) */
bool is_builtin_function(const char *name) {
    if (!name) {
        return false;
    }
    const BuiltinEntry *e = builtin_find(name);
    return e && (e->flags & BUILTIN_LANG);
}

/* Helper function to check if a string is in a list */
static bool module_string_list_contains(char **items, int count, const char *name) {
    if (!items || count <= 0 || !name) return false;
    for (int i = 0; i < count; i++) {
        if (items[i] && strcmp(items[i], name) == 0) {
            return true;
        }
    }
    return false;
}

/* Define function */
void env_define_function(Environment *env, Function func) {
    if (env->function_count >= env->function_capacity) {
        env->function_capacity *= 2;
        env->functions = realloc(env->functions, sizeof(Function) * env->function_capacity);
        if (!env->functions) {
            fprintf(stderr, "Error: Out of memory reallocating functions array\n");
            exit(1);
        }
    }

    env->functions[env->function_count++] = func;
    
    /* Add to module's exported functions list if public and module exists */
    if (func.is_pub && func.module_name) {
        ModuleInfo *mod = env_get_module(env, func.module_name);
        if (mod) {
            /* Check if function is already in the list (avoid duplicates) */
            if (!module_string_list_contains(mod->exported_functions, mod->function_count, func.name)) {
                /* Grow array to accommodate one more element */
                mod->exported_functions = realloc(mod->exported_functions, sizeof(char*) * (mod->function_count + 1));
                mod->exported_functions[mod->function_count++] = strdup(func.name);
            }
        }
    }
}

static bool namespace_owned_by(const ModuleNamespace *ns, const char *owner) {
    return (!ns->owner_module && !owner) ||
           (ns->owner_module && owner && strcmp(ns->owner_module, owner) == 0);
}

/* Get function */
Function *env_get_function_at(Environment *env, const char *name, int line, int column) {
    if (!name) {
        return NULL;
    }

    /* I retain imported runtime references with a spelling my lexer cannot
     * produce. This selector is local to this environment's stable slots. */
    if (!strncmp(name, "#function:", 10)) {
        const char *digit = name + 10;
        size_t slot = 0;
        if (!*digit) return NULL;
        for (; *digit; ++digit) {
            if (*digit < '0' || *digit > '9' || slot > (SIZE_MAX - 9) / 10) return NULL;
            slot = slot * 10 + (size_t)(*digit - '0');
        }
        return slot < (size_t)env->function_count ? &env->functions[slot] : NULL;
    }

    /* Check for Module.function pattern */
    const char *dot = strchr(name, '.');
    if (dot) {
        char module_alias[256];
        size_t module_len = dot - name;
        if (module_len >= sizeof(module_alias)) {
            module_len = sizeof(module_alias) - 1;
        }
        strncpy(module_alias, name, module_len);
        module_alias[module_len] = '\0';
        
        /* Find namespace */
        for (int i = 0; i < env->namespace_count; i++) {
            if (namespace_owned_by(&env->namespaces[i], env->current_module) &&
                strcmp(env->namespaces[i].alias, module_alias) == 0) {
                return env_get_function_owned(env, dot + 1, env->namespaces[i].module_name);
            }
        }
        /* Module alias not found */
        return NULL;
    }

    /* I permit this non-reserved declaration only in its own module. */
    if (strcmp(name, "array_push") == 0 || builtin_is_array_operation(name)) {
        Function *function = function_named(env, name, env->current_module, true, true, line, column);
        if (function) return function;
    }

    /* I retain a real declaration's signature before cached builtin metadata.
     * Synthetic registered builtins have neither a body nor an extern boundary. */
    Function *declared = function_named(env, name, env->current_module, true, false, line, column);
    if (declared && (declared->body || declared->is_extern)) return declared;
    Function *imported = function_imported(env, name, env->current_module);
    if (imported && (imported->body || imported->is_extern)) return imported;

    /* Check built-in functions via unified registry (only BUILTIN_LANG entries) */
    for (int i = 0; i < builtin_registry_count; i++) {
        if (!(builtin_registry[i].flags & BUILTIN_LANG)) continue;
        if (builtin_registry[i].name[0] == name[0] &&
            safe_strcmp(builtin_registry[i].name, name) == 0) {
            /* Create static function objects for built-ins */
            static Function func_cache[256];
            static Parameter fixed_params[256][4];
            static bool initialized[256] = {false};
            if ((size_t)i >= sizeof func_cache / sizeof func_cache[0]) return NULL;

            if (!initialized[i]) {
                func_cache[i].name = (char *)builtin_registry[i].name;
                func_cache[i].param_count = builtin_registry[i].arity;
                func_cache[i].return_type = builtin_registry[i].return_type;
                func_cache[i].params = NULL;
                /* I retain fixed STRING/FLOAT operands while leaving INT
                 * placeholders for polymorphic builtins unspecified. These
                 * borrowed cache parameters are not environment-owned. */
                const BuiltinEntry *entry = &builtin_registry[i];
                if (entry->arity <= sizeof entry->param_types / sizeof entry->param_types[0]) {
                    bool has_fixed = false;
                    for (uint8_t parameter = 0; parameter < entry->arity; ++parameter)
                        if (entry->param_types[parameter] == TYPE_STRING ||
                            entry->param_types[parameter] == TYPE_FLOAT) has_fixed = true;
                    if (has_fixed) {
                        for (uint8_t parameter = 0; parameter < entry->arity; ++parameter) {
                            fixed_params[i][parameter].name = "argument";
                            fixed_params[i][parameter].type = entry->param_types[parameter] == TYPE_STRING ||
                                entry->param_types[parameter] == TYPE_FLOAT
                                ? entry->param_types[parameter] : TYPE_UNKNOWN;
                            fixed_params[i][parameter].element_type = TYPE_UNKNOWN;
                        }
                        func_cache[i].params = fixed_params[i];
                    }
                }
                func_cache[i].body = NULL;
                func_cache[i].shadow_test = NULL;
                initialized[i] = true;
            }

            return &func_cache[i];
        }
    }

    return declared ? declared : function_named(env, name, NULL, false, false, line, column);
}

Function *env_get_function(Environment *env, const char *name) {
    return env_get_function_at(env, name, 0, 0);
}

/* I share push identity across inference and native lowering. */
bool env_array_push_is_builtin(Environment *env, int line, int column) {
    if (env_get_var_visible_at(env, "array_push", line, column)) return false;
    Function *function = env_get_function(env, "array_push");
    return !function || !function->body;
}

/* I classify a call only after lexical and declared function resolution. */
const char *env_array_operation(Environment *env, ASTNode *call) {
    if (!call || call->type != AST_CALL || call->as.call.func_expr ||
        !builtin_is_array_operation(call->as.call.name)) return "";
    const char *name = call->as.call.name;
    if (env_get_var_visible_at(env, name, call->line, call->column)) return "";
    Function *function = env_get_function_at(env, name, call->line, call->column);
    if (function && (function->body || function->is_extern)) return "";
    return builtin_array_operation(name);
}

/* Value creation functions */
Value create_int(long long val) {
    Value v;
    v.type = VAL_INT;
    v.is_return = false;
    v.is_break = false;
    v.is_continue = false;
    v.as.int_val = val;
    return v;
}

Value create_float(double val) {
    Value v;
    v.type = VAL_FLOAT;
    v.is_return = false;
    v.is_break = false;
    v.is_continue = false;
    v.as.float_val = val;
    return v;
}

Value create_bool(bool val) {
    Value v;
    v.type = VAL_BOOL;
    v.is_return = false;
    v.is_break = false;
    v.is_continue = false;
    v.as.bool_val = val;
    return v;
}

Value create_string(const char *val) {
    Value v;
    v.type = VAL_STRING;
    v.is_return = false;
    v.is_break = false;
    v.is_continue = false;

    /* Use GC allocation for all dynamically created strings */
    size_t len = strlen(val);
    char *gc_str = gc_alloc_string(len);
    if (gc_str) {
        memcpy(gc_str, val, len);
        gc_str[len] = '\0';
        v.as.string_val = gc_str;
    } else {
        /* Fallback to empty string on allocation failure */
        v.as.string_val = gc_alloc_string(0);
    }

    return v;
}

Value create_void(void) {
    Value v;
    v.type = VAL_VOID;
    v.is_return = false;
    v.is_break = false;
    v.is_continue = false;
    return v;
}

Value create_array(ValueType elem_type, int length, int capacity) {
    Value v;
    v.type = VAL_ARRAY;
    v.is_return = false;
    v.is_break = false;
    v.is_continue = false;
    v.as.array_val = malloc(sizeof(Array));
    v.as.array_val->element_type = elem_type;
    v.as.array_val->is_byte_array = false;
    v.as.array_val->length = length;
    v.as.array_val->capacity = capacity > length ? capacity : length;
    
    /* Allocate data based on element type */
    size_t elem_size;
    switch (elem_type) {
        case VAL_HASHMAP:
        case VAL_INT:    elem_size = sizeof(long long); break;
        case VAL_FLOAT:  elem_size = sizeof(double); break;
        case VAL_BOOL:   elem_size = sizeof(bool); break;
        case VAL_STRING: elem_size = sizeof(char*); break;
        case VAL_ARRAY:
        case VAL_FUNCTION: elem_size = sizeof(Value); break;
        default:         elem_size = sizeof(void*); break;
    }
    v.as.array_val->data = calloc(v.as.array_val->capacity, elem_size);
    
    return v;
}

static void struct_carrier_allocation_failure(void) {
    fputs("I could not allocate an interpreter record.\n", stderr);
    abort();
}

typedef struct { size_t names, values; } StructCarrierLayout;
static StructCarrierLayout struct_carrier_layout_source(const char *name, char **fields, int field_count,
        const StructValue *source, bool *canonical) {
    if (!name || field_count < 0 || (field_count && !fields)) struct_carrier_allocation_failure();
    size_t count = (size_t)field_count;
    if (count > SIZE_MAX / sizeof(char *) || count > SIZE_MAX / sizeof(Value)) struct_carrier_allocation_failure();
    size_t pointers = count * sizeof(char *);
    bool packed = source && source->packed_names && source->struct_name == name &&
        source->field_names == fields && source->field_count == field_count;
    uintptr_t base = (uintptr_t)fields;
    if (packed && (pointers > UINTPTR_MAX - base || (uintptr_t)name != base + pointers)) packed = false;
    size_t bytes = pointers, length = strlen(name);
    if (length >= SIZE_MAX - bytes) struct_carrier_allocation_failure();
    bytes += length + 1;
    for (size_t i = 0; i < count; ++i) {
        if (!fields[i]) struct_carrier_allocation_failure();
        if (packed && (bytes > UINTPTR_MAX - base || (uintptr_t)fields[i] != base + bytes)) packed = false;
        length = strlen(fields[i]);
        if (length >= SIZE_MAX - bytes) struct_carrier_allocation_failure();
        bytes += length + 1;
    }
    if (canonical) *canonical = packed;
    return (StructCarrierLayout){bytes, count ? count * sizeof(Value) : 1};
}
static StructCarrierLayout struct_carrier_layout(const char *name, char **fields, int field_count) {
    return struct_carrier_layout_source(name, fields, field_count, NULL, NULL);
}
#define NANO_SHORT_RECORD_NAMES 1
static inline void copy_struct_name_bytes(char *destination, const char *source, size_t bytes) {
#ifndef NANO_DISABLE_SHORT_RECORD_NAMES
    /* I read and write only the supplied span, including its terminator. */
    if (bytes <= 16) {
        if (bytes >= 8) {
            memcpy(destination, source, 8);
            memcpy(destination + bytes - 8, source + bytes - 8, 8);
        } else if (bytes >= 4) {
            memcpy(destination, source, 4);
            memcpy(destination + bytes - 4, source + bytes - 4, 4);
        } else if (bytes >= 2) {
            memcpy(destination, source, 2);
            memcpy(destination + bytes - 2, source + bytes - 2, 2);
        } else if (bytes) {
            destination[0] = source[0];
        }
        return;
    }
#endif
    memcpy(destination, source, bytes);
}
static void struct_carrier_initialize(StructValue *record, char *storage, Value *values,
        const char *name, char **fields, int field_count) {
    record->field_names = (char **)storage; record->field_values = values;
    record->field_count = field_count; record->packed_names = true;
    char *next = storage + (size_t)field_count * sizeof(char *);
    size_t length = strlen(name) + 1; record->struct_name = next;
    copy_struct_name_bytes(next, name, length); next += length;
    for (int i = 0; i < field_count; ++i) {
        length = strlen(fields[i]) + 1; record->field_names[i] = next;
        copy_struct_name_bytes(next, fields[i], length); next += length;
    }
}
/* I preserve independent ordinary allocations for every public constructor. */
StructValue *allocate_struct_carrier(const char *name, char **fields, int field_count) {
    StructCarrierLayout layout = struct_carrier_layout(name, fields, field_count);
    StructValue *record = malloc(sizeof *record);
    char *storage = malloc(layout.names);
    Value *values = malloc(layout.values);
    if (!record || !storage || !values) struct_carrier_allocation_failure();
    struct_carrier_initialize(record, storage, values, name, fields, field_count);
    return record;
}
#define NANO_PACKED_RECORD_COPY 1
#define NANO_PRIVATE_VALUE_COPY 1
#define NANO_PACKED_NAME_SPANS 1
static inline void copy_struct_packed_name_bytes(char *destination, const char *source, size_t bytes) {
#ifndef NANO_DISABLE_PACKED_NAME_SPANS
    /* I keep one exact copy while exposing small spans to my compiler. */
#define NANO_COPY_NAME_SPAN(n) case n: memcpy(destination, source, n); return;
    switch (bytes) {
        case 0: return;
        NANO_COPY_NAME_SPAN(1) NANO_COPY_NAME_SPAN(2) NANO_COPY_NAME_SPAN(3) NANO_COPY_NAME_SPAN(4)
        NANO_COPY_NAME_SPAN(5) NANO_COPY_NAME_SPAN(6) NANO_COPY_NAME_SPAN(7) NANO_COPY_NAME_SPAN(8)
        NANO_COPY_NAME_SPAN(9) NANO_COPY_NAME_SPAN(10) NANO_COPY_NAME_SPAN(11) NANO_COPY_NAME_SPAN(12)
        NANO_COPY_NAME_SPAN(13) NANO_COPY_NAME_SPAN(14) NANO_COPY_NAME_SPAN(15) NANO_COPY_NAME_SPAN(16)
        NANO_COPY_NAME_SPAN(17) NANO_COPY_NAME_SPAN(18) NANO_COPY_NAME_SPAN(19) NANO_COPY_NAME_SPAN(20)
        NANO_COPY_NAME_SPAN(21) NANO_COPY_NAME_SPAN(22) NANO_COPY_NAME_SPAN(23) NANO_COPY_NAME_SPAN(24)
        NANO_COPY_NAME_SPAN(25) NANO_COPY_NAME_SPAN(26) NANO_COPY_NAME_SPAN(27) NANO_COPY_NAME_SPAN(28)
        NANO_COPY_NAME_SPAN(29) NANO_COPY_NAME_SPAN(30) NANO_COPY_NAME_SPAN(31) NANO_COPY_NAME_SPAN(32)
        NANO_COPY_NAME_SPAN(33) NANO_COPY_NAME_SPAN(34) NANO_COPY_NAME_SPAN(35) NANO_COPY_NAME_SPAN(36)
        NANO_COPY_NAME_SPAN(37) NANO_COPY_NAME_SPAN(38) NANO_COPY_NAME_SPAN(39) NANO_COPY_NAME_SPAN(40)
        NANO_COPY_NAME_SPAN(41) NANO_COPY_NAME_SPAN(42) NANO_COPY_NAME_SPAN(43) NANO_COPY_NAME_SPAN(44)
        NANO_COPY_NAME_SPAN(45) NANO_COPY_NAME_SPAN(46) NANO_COPY_NAME_SPAN(47) NANO_COPY_NAME_SPAN(48)
        NANO_COPY_NAME_SPAN(49) NANO_COPY_NAME_SPAN(50) NANO_COPY_NAME_SPAN(51) NANO_COPY_NAME_SPAN(52)
        NANO_COPY_NAME_SPAN(53) NANO_COPY_NAME_SPAN(54) NANO_COPY_NAME_SPAN(55) NANO_COPY_NAME_SPAN(56)
        NANO_COPY_NAME_SPAN(57) NANO_COPY_NAME_SPAN(58) NANO_COPY_NAME_SPAN(59) NANO_COPY_NAME_SPAN(60)
        NANO_COPY_NAME_SPAN(61) NANO_COPY_NAME_SPAN(62) NANO_COPY_NAME_SPAN(63) NANO_COPY_NAME_SPAN(64)
        default: break;
    }
#undef NANO_COPY_NAME_SPAN
#endif
    memcpy(destination, source, bytes);
}
static void struct_carrier_initialize_packed(StructValue *record, char *storage, Value *values,
        const StructValue *source, StructCarrierLayout layout) {
    size_t pointers = (size_t)source->field_count * sizeof(char *);
    char *names = storage + pointers;
    record->field_names = (char **)storage;
    record->field_values = values;
    record->field_count = source->field_count;
    record->packed_names = true;
    record->struct_name = names;
    /* I copy characters, then rebuild pointers into my independent storage. */
    copy_struct_packed_name_bytes(names, source->struct_name, layout.names - pointers);
    for (int i = 0; i < source->field_count; ++i) {
        size_t offset = (size_t)((uintptr_t)source->field_names[i] - (uintptr_t)source->struct_name);
        record->field_names[i] = names + offset;
    }
}
static StructValue *allocate_binding_struct(Environment *owner, const char *name,
        char **fields, int count, RecordStorageBlock **slot, const StructValue *metadata_source) {
    bool canonical = false;
    StructCarrierLayout layout = struct_carrier_layout_source(name, fields, count, metadata_source, &canonical);
    size_t values_span = count ? layout.values : sizeof(Value);
    if (layout.names > SIZE_MAX - values_span) struct_carrier_allocation_failure();
    size_t bytes = values_span + layout.names;
    if (!record_storage_fits(bytes)) return allocate_struct_carrier(name, fields, count);
    struct EnvValueJournal *journal = journal_get(owner);
    *slot = record_storage_acquire(&journal->record_arena, bytes);
    StructValue *record = malloc(sizeof *record);
    if (!record) struct_carrier_allocation_failure();
    Value *values = (void *)(*slot + 1);
    char *names = (char *)values + values_span;
#ifdef NANO_DISABLE_PACKED_RECORD_COPY
    canonical = false;
#endif
    if (canonical) struct_carrier_initialize_packed(record, names, values, metadata_source, layout);
    else struct_carrier_initialize(record, names, values, name, fields, count);
    return record;
}

void release_struct_carrier_names(StructValue *record) {
    if (!record->packed_names) {
        free(record->struct_name);
        for (int i = 0; i < record->field_count; ++i) free(record->field_names[i]);
    }
    free(record->field_names);
}

static Value create_struct_owned_impl(Environment *owner, const char *struct_name, char **field_names, Value *field_values, int field_count, bool private_storage, const StructValue *metadata_source) {
    Value v;
    v.type = VAL_STRUCT;
    v.is_return = false;
    v.is_break = false;
    v.is_continue = false;
    RecordStorageBlock *slot = NULL;
    v.as.struct_val = private_storage ? allocate_binding_struct(owner, struct_name, field_names, field_count, &slot, metadata_source) :
        allocate_struct_carrier(struct_name, field_names, field_count);
    bool copied_values = false;
#ifndef NANO_DISABLE_PRIVATE_VALUE_COPY
    if (slot && field_count > 0) {
        memcpy(v.as.struct_val->field_values, field_values,
            (size_t)field_count * sizeof *field_values);
        copied_values = true;
    }
#endif
    for (int i = 0; i < field_count; i++) {
        if (field_values[i].type == VAL_STRING) {
            const char *src = field_values[i].as.string_val ? field_values[i].as.string_val : "";
            v.as.struct_val->field_values[i] = create_string(src);
        } else if (field_values[i].type == VAL_FUNCTION) {
            /* I copy borrowed callable metadata before its source can retire. */
            v.as.struct_val->field_values[i] = create_function(
                field_values[i].as.function_val.function_name,
                copy_function_signature(field_values[i].as.function_val.signature));
        } else if (field_values[i].type == VAL_STRUCT && field_values[i].as.struct_val) {
            StructValue *nested = field_values[i].as.struct_val;
            v.as.struct_val->field_values[i] = create_struct_owned_impl(owner, nested->struct_name,
                nested->field_names, nested->field_values, nested->field_count, private_storage, nested);
        } else if (!copied_values) {
            v.as.struct_val->field_values[i] = field_values[i];
        }
    }
    
    env_journal_record_storage(owner, v, true, slot);
    return v;
}

Value create_struct(const char *name, char **fields, Value *values, int count) {
    return create_struct_owned_impl(NULL, name, fields, values, count, false, NULL);
}
Value env_create_owned_struct(Environment *env, const char *name, char **fields, Value *values, int count) {
    return create_struct_owned_impl(env, name, fields, values, count, false, NULL);
}

static Value create_union_owned_impl(Environment *owner, const char *union_name, int variant_index, const char *variant_name,
                   char **field_names, Value *field_values, int field_count) {
    Value v;
    v.type = VAL_UNION;
    v.is_return = false;
    v.is_break = false;
    v.is_continue = false;
    v.as.union_val = malloc(sizeof(UnionValue));
    v.as.union_val->union_name = strdup(union_name);
    v.as.union_val->variant_index = variant_index;
    v.as.union_val->variant_name = strdup(variant_name);
    v.as.union_val->field_count = field_count;
    
    /* Allocate and copy field names */
    if (field_count > 0) {
        v.as.union_val->field_names = malloc(sizeof(char*) * field_count);
        for (int i = 0; i < field_count; i++) {
            v.as.union_val->field_names[i] = strdup(field_names[i]);
        }
        
        /* Allocate and copy field values */
        v.as.union_val->field_values = malloc(sizeof(Value) * field_count);
        for (int i = 0; i < field_count; i++) {
            /* My payload outlives the constructing function's local strings. */
            if (field_values[i].type == VAL_STRING) {
                v.as.union_val->field_values[i] = create_string(
                    field_values[i].as.string_val ? field_values[i].as.string_val : "");
            } else if (field_values[i].type == VAL_FUNCTION) {
                /* I copy borrowed callable metadata before its source can retire. */
                v.as.union_val->field_values[i] = create_function(
                    field_values[i].as.function_val.function_name,
                    copy_function_signature(field_values[i].as.function_val.signature));
            } else if (field_values[i].type == VAL_STRUCT && field_values[i].as.struct_val) {
                StructValue *nested = field_values[i].as.struct_val;
                v.as.union_val->field_values[i] = create_struct_owned_impl(owner, nested->struct_name,
                    nested->field_names, nested->field_values, nested->field_count, false, NULL);
            } else {
                v.as.union_val->field_values[i] = field_values[i];
            }
        }
    } else {
        v.as.union_val->field_names = NULL;
        v.as.union_val->field_values = NULL;
    }
    
    env_journal_record(owner, v, true);
    return v;
}
Value create_union(const char *name, int variant, const char *tag, char **fields, Value *values, int count) {
    return create_union_owned_impl(NULL, name, variant, tag, fields, values, count);
}
Value env_create_owned_union(Environment *env, const char *name, int variant, const char *tag, char **fields, Value *values, int count) {
    return create_union_owned_impl(env, name, variant, tag, fields, values, count);
}

/* I test declaration identity without importing another module's fallback. */
StructDef *env_get_struct_owned(Environment *env, const char *name, const char *owner) {
    if (!env || !name) return NULL;
    for (int i = 0; i < env->struct_count; ++i) {
        StructDef *record = &env->structs[i];
        bool same_owner = (!owner && !record->module_name) ||
            (owner && record->module_name && strcmp(owner, record->module_name) == 0);
        if (same_owner && record->name && (strcmp(name, record->name) == 0 || (record->original_name && strcmp(name, record->original_name) == 0))) return record;
    }
    return NULL;
}

/* Define struct */
void env_define_struct(Environment *env, StructDef struct_def) {
    /* Check if struct already exists - prevent duplicates */
    if (env_get_struct_owned(env, struct_def.name, struct_def.module_name) != NULL) {
        /* Struct already defined - skip duplicate registration */
        return;
    }
    
    if (env->struct_count >= env->struct_capacity) {
        env->struct_capacity *= 2;
        env->structs = realloc(env->structs, sizeof(StructDef) * env->struct_capacity);
    }
    env->structs[env->struct_count++] = struct_def;

    /* Module introspection: track exported structs (public only).
     * NOTE: Use the centralized helper to avoid mismatched allocation strategies.
     */
    if (struct_def.is_pub && struct_def.module_name) {
        env_add_module_exported_struct(env, struct_def.module_name, struct_def.original_name ? struct_def.original_name : struct_def.name);
    }

}

/* Get struct definition */
StructDef *env_get_struct(Environment *env, const char *name) {
    /* Check for Module.Type pattern */
    const char *dot = strchr(name, '.');
    if (dot) {
        char module_alias[256];
        size_t module_len = dot - name;
        if (module_len >= sizeof(module_alias)) {
            module_len = sizeof(module_alias) - 1;
        }
        strncpy(module_alias, name, module_len);
        module_alias[module_len] = '\0';
        const char *type_name = dot + 1;
        
        /* Find namespace */
        for (int i = 0; i < env->namespace_count; i++) {
            if (namespace_owned_by(&env->namespaces[i], env->current_module) &&
                strcmp(env->namespaces[i].alias, module_alias) == 0) {
                /* Check if struct is in this namespace */
                for (int j = 0; j < env->namespaces[i].struct_count; j++) {
                    if (strcmp(env->namespaces[i].struct_names[j], type_name) == 0) {
                        /* Look up the actual struct by its original name AND module name */
                        const char *orig_mod = env->namespaces[i].module_name;
                        for (int k = 0; k < env->struct_count; k++) {
                            if ((safe_strcmp(env->structs[k].name, type_name) == 0 || (env->structs[k].original_name && strcmp(env->structs[k].original_name, type_name) == 0))) {
                                if (!orig_mod || !env->structs[k].module_name ||
                                    strcmp(env->structs[k].module_name, orig_mod) == 0) {
                                    return &env->structs[k];
                                }
                            }
                        }
                    }
                }
                return NULL;
            }
        }
        return NULL;
    }
    
    /* First pass: prefer structs in the current module */
    if (env->current_module) {
        for (int i = 0; i < env->struct_count; i++) {
            if (env->structs[i].name && (safe_strcmp(env->structs[i].name, name) == 0 || (env->structs[i].original_name && strcmp(env->structs[i].original_name, name) == 0))) {
                if (env->structs[i].module_name && 
                    strcmp(env->structs[i].module_name, env->current_module) == 0) {
                    return &env->structs[i];
                }
            }
        }
    }

    for (int i = 0; i < env->struct_count; i++) {
        if ((safe_strcmp(env->structs[i].name, name) == 0 || (env->structs[i].original_name && strcmp(env->structs[i].original_name, name) == 0))) {
            return &env->structs[i];
        }
    }
    return NULL;
}

/* Define enum */
void env_define_enum(Environment *env, EnumDef enum_def) {
    if (!env || !enum_def.name) {
        return;  /* Invalid enum definition */
    }
    
    /* Check if enum already exists - prevent duplicates */
    if (env_get_enum(env, enum_def.name) != NULL) {
        /* Enum already defined - skip duplicate registration */
        return;
    }
    
    if (env->enum_count >= env->enum_capacity) {
        int old_capacity = env->enum_capacity;
        env->enum_capacity *= 2;
        EnumDef *new_enums = realloc(env->enums, sizeof(EnumDef) * env->enum_capacity);
        if (!new_enums) {
            fprintf(stderr, "Error: Failed to reallocate memory for enums\n");
            return;
        }
        env->enums = new_enums;
        /* Zero-initialize the newly allocated memory */
        memset(&env->enums[old_capacity], 0, sizeof(EnumDef) * (env->enum_capacity - old_capacity));
    }
    env->enums[env->enum_count++] = enum_def;
}

/* I scope aliases to their importer and retain the canonical declaration. */
bool env_import_enum(Environment *env, const char *alias, const EnumDef *target) {
    if (!env || !alias || !target || !target->name) return false;
    for (EnumImport *item = env->enum_imports; item; item = item->next) {
        bool same_owner = (!item->owner_module && !env->current_module) ||
            (item->owner_module && env->current_module && !strcmp(item->owner_module, env->current_module));
        if (same_owner && !strcmp(item->name, alias)) return !strcmp(item->target_name, target->name);
    }
    EnumImport *item = calloc(1, sizeof *item);
    if (!item) return false;
    item->name = strdup(alias);
    item->target_name = strdup(target->name);
    item->owner_module = env->current_module ? strdup(env->current_module) : NULL;
    if (!item->name || !item->target_name || (env->current_module && !item->owner_module)) {
        free(item->name); free(item->target_name); free(item->owner_module); free(item); return false;
    }
    item->next = env->enum_imports; env->enum_imports = item;
    return true;
}

/* Get enum definition */
EnumDef *env_get_enum(Environment *env, const char *name) {
    if (!env || !name) return NULL;
    
    if (!env->enums) return NULL;
    
    /* Defensive check: ensure enum_count is valid */
    if (env->enum_count < 0 || env->enum_count > env->enum_capacity) {
        return NULL;
    }
    
    for (EnumImport *item = env->enum_imports; item; item = item->next) {
        bool same_owner = (!item->owner_module && !env->current_module) ||
            (item->owner_module && env->current_module && !strcmp(item->owner_module, env->current_module));
        if (same_owner && !strcmp(item->name, name)) {
            for (int i = 0; i < env->enum_count; ++i)
                if (!strcmp(env->enums[i].name, item->target_name)) return &env->enums[i];
            return NULL;
        }
    }

    /* Check for Module.Type pattern */
    const char *dot = strchr(name, '.');
    if (dot) {
        char module_alias[256];
        size_t module_len = dot - name;
        if (module_len >= sizeof(module_alias)) {
            module_len = sizeof(module_alias) - 1;
        }
        strncpy(module_alias, name, module_len);
        module_alias[module_len] = '\0';
        const char *type_name = dot + 1;
        
        for (int i = 0; i < env->namespace_count; i++) {
            if (namespace_owned_by(&env->namespaces[i], env->current_module) &&
                strcmp(env->namespaces[i].alias, module_alias) == 0) {
                for (int j = 0; j < env->namespaces[i].enum_count; j++) {
                    if (strcmp(env->namespaces[i].enum_names[j], type_name) == 0) {
                        /* Look up the actual enum by its original name AND module name */
                        const char *orig_mod = env->namespaces[i].module_name;
                        for (int k = 0; k < env->enum_count; k++) {
                            if ((safe_strcmp(env->enums[k].name, type_name) == 0 || (env->enums[k].original_name && strcmp(env->enums[k].original_name, type_name) == 0))) {
                                if ((!orig_mod && !env->enums[k].module_name) ||
                                    (orig_mod && env->enums[k].module_name && strcmp(env->enums[k].module_name, orig_mod) == 0)) {
                                    return &env->enums[k];
                                }
                            }
                        }
                    }
                }
                return NULL;
            }
        }
        return NULL;
    }
    
    /* First pass: prefer enums in the current module */
    {
        for (int i = 0; i < env->enum_count; i++) {
            if (env->enums[i].name && (safe_strcmp(env->enums[i].name, name) == 0 || (env->enums[i].original_name && strcmp(env->enums[i].original_name, name) == 0))) {
                if ((!env->current_module && !env->enums[i].module_name) ||
                    (env->current_module && env->enums[i].module_name && strcmp(env->enums[i].module_name, env->current_module) == 0)) {
                    return &env->enums[i];
                }
            }
        }
    }

    for (int i = 0; i < env->enum_count; i++) {
        /* Use safe_strcmp which handles NULL pointers */
        if ((safe_strcmp(env->enums[i].name, name) == 0 || (env->enums[i].original_name && strcmp(env->enums[i].original_name, name) == 0))) {
            return &env->enums[i];
        }
    }
    return NULL;
}

/* Get enum variant value */
long long env_get_enum_variant(Environment *env, const char *variant_name) {
    if (!env || !variant_name) return -1;
    
    for (int i = 0; i < env->enum_count; i++) {
        if (!env->enums[i].variant_names) continue;
        for (int j = 0; j < env->enums[i].variant_count; j++) {
            if (safe_strcmp(env->enums[i].variant_names[j], variant_name) == 0) {
                return (env->enums[i].variant_values && j < env->enums[i].variant_count) ? 
                    env->enums[i].variant_values[j] : j;
            }
        }
    }
    return -1;  /* Not found */
}

/* Define union */
void env_define_union(Environment *env, UnionDef union_def) {
    /* Check if union already exists - prevent duplicates */
    if (env_get_union(env, union_def.name) != NULL) {
        /* Union already defined - skip duplicate registration */
        return;
    }
    
    if (env->union_count >= env->union_capacity) {
        env->union_capacity *= 2;
        env->unions = realloc(env->unions, sizeof(UnionDef) * env->union_capacity);
    }
    env->unions[env->union_count++] = union_def;
}

/* Get union definition */
UnionDef *env_get_union(Environment *env, const char *name) {
    if (!env || !name) return NULL;
    /* I preserve canonical identities even outside their declaration owner. */
    for (int i = 0; i < env->union_count; ++i)
        if (env->unions[i].name && !strcmp(env->unions[i].name, name))
            return &env->unions[i];
    const char *dot = strchr(name, '.');
    if (dot) {
        size_t length = (size_t)(dot - name);
        for (int i = 0; i < env->namespace_count; ++i) {
            ModuleNamespace *space = &env->namespaces[i];
            if (!namespace_owned_by(space, env->current_module) ||
                strlen(space->alias) != length || strncmp(space->alias, name, length)) continue;
            for (int j = 0; j < space->union_count; ++j) {
                if (strcmp(space->union_names[j], dot + 1)) continue;
                for (int k = 0; k < env->union_count; ++k) {
                    UnionDef *definition = &env->unions[k];
                    const char *source = definition->original_name ? definition->original_name : definition->name;
                    bool owner = (!space->module_name && !definition->module_name) ||
                        (space->module_name && definition->module_name && !strcmp(space->module_name, definition->module_name));
                    if (owner && source && !strcmp(source, dot + 1)) return definition;
                }
            }
            return NULL;
        }
        return NULL;
    }
    UnionDef *fallback = NULL;
    bool ambiguous = false;
    for (int i = 0; i < env->union_count; ++i) {
        UnionDef *definition = &env->unions[i];
        if (!definition->original_name || strcmp(definition->original_name, name)) continue;
        bool owner = (!env->current_module && !definition->module_name) ||
            (env->current_module && definition->module_name && !strcmp(env->current_module, definition->module_name));
        if (owner) return definition;
        if (fallback) ambiguous = true;
        fallback = definition;
    }
    /* I keep unambiguous legacy imports without choosing an arbitrary owner. */
    return ambiguous ? NULL : fallback;
}

/* Get variant index in union (returns -1 if not found) */
int env_get_union_variant_index(Environment *env, const char *union_name, const char *variant_name) {
    UnionDef *udef = env_get_union(env, union_name);
    if (!udef) return -1;
    
    for (int i = 0; i < udef->variant_count; i++) {
        if (safe_strcmp(udef->variant_names[i], variant_name) == 0) {
            return i;
        }
    }
    return -1;
}

/* Define opaque type */
void env_define_opaque_type(Environment *env, const char *name) {
    /* Check if opaque type already exists - prevent duplicates */
    if (env_get_opaque_type(env, name) != NULL) {
        /* Opaque type already defined - skip duplicate registration */
        return;
    }
    
    if (env->opaque_type_count >= env->opaque_type_capacity) {
        env->opaque_type_capacity *= 2;
        env->opaque_types = realloc(env->opaque_types, sizeof(OpaqueTypeDef) * env->opaque_type_capacity);
    }
    
    OpaqueTypeDef opaque_type;
    opaque_type.name = strdup(name);
    
    /* Generate C type name by adding pointer: "GLFWwindow" -> "GLFWwindow*" */
    size_t len = strlen(name);
    opaque_type.c_type_name = malloc(len + 2);  /* +1 for '*', +1 for '\0' */
    strcpy(opaque_type.c_type_name, name);
    strcat(opaque_type.c_type_name, "*");
    
    env->opaque_types[env->opaque_type_count++] = opaque_type;
}

/* Get opaque type definition */
OpaqueTypeDef *env_get_opaque_type(Environment *env, const char *name) {
    if (!env || !name) return NULL;
    
    /* Check for Module.Type pattern */
    const char *dot = strchr(name, '.');
    if (dot) {
        char module_alias[256];
        size_t module_len = dot - name;
        if (module_len >= sizeof(module_alias)) {
            module_len = sizeof(module_alias) - 1;
        }
        strncpy(module_alias, name, module_len);
        module_alias[module_len] = '\0';
        const char *type_name = dot + 1;
        
        /* Opaque types aren't explicitly tracked in namespaces yet, 
         * but we can still search for them globally with module matching if we add it.
         * For now, just search globally by short name as a fallback.
         */
        return env_get_opaque_type(env, type_name);
    }
    
    for (int i = 0; i < env->opaque_type_count; i++) {
        if (safe_strcmp(env->opaque_types[i].name, name) == 0) {
            return &env->opaque_types[i];
        }
    }
    return NULL;
}

/* Register a list instantiation for code generation */
void env_register_list_instantiation(Environment *env, const char *element_type) {
    /* Check if already registered */
    for (int i = 0; i < env->generic_instance_count; i++) {
        GenericInstantiation *inst = &env->generic_instances[i];
        if (safe_strcmp(inst->generic_name, "List") == 0 &&
            inst->type_arg_names && 
            safe_strcmp(inst->type_arg_names[0], element_type) == 0) {
            return;  /* Already registered */
        }
    }
    
    /* Add new instantiation */
    if (env->generic_instance_count >= env->generic_instance_capacity) {
        env->generic_instance_capacity *= 2;
        env->generic_instances = realloc(env->generic_instances,
            sizeof(GenericInstantiation) * env->generic_instance_capacity);
    }
    
    GenericInstantiation inst = {0};
    inst.generic_name = strdup("List");
    inst.type_arg_count = 1;
    inst.type_args = malloc(sizeof(Type));
    inst.type_args[0] = TYPE_LIST_GENERIC;
    inst.type_arg_names = malloc(sizeof(char*));
    inst.type_arg_names[0] = strdup(element_type);
    
    /* Generate specialized name: List<Point> -> List_Point */
    char specialized[256];
    snprintf(specialized, sizeof(specialized), "List_%s", element_type);
    inst.concrete_name = strdup(specialized);
    
    env->generic_instances[env->generic_instance_count++] = inst;
    
    /* Register specialized functions in environment for type checking */
    char func_name[512];  /* Increased to handle long type names + suffixes */
    /* Important: zero-init so module/visibility pointers don't contain garbage.
     * These generated externs are treated like builtins during typechecking. */
    Function func = (Function){0};
    Parameter *params;

    func.is_extern = true;
    func.is_pub = false;
    func.module_name = NULL;
    
    /* List_T_new() -> List<T>* */
    snprintf(func_name, sizeof(func_name), "%s_new", specialized);
    func.name = env_own_checker_allocation(env, strdup(func_name));
    func.param_count = 0;
    func.params = NULL;
    func.return_type = TYPE_LIST_GENERIC;
    func.return_struct_type_name = env_own_checker_allocation(env, strdup(element_type));
    func.return_fn_sig = NULL;
    func.return_type_info = NULL;
    func.body = NULL;  /* Built-in */
    func.shadow_test = NULL;
    env_define_function(env, func);
    
    /* List_T_push(list: List<T>*, value: T) -> void */
    snprintf(func_name, sizeof(func_name), "%s_push", specialized);
    func.name = env_own_checker_allocation(env, strdup(func_name));
    func.param_count = 2;
    params = env_own_checker_allocation(env, calloc(2, sizeof(Parameter)));
    params[0].name = env_own_checker_allocation(env, strdup("list"));
    params[0].type = TYPE_LIST_GENERIC;
    params[0].struct_type_name = NULL;
    params[0].element_type = TYPE_UNKNOWN;
    params[1].name = env_own_checker_allocation(env, strdup("value"));
    params[1].type = TYPE_STRUCT;
    params[1].struct_type_name = env_own_checker_allocation(env, strdup(element_type));
    params[1].element_type = TYPE_UNKNOWN;
    func.params = params;
    func.return_type = TYPE_VOID;
    func.return_struct_type_name = NULL;
    func.body = NULL;
    func.shadow_test = NULL;
    func.is_extern = true;
    env_define_function(env, func);
    
    /* List_T_get(list: List<T>*, index: int) -> T */
    snprintf(func_name, sizeof(func_name), "%s_get", specialized);
    func.name = env_own_checker_allocation(env, strdup(func_name));
    func.param_count = 2;
    params = env_own_checker_allocation(env, calloc(2, sizeof(Parameter)));
    params[0].name = env_own_checker_allocation(env, strdup("list"));
    params[0].type = TYPE_LIST_GENERIC;
    params[0].struct_type_name = NULL;
    params[0].element_type = TYPE_UNKNOWN;
    params[1].name = env_own_checker_allocation(env, strdup("index"));
    params[1].type = TYPE_INT;
    params[1].struct_type_name = NULL;
    params[1].element_type = TYPE_UNKNOWN;
    func.params = params;
    func.return_type = TYPE_STRUCT;
    func.return_struct_type_name = env_own_checker_allocation(env, strdup(element_type));
    func.body = NULL;
    func.shadow_test = NULL;
    func.is_extern = true;
    env_define_function(env, func);
    
    /* List_T_length(list: List<T>*) -> int */
    snprintf(func_name, sizeof(func_name), "%s_length", specialized);
    func.name = env_own_checker_allocation(env, strdup(func_name));
    func.param_count = 1;
    params = env_own_checker_allocation(env, calloc(1, sizeof(Parameter)));
    params[0].name = env_own_checker_allocation(env, strdup("list"));
    params[0].type = TYPE_LIST_GENERIC;
    params[0].struct_type_name = NULL;
    params[0].element_type = TYPE_UNKNOWN;
    func.params = params;
    func.return_type = TYPE_INT;
    func.return_struct_type_name = NULL;
    func.return_fn_sig = NULL;
    func.return_type_info = NULL;
    func.body = NULL;
    func.shadow_test = NULL;
    func.is_extern = true;
    env_define_function(env, func);
}

/* Register a HashMap<K,V> instantiation for code generation
 * Example: HashMap<string, int> -> HashMap_string_int
 */
void env_register_hashmap_instantiation(Environment *env, const char *key_type, const char *value_type) {
    if (!env || !key_type || !value_type) return;

    /* Check if already registered */
    for (int i = 0; i < env->generic_instance_count; i++) {
        GenericInstantiation *inst = &env->generic_instances[i];
        if (safe_strcmp(inst->generic_name, "HashMap") == 0 &&
            inst->type_arg_count == 2 && inst->type_arg_names &&
            safe_strcmp(inst->type_arg_names[0], key_type) == 0 &&
            safe_strcmp(inst->type_arg_names[1], value_type) == 0) {
            return;
        }
    }

    if (env->generic_instance_count >= env->generic_instance_capacity) {
        env->generic_instance_capacity *= 2;
        env->generic_instances = realloc(env->generic_instances,
            sizeof(GenericInstantiation) * env->generic_instance_capacity);
    }

    GenericInstantiation inst = {0};
    inst.generic_name = strdup("HashMap");
    inst.type_arg_count = 2;
    inst.type_args = malloc(sizeof(Type) * 2);
    inst.type_arg_names = malloc(sizeof(char*) * 2);
    inst.type_args[0] = TYPE_UNKNOWN;
    inst.type_args[1] = TYPE_UNKNOWN;
    inst.type_arg_names[0] = strdup(key_type);
    inst.type_arg_names[1] = strdup(value_type);

    char specialized[512];
    snprintf(specialized, sizeof(specialized), "HashMap_%s_%s", key_type, value_type);
    inst.concrete_name = strdup(specialized);

    env->generic_instances[env->generic_instance_count++] = inst;
}

/* Register a generic union instantiation for code generation
 * Example: Result<int, string> -> Result_int_string
 */
void env_register_union_instantiation(Environment *env, const char *union_name, 
                                     const char **type_args, int type_arg_count) {
    if (!env || !union_name || !type_args || type_arg_count == 0) {
        return;
    }
    
    /* Check if already registered */
    for (int i = 0; i < env->generic_instance_count; i++) {
        GenericInstantiation *inst = &env->generic_instances[i];
        if (safe_strcmp(inst->generic_name, union_name) == 0 &&
            inst->type_arg_count == type_arg_count) {
            /* Check if all type args match */
            bool all_match = true;
            for (int j = 0; j < type_arg_count; j++) {
                if (safe_strcmp(inst->type_arg_names[j], type_args[j]) != 0) {
                    all_match = false;
                    break;
                }
            }
            if (all_match) {
                return;  /* Already registered */
            }
        }
    }
    
    /* Add new instantiation */
    if (env->generic_instance_count >= env->generic_instance_capacity) {
        env->generic_instance_capacity *= 2;
        env->generic_instances = realloc(env->generic_instances,
            sizeof(GenericInstantiation) * env->generic_instance_capacity);
    }
    
    GenericInstantiation inst = {0};
    inst.generic_name = strdup(union_name);
    inst.type_arg_count = type_arg_count;
    inst.type_args = malloc(sizeof(Type) * type_arg_count);
    inst.type_arg_names = malloc(sizeof(char*) * type_arg_count);
    
    for (int i = 0; i < type_arg_count; i++) {
        inst.type_args[i] = TYPE_UNION;  /* Generic union type */
        inst.type_arg_names[i] = strdup(type_args[i]);
    }
    
    /* Generate specialized name: Result<int, string> -> Result_int_string */
    char specialized[512];
    int offset = snprintf(specialized, sizeof(specialized), "%s", union_name);
    for (int i = 0; i < type_arg_count && offset < (int)sizeof(specialized) - 20; i++) {
        offset += snprintf(specialized + offset, sizeof(specialized) - offset, 
                          "_%s", type_args[i]);
    }
    inst.concrete_name = strdup(specialized);
    
    env->generic_instances[env->generic_instance_count++] = inst;
}

/* ============================================================================
 * Function Signature Helpers (for first-class functions)
 * ============================================================================
 */

/* Create a function signature */
FunctionSignature *create_function_signature(Type *param_types, int param_count, Type return_type) {
    FunctionSignature *sig = calloc(1, sizeof(FunctionSignature));
    sig->param_count = param_count;
    sig->return_type = return_type;
    sig->return_struct_name = NULL;
    sig->return_fn_sig = NULL;  /* Initialize function return signature */
    
    if (param_count > 0) {
        sig->param_types = malloc(sizeof(Type) * param_count);
        sig->param_struct_names = malloc(sizeof(char*) * param_count);
        
        for (int i = 0; i < param_count; i++) {
            sig->param_types[i] = param_types[i];
            sig->param_struct_names[i] = NULL;
        }
    } else {
        sig->param_types = NULL;
        sig->param_struct_names = NULL;
    }
    
    return sig;
}

/* Free a function signature */
void free_function_signature(FunctionSignature *sig) {
    if (!sig) return;
    
    if (sig->param_types) {
        free(sig->param_types);
    }
    
    if (sig->param_struct_names) {
        for (int i = 0; i < sig->param_count; i++) {
            if (sig->param_struct_names[i]) {
                free(sig->param_struct_names[i]);
            }
        }
        free(sig->param_struct_names);
    }
    
    if (sig->return_struct_name) {
        free(sig->return_struct_name);
    }
    
    for (int i = 0; sig->param_type_info && i < sig->param_count; ++i)
        free_payload_type_info(sig->param_type_info[i]);
    free(sig->param_type_info);
    free_payload_type_info(sig->return_type_info);

    /* Free nested function signature if present */
    if (sig->return_fn_sig) {
        free_function_signature(sig->return_fn_sig);
    }
    
    free(sig);
}

const TypeInfo *tuple_element_info(const TypeInfo *info, int index, TypeInfo *fallback) {
    if (!info || index < 0 || index >= info->tuple_element_count) return NULL;
    if (info->tuple_elements && info->tuple_elements[index]) return info->tuple_elements[index];
    if (!info->tuple_types || !fallback) return NULL;
    *fallback = (TypeInfo){.base_type = info->tuple_types[index],
        .generic_name = info->tuple_type_names ? info->tuple_type_names[index] : NULL};
    return fallback;
}

void free_type_info(TypeInfo *info) {
    free_payload_type_info(info);
}

/* Payload annotations own their complete parsed tree. I never borrow a nested
 * node across AST, environment and extracted-module lifetimes. */
static void *payload_alloc(size_t count, size_t size) {
    if (count && size > SIZE_MAX / count) {
        fprintf(stderr, "I cannot represent this payload type metadata\n");
        exit(1);
    }
    void *value = calloc(count ? count : 1, size);
    if (!value) {
        fprintf(stderr, "I cannot allocate payload type metadata\n");
        exit(1);
    }
    return value;
}
static char *payload_name(const char *name) {
    if (!name) return NULL;
    size_t length = strlen(name) + 1;
    char *copy = payload_alloc(length, 1);
    memcpy(copy, name, length);
    return copy;
}
static char **payload_names(char *const *names, int count) {
    if (!names) return NULL;
    char **copy = payload_alloc((size_t)count, sizeof(*copy));
    for (int i = 0; i < count; ++i) copy[i] = payload_name(names[i]);
    return copy;
}
static void payload_free_names(char **names, int count) {
    if (!names) return;
    for (int i = 0; i < count; ++i) free(names[i]);
    free(names);
}
static TypeInfo *payload_copy(const TypeInfo *source, unsigned depth);
static FunctionSignature *payload_signature(const FunctionSignature *source, unsigned depth) {
    if (!source) return NULL;
    if (depth > 512) {
        fprintf(stderr, "I cannot copy payload signatures beyond my checked depth\n");
        exit(1);
    }
    FunctionSignature *copy = payload_alloc(1, sizeof(*copy));
    *copy = *source;
    copy->param_types = NULL;
    if (source->param_types) {
        copy->param_types = payload_alloc((size_t)source->param_count, sizeof(Type));
        memcpy(copy->param_types, source->param_types, (size_t)source->param_count * sizeof(Type));
    }
    copy->param_struct_names = payload_names(source->param_struct_names, source->param_count);
    copy->return_struct_name = payload_name(source->return_struct_name);
    copy->return_fn_sig = payload_signature(source->return_fn_sig, depth + 1);
    copy->param_type_info = NULL;
    if (source->param_type_info) {
        copy->param_type_info = payload_alloc((size_t)source->param_count, sizeof(TypeInfo*));
        for (int i = 0; i < source->param_count; ++i)
            copy->param_type_info[i] = payload_copy(source->param_type_info[i], depth + 1);
    }
    copy->return_type_info = payload_copy(source->return_type_info, depth + 1);
    return copy;
}
#define NL_DEFINE_ROW_FIELD_INFO
#include "type_metadata_queries.inc"
#undef NL_DEFINE_ROW_FIELD_INFO

static TypeInfo *payload_copy(const TypeInfo *source, unsigned depth) {
    if (!source) return NULL;
    if (depth > 512) {
        fprintf(stderr, "I cannot copy payload annotations beyond my checked depth\n");
        exit(1);
    }
    TypeInfo *copy = payload_alloc(1, sizeof(*copy));
    *copy = *source;
    copy->generic_name = payload_name(source->generic_name);
    copy->opaque_type_name = payload_name(source->opaque_type_name);
    copy->element_type = payload_copy(source->element_type, depth + 1);
    copy->type_params = NULL;
    if (source->type_params) {
        copy->type_params = payload_alloc((size_t)source->type_param_count, sizeof(TypeInfo *));
        for (int i = 0; i < source->type_param_count; ++i)
            copy->type_params[i] = payload_copy(source->type_params[i], depth + 1);
    }
    copy->tuple_types = NULL;
    if (source->tuple_types) {
        copy->tuple_types = payload_alloc((size_t)source->tuple_element_count, sizeof(Type));
        memcpy(copy->tuple_types, source->tuple_types, (size_t)source->tuple_element_count * sizeof(Type));
    }
    copy->tuple_type_names = payload_names(source->tuple_type_names, source->tuple_element_count);
    copy->tuple_elements = NULL;
    if (source->tuple_element_count > 0) {
        copy->tuple_elements = payload_alloc((size_t)source->tuple_element_count, sizeof(TypeInfo *));
        for (int i = 0; i < source->tuple_element_count; ++i) {
            TypeInfo view;
            copy->tuple_elements[i] = payload_copy(tuple_element_info(source, i, &view), depth + 1);
        }
    }
    copy->fn_sig = payload_signature(source->fn_sig, depth + 1);
    copy->row_var_name = payload_name(source->row_var_name);
    copy->row_field_names = payload_names(source->row_field_names, source->row_field_count);
    copy->row_field_types = NULL;
    if (source->row_field_types) {
        copy->row_field_types = payload_alloc((size_t)source->row_field_count, sizeof(Type));
        memcpy(copy->row_field_types, source->row_field_types, (size_t)source->row_field_count * sizeof(Type));
    }
    copy->row_field_type_names = payload_names(source->row_field_type_names, source->row_field_count);
    copy->row_field_type_info = NULL;
    if (source->row_field_count > 0) {
        copy->row_field_type_info = payload_alloc((size_t)source->row_field_count, sizeof(TypeInfo*));
        for (int i = 0; i < source->row_field_count; ++i) {
            TypeInfo fallback;
            copy->row_field_type_info[i] = payload_copy(row_field_info(source, i, &fallback), depth + 1);
        }
    }
    copy->type_var_names = payload_names(source->type_var_names, source->type_var_count);
    return copy;
}
TypeInfo *copy_payload_type_info(const TypeInfo *info) { return payload_copy(info, 0); }
void free_payload_type_info(TypeInfo *info) {
    if (!info) return;
    free_payload_type_info(info->element_type);
    for (int i = 0; info->type_params && i < info->type_param_count; ++i)
        free_payload_type_info(info->type_params[i]);
    free(info->type_params);
    free(info->generic_name);
    free(info->opaque_type_name);
    for (int i = 0; info->tuple_elements && i < info->tuple_element_count; ++i)
        free_payload_type_info(info->tuple_elements[i]);
    free(info->tuple_elements);
    free(info->tuple_types);
    payload_free_names(info->tuple_type_names, info->tuple_element_count);
    free_function_signature(info->fn_sig);
    free(info->row_var_name);
    payload_free_names(info->row_field_names, info->row_field_count);
    for (int i = 0; info->row_field_type_info && i < info->row_field_count; ++i)
        free_payload_type_info(info->row_field_type_info[i]);
    free(info->row_field_type_info);
    free(info->row_field_types);
    payload_free_names(info->row_field_type_names, info->row_field_count);
    payload_free_names(info->type_var_names, info->type_var_count);
    free(info);
}

/* I substitute complete concrete trees, not the flattened field name. */
static void payload_substitute(TypeInfo **slot, const UnionDef *def, const TypeInfo *arguments) {
    TypeInfo *info = *slot;
    if (!info || !arguments) return;
    if (info->generic_name && info->type_param_count == 0 && !info->element_type) {
        for (int i = 0; i < def->generic_param_count && i < arguments->type_param_count; ++i) {
            if (!strcmp(info->generic_name, def->generic_params[i]) && arguments->type_params && arguments->type_params[i]) {
                TypeInfo *concrete = copy_payload_type_info(arguments->type_params[i]);
                free_payload_type_info(info);
                *slot = concrete;
                return;
            }
        }
    }
    if (info->element_type) payload_substitute(&info->element_type, def, arguments);
    for (int i = 0; info->type_params && i < info->type_param_count; ++i)
        payload_substitute(&info->type_params[i], def, arguments);
    for (int i = 0; info->tuple_elements && i < info->tuple_element_count; ++i) {
        payload_substitute(&info->tuple_elements[i], def, arguments);
        TypeInfo *element = info->tuple_elements[i];
        if (info->tuple_types) info->tuple_types[i] = element->base_type;
        if (info->tuple_type_names) {
            free(info->tuple_type_names[i]);
            info->tuple_type_names[i] = payload_name(element->generic_name);
        }
    }
    for (int i = 0; info->row_field_type_info && i < info->row_field_count; ++i) {
        payload_substitute(&info->row_field_type_info[i], def, arguments);
        TypeInfo *field = info->row_field_type_info[i];
        if (!field) continue;
        if (info->row_field_types) info->row_field_types[i] = field->base_type;
        if (info->row_field_type_names) {
            free(info->row_field_type_names[i]);
            info->row_field_type_names[i] = payload_name(field->generic_name);
        }
    }
    FunctionSignature *sig = info->fn_sig;
    if (sig) {
        if (!sig->param_type_info)
            sig->param_type_info = payload_alloc((size_t)sig->param_count, sizeof(TypeInfo *));
        for (int i = 0; i < sig->param_count; ++i) {
            if (!sig->param_type_info[i]) {
                TypeInfo view = {.base_type=sig->param_types[i],
                    .generic_name=sig->param_struct_names ? sig->param_struct_names[i] : NULL};
                sig->param_type_info[i] = copy_payload_type_info(&view);
            }
            payload_substitute(&sig->param_type_info[i], def, arguments);
            sig->param_types[i] = sig->param_type_info[i]->base_type;
            if (sig->param_struct_names) {
                free(sig->param_struct_names[i]);
                sig->param_struct_names[i] = payload_name(sig->param_type_info[i]->generic_name);
            }
        }
        if (!sig->return_type_info) {
            TypeInfo view = {.base_type=sig->return_type, .generic_name=sig->return_struct_name,
                             .fn_sig=sig->return_fn_sig};
            sig->return_type_info = copy_payload_type_info(&view);
        }
        payload_substitute(&sig->return_type_info, def, arguments);
        sig->return_type = sig->return_type_info->base_type;
        free(sig->return_struct_name);
        sig->return_struct_name = payload_name(sig->return_type_info->generic_name);
        free_function_signature(sig->return_fn_sig);
        sig->return_fn_sig = copy_function_signature(sig->return_type_info->fn_sig);
    }
}
TypeInfo *resolve_union_payload_type_info(const UnionDef *def, int arm, int field, const TypeInfo *arguments) {
    if (!def || arm < 0 || arm >= def->variant_count || field < 0 ||
        field >= def->variant_field_counts[arm] || !def->variant_field_type_info ||
        !def->variant_field_type_info[arm]) return NULL;
    TypeInfo *info = copy_payload_type_info(def->variant_field_type_info[arm][field]);
    payload_substitute(&info, def, arguments);
    return info;
}

FunctionSignature *copy_function_signature(const FunctionSignature *signature) {
    return payload_signature(signature, 0);
}

/* I own every annotation in signatures reconstructed from declarations. */
FunctionSignature *function_signature_from_function(const Function *function) {
    if (!function) return NULL;
    FunctionSignature *sig = payload_alloc(1, sizeof *sig);
    sig->param_count = function->param_count;
    sig->return_type = function->return_type;
    sig->return_struct_name = payload_name(function->return_struct_type_name);
    sig->return_fn_sig = payload_signature(function->return_fn_sig, 0);
    sig->return_type_info = payload_copy(function->return_type_info, 0);
    /* I retain nested callable results in both complete annotation views. */
    if (sig->return_type == TYPE_FUNCTION && sig->return_fn_sig) {
        if (!sig->return_type_info) {
            sig->return_type_info = payload_alloc(1, sizeof *sig->return_type_info);
            sig->return_type_info->base_type = TYPE_FUNCTION;
        }
        if (!sig->return_type_info->fn_sig)
            sig->return_type_info->fn_sig = payload_signature(sig->return_fn_sig, 0);
    }
    if (sig->param_count) {
        sig->param_types = payload_alloc((size_t)sig->param_count, sizeof(Type));
        sig->param_struct_names = payload_alloc((size_t)sig->param_count, sizeof(char*));
        sig->param_type_info = payload_alloc((size_t)sig->param_count, sizeof(TypeInfo*));
        for (int i = 0; i < sig->param_count; ++i) {
            const Parameter *param = &function->params[i];
            sig->param_types[i] = param->type;
            sig->param_struct_names[i] = payload_name(param->struct_type_name);
            sig->param_type_info[i] = payload_copy(param->type_info, 0);
        }
    }
    return sig;
}

/* I compare annotation trees, including the legacy flattened tuple/row fields.
 * A recursion limit rejects unresolved cycles instead of accepting a guess. */
static bool annotation_names_equal(const char *left, const char *right) {
    return left == right || (left && right && strcmp(left, right) == 0);
}
static bool signatures_equal_depth(const FunctionSignature *, const FunctionSignature *, unsigned);
static bool annotations_equal(const TypeInfo *a, const TypeInfo *b, unsigned depth) {
    if (a == b) return true;
    if (a && b && (a->service_declaration || b->service_declaration)) {
        return a->base_type == b->base_type &&
            a->service_declaration == b->service_declaration &&
            a->service_module == b->service_module &&
            a->service_ordinal == b->service_ordinal &&
            a->service_category == b->service_category;
    }
    if (!a || !b || depth > 128 || a->base_type != b->base_type ||
        a->type_param_count != b->type_param_count ||
        a->tuple_element_count != b->tuple_element_count ||
        a->row_field_count != b->row_field_count || a->type_var_count != b->type_var_count ||
        a->is_open_row != b->is_open_row ||
        !annotation_names_equal(a->generic_name, b->generic_name) ||
        !annotation_names_equal(a->opaque_type_name, b->opaque_type_name) ||
        !annotation_names_equal(a->row_var_name, b->row_var_name)) return false;
    if (!annotations_equal(a->element_type, b->element_type, depth + 1)) return false;
    for (int i = 0; i < a->type_param_count; ++i)
        if (!a->type_params || !b->type_params ||
            !annotations_equal(a->type_params[i], b->type_params[i], depth + 1)) return false;
    for (int i = 0; i < a->tuple_element_count; ++i) {
        TypeInfo av, bv;
        if (!annotations_equal(tuple_element_info(a, i, &av), tuple_element_info(b, i, &bv), depth + 1)) return false;
    }
    for (int i = 0; i < a->row_field_count; ++i) {
        TypeInfo af, bf;
        if (!annotations_equal(row_field_info(a, i, &af), row_field_info(b, i, &bf), depth + 1)) return false;
        if (!a->row_field_types || !b->row_field_types ||
            a->row_field_types[i] != b->row_field_types[i] ||
            !annotation_names_equal(a->row_field_names ? a->row_field_names[i] : NULL,
                                    b->row_field_names ? b->row_field_names[i] : NULL) ||
            !annotation_names_equal(a->row_field_type_names ? a->row_field_type_names[i] : NULL,
                                    b->row_field_type_names ? b->row_field_type_names[i] : NULL)) return false;
    }
    for (int i = 0; i < a->type_var_count; ++i)
        if (!a->type_var_names || !b->type_var_names ||
            !annotation_names_equal(a->type_var_names[i], b->type_var_names[i])) return false;
    return (!a->fn_sig && !b->fn_sig) || signatures_equal_depth(a->fn_sig, b->fn_sig, depth + 1);
}
bool type_infos_equal(const TypeInfo *left, const TypeInfo *right) {
    return annotations_equal(left, right, 0);
}

static bool signature_annotation_equal(Type a, const char *an, const TypeInfo *ai,
                                       Type b, const char *bn, const TypeInfo *bi,
                                       unsigned depth) {
    TypeInfo af = {.base_type = a, .generic_name = (char*)an};
    TypeInfo bf = {.base_type = b, .generic_name = (char*)bn};
    return a == b && annotations_equal(ai ? ai : &af, bi ? bi : &bf, depth + 1);
}
static bool signatures_equal_depth(const FunctionSignature *a, const FunctionSignature *b, unsigned depth) {
    if (!a || !b || depth > 128 || a->param_count != b->param_count) return false;
    for (int i = 0; i < a->param_count; ++i) {
        if (!signature_annotation_equal(a->param_types[i], a->param_struct_names ? a->param_struct_names[i] : NULL,
                a->param_type_info ? a->param_type_info[i] : NULL,
                b->param_types[i], b->param_struct_names ? b->param_struct_names[i] : NULL,
                b->param_type_info ? b->param_type_info[i] : NULL, depth)) return false;
    }
    if (!signature_annotation_equal(a->return_type, a->return_struct_name, a->return_type_info,
                                    b->return_type, b->return_struct_name, b->return_type_info, depth)) return false;
    return a->return_type != TYPE_FUNCTION || signatures_equal_depth(a->return_fn_sig, b->return_fn_sig, depth + 1);
}
bool function_signatures_equal(FunctionSignature *a, FunctionSignature *b) {
    return signatures_equal_depth(a, b, 0);
}

/* Create a function value */
Value create_function(const char *function_name, FunctionSignature *signature) {
    Value val;
    val.type = VAL_FUNCTION;
    val.is_return = false;
    val.is_break = false;
    val.is_continue = false;
    val.as.function_val.function_name = strdup(function_name);
    val.as.function_val.signature = signature;
    return val;
}

/* Create tuple value */
static Value create_tuple_owned_impl(Environment *owner, Value *elements, int element_count) {
    Value val;
    val.type = VAL_TUPLE;
    val.is_return = false;
    val.is_break = false;
    val.is_continue = false;
    val.as.tuple_val = malloc(sizeof(TupleValue));
    val.as.tuple_val->element_count = element_count;
    
    /* Allocate and copy elements */
    if (element_count > 0) {
        val.as.tuple_val->elements = malloc(sizeof(Value) * element_count);
        for (int i = 0; i < element_count; i++) {
            val.as.tuple_val->elements[i] = elements[i];
            /* Deep copy strings */
            if (elements[i].type == VAL_STRING) {
                val.as.tuple_val->elements[i].as.string_val = strdup(elements[i].as.string_val);
            } else if (elements[i].type == VAL_FUNCTION) {
                /* I retain tuple callbacks beyond their source call frame. */
                val.as.tuple_val->elements[i] = create_function(
                    elements[i].as.function_val.function_name,
                    copy_function_signature(elements[i].as.function_val.signature));
            }
        }
    } else {
        val.as.tuple_val->elements = NULL;
    }
    
    env_journal_record(owner, val, false);
    return val;
}

Value create_tuple(Value *values, int count) {
    return create_tuple_owned_impl(NULL, values, count);
}
Value env_create_owned_tuple(Environment *env, Value *values, int count) {
    return create_tuple_owned_impl(env, values, count);
}

/* Free tuple value */
void free_tuple(TupleValue *tuple) {
    if (!tuple) return;
    
    /* Free string elements */
    for (int i = 0; i < tuple->element_count; i++) {
        if (tuple->elements[i].type == VAL_STRING && tuple->elements[i].as.string_val) {
            free(tuple->elements[i].as.string_val);
        } else if (tuple->elements[i].type == VAL_FUNCTION) {
            free(tuple->elements[i].as.function_val.function_name);
            free_function_signature(tuple->elements[i].as.function_val.signature);
        }
    }
    
    if (tuple->elements) {
        free(tuple->elements);
    }
    free(tuple);
}

/* Register a module namespace (for import aliases) */
void env_register_namespace(Environment *env, const char *alias, const char *module_name,
                            char **function_names, int function_count,
                            char **struct_names, int struct_count,
                            char **enum_names, int enum_count,
                            char **union_names, int union_count) {
    if (!env || !alias) {
        return;
    }
    
    /* Check if alias already exists */
    for (int i = 0; i < env->namespace_count; i++) {
        if (namespace_owned_by(&env->namespaces[i], env->current_module) &&
            strcmp(env->namespaces[i].alias, alias) == 0) {
            /* Namespace already registered */
            return;
        }
    }
    
    /* Expand capacity if needed */
    if (env->namespace_count >= env->namespace_capacity) {
        env->namespace_capacity = env->namespace_capacity == 0 ? 4 : env->namespace_capacity * 2;
        env->namespaces = realloc(env->namespaces, sizeof(ModuleNamespace) * env->namespace_capacity);
    }
    
    /* Register the namespace */
    ModuleNamespace *ns = &env->namespaces[env->namespace_count++];
    ns->alias = strdup(alias);
    ns->owner_module = env->current_module ? strdup(env->current_module) : NULL;
    ns->module_name = module_name ? strdup(module_name) : NULL;
    ns->function_names = function_names;
    ns->function_count = function_count;
    ns->struct_names = struct_names;
    ns->struct_count = struct_count;
    ns->enum_names = enum_names;
    ns->enum_count = enum_count;
    ns->union_names = union_names;
    ns->union_count = union_count;
}

/* Module introspection helper functions */

/* Register a module in the environment for introspection */
void env_register_module(Environment *env, const char *name, const char *path, bool is_unsafe) {
    /* Grow module array if needed */
    if (env->module_count >= env->module_capacity) {
        env->module_capacity = env->module_capacity == 0 ? 4 : env->module_capacity * 2;
        env->modules = realloc(env->modules, sizeof(ModuleInfo) * env->module_capacity);
    }
    
    /* Check if module already exists */
    for (int i = 0; i < env->module_count; i++) {
        if (strcmp(env->modules[i].name, name) == 0) {
            /* Module already registered, update is_unsafe flag */
            env->modules[i].is_unsafe = is_unsafe;
            return;
        }
    }
    
    /* Register new module */
    ModuleInfo *mod = &env->modules[env->module_count++];
    mod->name = strdup(name);
    mod->path = path ? strdup(path) : NULL;
    mod->is_unsafe = is_unsafe;
    mod->has_ffi = false;  /* Will be updated during typechecking */
    mod->exported_functions = NULL;
    mod->function_count = 0;
    mod->exported_structs = NULL;
    mod->struct_count = 0;
}

/* Get module info by name */
ModuleInfo *env_get_module(Environment *env, const char *name) {
    for (int i = 0; i < env->module_count; i++) {
        if (strcmp(env->modules[i].name, name) == 0) {
            return &env->modules[i];
        }
    }
    return NULL;
}

/* Check if current module is unsafe */
bool env_is_current_module_unsafe(Environment *env) {
    return env->current_module_is_unsafe;
}

/* Mark module as having FFI (extern functions) */
void env_mark_module_has_ffi(Environment *env, const char *name) {
    ModuleInfo *mod = env_get_module(env, name);
    if (mod) {
        mod->has_ffi = true;
    }
}

void env_add_module_exported_function(Environment *env, const char *module_name, const char *function_name) {
    if (!env || !module_name || !function_name) return;

    ModuleInfo *mod = env_get_module(env, module_name);
    if (!mod) {
        /* Best-effort: ensure the module exists so we can track exports */
        env_register_module(env, module_name, NULL, false);
        mod = env_get_module(env, module_name);
        if (!mod) return;
    }

    if (module_string_list_contains(mod->exported_functions, mod->function_count, function_name)) {
        return;
    }

    mod->exported_functions = realloc(mod->exported_functions, sizeof(char*) * (mod->function_count + 1));
    mod->exported_functions[mod->function_count++] = strdup(function_name);
}

void env_add_module_exported_struct(Environment *env, const char *module_name, const char *struct_name) {
    if (!env || !module_name || !struct_name) return;

    ModuleInfo *mod = env_get_module(env, module_name);
    if (!mod) {
        /* Best-effort: ensure the module exists so we can track exports */
        env_register_module(env, module_name, NULL, false);
        mod = env_get_module(env, module_name);
        if (!mod) return;
    }

    if (module_string_list_contains(mod->exported_structs, mod->struct_count, struct_name)) {
        return;
    }

    mod->exported_structs = realloc(mod->exported_structs, sizeof(char*) * (mod->struct_count + 1));
    mod->exported_structs[mod->struct_count++] = strdup(struct_name);
}

/* ── Algebraic Effects ───────────────────────────────────────────────────── */

void env_define_effect(Environment *env, EffectDef effect_def) {
    if (!env) return;
    /* Prevent duplicates */
    if (env_get_effect_owned(env, effect_def.original_name ? effect_def.original_name : effect_def.name, effect_def.module_name)) return;

    if (env->effect_count >= env->effect_capacity) {
        env->effect_capacity = env->effect_capacity ? env->effect_capacity * 2 : 8;
        env->effects = realloc(env->effects, sizeof(EffectDef) * env->effect_capacity);
    }
    env->effects[env->effect_count++] = effect_def;
}

static bool effect_same_owner(const char *left, const char *right) {
    return (!left && !right) || (left && right && !strcmp(left, right));
}

EffectDef *env_get_effect_owned(Environment *env, const char *name, const char *owner) {
    if (!env || !name) return NULL;
    for (int i = 0; i < env->effect_count; ++i) {
        EffectDef *effect = &env->effects[i];
        const char *original = effect->original_name ? effect->original_name : effect->name;
        if (original && !strcmp(original, name) && effect_same_owner(owner, effect->module_name)) return effect;
    }
    return NULL;
}

bool env_import_effect(Environment *env, const char *alias, const EffectDef *target) {
    if (!env || !alias || !target || !target->name || !target->is_pub) return false;
    for (EffectImport *item = env->effect_imports; item; item = item->next)
        if (effect_same_owner(item->owner_module, env->current_module) && !strcmp(item->name, alias))
            return !strcmp(item->target_name, target->name);
    EffectImport *item = calloc(1, sizeof *item);
    if (!item) return false;
    item->name = strdup(alias);
    item->target_name = strdup(target->name);
    item->owner_module = env->current_module ? strdup(env->current_module) : NULL;
    if (!item->name || !item->target_name || (env->current_module && !item->owner_module)) {
        free(item->name); free(item->target_name); free(item->owner_module); free(item); return false;
    }
    item->next = env->effect_imports; env->effect_imports = item;
    return true;
}

bool env_effect_visible(Environment *env, const EffectDef *effect) {
    if (!env || !effect) return false;
    if (effect_same_owner(env->current_module, effect->module_name)) return true;
    if (!effect->is_pub) return false;
    for (EffectImport *item = env->effect_imports; item; item = item->next)
        if (effect_same_owner(item->owner_module, env->current_module) && !strcmp(item->target_name, effect->name)) return true;
    return false;
}

EffectDef *env_get_effect(Environment *env, const char *name) {
    if (!env || !name) return NULL;
    EffectDef *local = env_get_effect_owned(env, name, env->current_module);
    if (local) return local;
    /* My internal names contain @, which source identifiers cannot spell. */
    if (name[0] == '@') {
        for (int i = 0; i < env->effect_count; ++i)
            if (!strcmp(env->effects[i].name, name)) return &env->effects[i];
        return NULL;
    }
    for (EffectImport *item = env->effect_imports; item; item = item->next) {
        if (!effect_same_owner(item->owner_module, env->current_module) || strcmp(item->name, name)) continue;
        for (int i = 0; i < env->effect_count; ++i)
            if (!strcmp(env->effects[i].name, item->target_name)) return &env->effects[i];
    }
    return NULL;
}

EffectOp *effect_get_op(EffectDef *effect, const char *op_name) {
    if (!effect || !op_name) return NULL;
    for (int i = 0; i < effect->op_count; i++) {
        if (effect->ops[i].name && strcmp(effect->ops[i].name, op_name) == 0) {
            return &effect->ops[i];
        }
    }
    return NULL;
}

/* Register a generic function instantiation for monomorphization */
void env_register_generic_func_instance(Environment *env, const char *orig_name, const char *mono_name,
                                         const char **var_names, Type *bound_types, const char **bound_type_names,
                                         int binding_count) {
    if (!env || !orig_name || !mono_name) return;
    /* Check if already registered (avoid duplicates) */
    for (int i = 0; i < env->generic_func_instance_count; i++) {
        if (strcmp(env->generic_func_instances[i].mono_name, mono_name) == 0) return;
    }
    /* Grow if needed */
    if (env->generic_func_instance_count >= env->generic_func_instance_capacity) {
        env->generic_func_instance_capacity *= 2;
        env->generic_func_instances = realloc(env->generic_func_instances,
            sizeof(GenericFuncInstance) * env->generic_func_instance_capacity);
    }
    GenericFuncInstance inst;
    inst.signature = NULL;
    inst.orig_name = strdup(orig_name);
    inst.mono_name = strdup(mono_name);
    inst.binding_count = binding_count;
    inst.var_names = malloc(sizeof(char*) * binding_count);
    inst.bound_types = malloc(sizeof(Type) * binding_count);
    inst.bound_type_names = malloc(sizeof(char*) * binding_count);
    for (int i = 0; i < binding_count; i++) {
        inst.var_names[i] = strdup(var_names[i]);
        inst.bound_types[i] = bound_types[i];
        inst.bound_type_names[i] = bound_type_names[i] ? strdup(bound_type_names[i]) : NULL;
    }
    env->generic_func_instances[env->generic_func_instance_count++] = inst;
}
