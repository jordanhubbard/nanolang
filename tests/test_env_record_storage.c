/* I exercise private buffers through actual runtime bindings and exports. */
#include "../src/nanolang.h"
#include <assert.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
static size_t storage_malloc_calls, storage_fail_size, watched_frees;
static void *watched_pointer;
static int storage_failure_marker = -1;
static void mark_storage_failure(char kind) {
    if (storage_failure_marker >= 0) assert(write(storage_failure_marker, &kind, 1) == 1);
}
static void *storage_malloc(size_t n);
static void *storage_calloc(size_t n, size_t width);
static void storage_free(void *p);
#define malloc storage_malloc
#define calloc storage_calloc
#define free storage_free
#include "../src/env.c"
#undef malloc
#undef calloc
#undef free
static void *storage_malloc(size_t n) {
    ++storage_malloc_calls;
    if (storage_fail_size && n == storage_fail_size) { mark_storage_failure('m'); return NULL; }
    return malloc(n);
}
static void *storage_calloc(size_t n, size_t width) {
    if (storage_fail_size && n && width == storage_fail_size / n && width * n == storage_fail_size) {
        mark_storage_failure('c'); return NULL;
    }
    return calloc(n, width);
}
static void storage_free(void *p) {
    if (p && p == watched_pointer) ++watched_frees;
    free(p);
}
int g_argc;
char **g_argv;
#if defined(NANO_PRIVATE_RECORD_STORAGE) && !defined(NANO_DISABLE_PRIVATE_RECORD_STORAGE)
#define STORAGE_EXPECTED 1
#else
#define STORAGE_EXPECTED 0
#endif
static void release_value(Value value) {
    if (value.type == VAL_STRUCT) {
        StructValue *r = value.as.struct_val;
        for (int i = 0; i < r->field_count; ++i) release_value(r->field_values[i]);
        release_struct_carrier_names(r); free(r->field_values); free(r);
    } else if (value.type == VAL_STRING) {
        if (gc_is_managed(value.as.string_val)) gc_release(value.as.string_val); else free(value.as.string_val);
    } else if (value.type == VAL_FUNCTION) {
        free(value.as.function_val.function_name); free_function_signature(value.as.function_val.signature);
    }
}
static Value bind_record(Environment *env, Value input) {
    char name[64]; static unsigned serial;
    snprintf(name, sizeof name, "storage_record_%u", serial++);
    int before = env->symbol_count;
    env_define_runtime_var(env, name, TYPE_STRUCT, false, input);
    assert(env->symbol_count == before + 1);
    Value value = env->symbols[before].value;
    assert(value.type == VAL_STRUCT && value.as.struct_val != input.as.struct_val);
    return value;
}
/* I model the ordinary frame pop: journals retain payload custody. */
static void drop_bindings(Environment *env) {
    env_symbol_index_invalidate(env);
    for (int i = 0; i < env->symbol_count; ++i) {
        free(env->symbols[i].name); free(env->symbols[i].struct_type_name);
    }
    env->symbol_count = 0;
}
static Value scalar_input(int count) {
    char **names = count ? calloc((size_t)count, sizeof *names) : NULL;
    Value *values = count ? calloc((size_t)count, sizeof *values) : NULL;
    for (int i = 0; i < count; ++i) {
        char name[32]; snprintf(name, sizeof name, "field_%d", i);
        names[i] = strdup(name); assert(names[i]); values[i] = create_int(i + 7);
    }
    Value result = create_struct("StorageRecord", names, values, count);
    for (int i = 0; i < count; ++i) free(names[i]);
    free(names); free(values); return result;
}
static void public_and_bounds(void) {
    for (int count = 0; count <= 1000; count += count ? 999 : 1) {
        Environment *env = create_environment(); Value input = scalar_input(count);
        Value public = env_create_owned_struct(env, "Public", NULL, NULL, 0);
        assert(public.as.struct_val->field_values && public.as.struct_val->field_names);
        Value value = bind_record(env, input); StructValue *r = value.as.struct_val;
        assert(r->field_values != input.as.struct_val->field_values);
        assert(r->field_names != input.as.struct_val->field_names);
        assert(r->field_values && (void *)r->field_values != (void *)r->field_names);
        assert((void *)r->field_values != (void *)r->struct_name);
        assert(!strcmp(r->struct_name, "StorageRecord"));
        if (count) {
            input.as.struct_val->field_values[0].as.int_val = -1;
            input.as.struct_val->field_names[0][0] = 'X';
            assert(r->field_values[0].as.int_val == 7 && !strcmp(r->field_names[0], "field_0"));
        }
#if STORAGE_EXPECTED
        JournalValue *entry = journal_find(env, value); assert(entry);
        size_t slots = 0; for (size_t i = 0; i < entry->count; ++i) slots += entry->resources[i].release == JOURNAL_SLOT;
        assert(slots == (size_t)(count < 1000));
        assert(entry->count == (size_t)(count < 1000 ? 2 : 3));
        entry = journal_find(env, public); assert(entry && entry->count == 3);
#endif
        free_environment(env); release_value(input);
    }
    puts("I preserve empty/large/public constructor and copy boundaries.");
}
static void reuse_and_counts(void) {
    Value input = scalar_input(80); Environment *env = create_environment();
    size_t before = storage_malloc_calls;
    for (int i = 0; i < 1000; ++i) (void)bind_record(env, input);
    size_t calls = storage_malloc_calls - before;
#if STORAGE_EXPECTED
    assert(calls < 2000); size_t live = 0;
    for (RecordStoragePage *p = env->value_journal->record_arena->all; p; p = p->all_next) live += p->live;
    assert(live == 1000);
#else
    assert(calls >= 3000);
#endif
    printf("{\"storage_case\":\"1000-wide-copies\",\"private\":%d,\"malloc_calls\":%zu}\n", STORAGE_EXPECTED, calls);
    free_environment(env); env = create_environment();
    void *first = NULL;
    for (int i = 0; i < 20000; ++i) {
        Value value = bind_record(env, input); void *data = value.as.struct_val->field_values;
        if (!first) first = data;
#if STORAGE_EXPECTED
        assert(data == first);
#endif
        drop_bindings(env); assert(env_journal_discard_fresh(env, value));
    }
#if STORAGE_EXPECTED
    size_t pages = 0, reused_live = 0;
    for (RecordStoragePage *p = env->value_journal->record_arena->all; p; p = p->all_next) { ++pages; reused_live += p->live; }
    assert(pages == 1 && reused_live == 0);
#endif
    free_environment(env); release_value(input);
    puts("I reuse retired buffers without accumulating pages.");
}
static void shared_clear(bool creator_first) {
    Value input = scalar_input(2); Environment *a = create_environment(), *b = create_environment();
    Value value = bind_record(a, input); env_share_value_graph(a, b, value);
#if STORAGE_EXPECTED
    RecordStoragePage *page = a->value_journal->record_arena->all;
    watched_pointer = page;
#else
    watched_pointer = value.as.struct_val;
#endif
    watched_frees = 0;
    free_environment(creator_first ? a : b);
    assert(watched_frees == 0 && value.as.struct_val->field_values[0].as.int_val == 7);
#if STORAGE_EXPECTED
    assert(page->live == 1 && (creator_first ? page->owner == NULL : page->owner != NULL));
#endif
    free_environment(creator_first ? b : a); assert(watched_frees == 1); watched_pointer = NULL;
    release_value(input);
}
static void clear_and_reuse(void) {
    Value input = scalar_input(2); Environment *a = create_environment(), *b = create_environment();
    Value old = bind_record(a, input); env_share_value_graph(a, b, old);
    env_clear_variables(a);
    Value fresh = bind_record(a, input); assert(fresh.as.struct_val != old.as.struct_val);
    assert(old.as.struct_val->field_values[1].as.int_val == 8);
    free_environment(a); assert(old.as.struct_val->field_values[0].as.int_val == 7);
    free_environment(b); release_value(input);
    puts("I detach shared pages across clear and reuse.");
}
static void export_survival(bool shared) {
    Value input = scalar_input(2); Environment *a = create_environment(), *b = shared ? create_environment() : NULL;
    Value value = bind_record(a, input); StructValue *identity = value.as.struct_val;
    void *old_fields = identity->field_values, *old_names = identity->field_names;
    if (shared) env_share_value_graph(a, b, value);
    drop_bindings(a); env_export_c_value(a, &value);
    assert(value.as.struct_val == identity);
#if STORAGE_EXPECTED
    assert(identity->field_values != old_fields && identity->field_names != old_names);
#else
    assert(identity->field_values == old_fields && identity->field_names == old_names);
#endif
    free_environment(a); if (b) free_environment(b);
    assert(identity->field_values[1].as.int_val == 8 && !strcmp(identity->struct_name, "StorageRecord"));
    assert(!strcmp(identity->field_names[0], "field_0")); identity->field_names[0][0] = 'Z';
    assert(!strcmp(input.as.struct_val->field_names[0], "field_0"));
    release_value(value); release_value(input);
}
static void nested_and_history(void) {
    char *leaf_names[] = {"text"}; Value text = create_void(); text.type = VAL_STRING; text.as.string_val = "kept";
    Value leaf = create_struct("Leaf", leaf_names, &text, 1);
    char *outer_names[] = {"child"}; Value input = create_struct("Outer", outer_names, &leaf, 1); release_value(leaf);
    Environment *env = create_environment(); Value value = bind_record(env, input);
    Value child = value.as.struct_val->field_values[0]; assert(child.as.struct_val != input.as.struct_val->field_values[0].as.struct_val);
    Value replacement = create_string("changed"); env_journal_store_field(env, child, 0, replacement, true);
    child.as.struct_val->field_values[0] = replacement;
    drop_bindings(env); env_export_c_value(env, &value); free_environment(env);
    assert(!strcmp(child.as.struct_val->field_values[0].as.string_val, "changed"));
    assert(!strcmp(input.as.struct_val->field_values[0].as.struct_val->field_values[0].as.string_val, "kept"));
    release_value(value); release_value(input); assert(gc_get_stats().num_objects == 0);
    puts("I preserve nested C survival and acquired STRING history.");
}
static void callable_copy(void) {
    FunctionSignature *signature = calloc(1, sizeof *signature); assert(signature); signature->return_type = TYPE_INT;
    Value callback = create_function("storage_callback", signature); char *names[] = {"action"};
    Value input = create_struct("Callback", names, &callback, 1); release_value(callback);
    Environment *env = create_environment(); Value value = bind_record(env, input);
    Value a = input.as.struct_val->field_values[0], b = value.as.struct_val->field_values[0];
    assert(a.as.function_val.function_name != b.as.function_val.function_name && a.as.function_val.signature != b.as.function_val.signature);
#if STORAGE_EXPECTED
    JournalValue *entry = journal_find(env, value); assert(entry && entry->count == 4 && entry->resources_pooled);
#endif
    a.as.function_val.function_name[0] = 'X'; drop_bindings(env); env_export_c_value(env, &value); free_environment(env);
    assert(!strcmp(b.as.function_val.function_name, "storage_callback")); release_value(value); release_value(input);
}
static void carrier_refusal(void) {
    Environment *env = create_environment(); Value input = scalar_input(2);
    assert(env_carrier_enable(env)); assert(env_carrier_enable_collection(env, NULL, 0));
    Value value = bind_record(env, input); assert(value.as.struct_val->field_values[0].as.int_val == 7);
#if STORAGE_EXPECTED
    assert(!env->value_journal || !env->value_journal->record_arena);
#endif
    free_environment(env); release_value(input);
    puts("I retain ordinary carrier storage.");
}
#if STORAGE_EXPECTED
static size_t storage_pages(Environment *env) {
    size_t count = 0;
    for (RecordStoragePage *p = env->value_journal->record_arena->all; p; p = p->all_next) ++count;
    return count;
}
static void full_page_reentry(void) {
    Value input = scalar_input(80); Environment *env = create_environment();
    Value first = bind_record(env, input);
    RecordStoragePage *page = env->value_journal->record_arena->all;
    for (size_t i = 1; i < page->capacity; ++i) (void)bind_record(env, input);
    assert(page->live == page->capacity && !page->available && storage_pages(env) == 1);
    /* I remove the real binding before retiring its journal body. */
    env_symbol_index_invalidate(env);
    free(env->symbols[0].name); free(env->symbols[0].struct_type_name);
    env->symbols[0] = env->symbols[--env->symbol_count];
    void *fields = first.as.struct_val->field_values;
    assert(env_journal_discard_fresh(env, first));
    assert(page->available && page->live == page->capacity - 1);
    Value replacement = bind_record(env, input);
    assert(replacement.as.struct_val->field_values == fields);
    assert(!page->available && page->live == page->capacity && storage_pages(env) == 1);
    free_environment(env); release_value(input);
    puts("{\"full_page_reentry\":true}");
}
static void partial_page_detach(bool reverse) {
    Value input = scalar_input(80); Environment *creator = create_environment();
    Environment *owners[3]; RecordStoragePage *pages[3];
    for (int i = 0; i < 3; ++i) {
        owners[i] = create_environment();
        Value retained = bind_record(creator, input);
        pages[i] = creator->value_journal->record_arena->all;
        env_share_value_graph(creator, owners[i], retained);
        for (size_t j = 1; j < pages[i]->capacity; ++j) (void)bind_record(creator, input);
        assert(pages[i]->live == pages[i]->capacity && !pages[i]->available);
    }
    assert(storage_pages(creator) == 3);
    free_environment(creator);
    for (int i = 0; i < 3; ++i) assert(pages[i]->owner == NULL && pages[i]->live == 1);
    for (int i = 0; i < 3; ++i) {
        int index = reverse ? 2 - i : i;
        watched_pointer = pages[index]; watched_frees = 0;
        free_environment(owners[index]); assert(watched_frees == 1); watched_pointer = NULL;
    }
    release_value(input);
    printf("{\"partial_page_detach\":true,\"reverse\":%s}\n", reverse ? "true" : "false");
}
static void allocation_refusal(int stage) {
    Environment *env = create_environment(); Value input = scalar_input(2); Value value = bind_record(env, input);
    RecordStoragePage *page = env->value_journal->record_arena->all;
    size_t page_bytes = offsetof(RecordStoragePage, slots) + page->capacity * page->stride;
    int markers[2], errors[2]; assert(pipe(markers) == 0 && pipe(errors) == 0);
    pid_t pid = fork(); assert(pid >= 0);
    if (!pid) {
        close(markers[0]); storage_failure_marker = markers[1];
        close(errors[0]); assert(dup2(errors[1], STDERR_FILENO) >= 0); close(errors[1]);
        struct rlimit core = {0, 0}; setrlimit(RLIMIT_CORE, &core);
        if (stage == 3) {
            storage_fail_size = struct_carrier_layout(value.as.struct_val->struct_name, value.as.struct_val->field_names, 2).names;
            env_export_c_value(env, &value);
        } else {
            Environment *fresh = create_environment();
            storage_fail_size = stage == 0 ? sizeof(RecordStorageArena) : stage == 1 ? page_bytes : sizeof(StructValue);
            (void)bind_record(fresh, input);
        }
        _exit(0);
    }
    close(markers[1]); close(errors[1]);
    char marker[4] = {0}, error[4096] = {0};
    ssize_t marked = read(markers[0], marker, sizeof marker); assert(marked == 1);
    assert(marker[0] == (stage == 0 ? 'c' : 'm'));
    assert(read(markers[0], marker + 1, 1) == 0); close(markers[0]);
    size_t used = 0; ssize_t got;
    while ((got = read(errors[0], error + used, sizeof error - used - 1)) > 0) {
        used += (size_t)got; assert(used + 1 < sizeof error);
    }
    assert(got == 0); close(errors[0]);
    assert(!strcmp(error, stage < 2 ? "I cannot track my runtime value allocations.\n" :
        "I could not allocate an interpreter record.\n"));
    int status = 0; assert(waitpid(pid, &status, 0) == pid); assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    free_environment(env); release_value(input);
    printf("{\"allocation_refusal\":%d,\"aborted\":true,\"injection_observed\":true}\n", stage);
}
#endif
#if defined(NANO_RECORD_STORAGE_ASAN) && STORAGE_EXPECTED
static void poisoned_slot(void) {
    Environment *env = create_environment(); Value input = scalar_input(2), value = bind_record(env, input);
    volatile unsigned char *payload = (void *)value.as.struct_val->field_values;
    int descriptors[2]; assert(pipe(descriptors) == 0); pid_t pid = fork(); assert(pid >= 0);
    if (!pid) {
        close(descriptors[0]); assert(dup2(descriptors[1], STDERR_FILENO) >= 0); close(descriptors[1]);
        struct rlimit core = {0, 0}; setrlimit(RLIMIT_CORE, &core);
        drop_bindings(env); assert(env_journal_discard_fresh(env, value));
        volatile unsigned char byte = *payload; (void)byte; _exit(0);
    }
    close(descriptors[1]); char output[65536]; size_t used = 0; ssize_t size;
    while ((size = read(descriptors[0], output + used, sizeof output - used - 1)) > 0) { used += (size_t)size; assert(used + 1 < sizeof output); }
    assert(size == 0); close(descriptors[0]); output[used] = 0;
    int status = 0; assert(waitpid(pid, &status, 0) == pid);
    assert((WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) != 0)) && strstr(output, "AddressSanitizer") && strstr(output, "use-after-poison"));
    const char *path = getenv("NANO_RECORD_STORAGE_POISON_LOG");
    if (path) { FILE *f = fopen(path, "w"); assert(f); assert(fwrite(output, 1, used, f) == used); assert(fclose(f) == 0); }
    free_environment(env); release_value(input);
    puts("{\"poisoned_slot_control\":true,\"expected_asan_detection\":true}");
}
#endif
int main(void) {
    assert(setvbuf(stdout, NULL, _IONBF, 0) == 0);
    public_and_bounds(); reuse_and_counts(); shared_clear(false); shared_clear(true); clear_and_reuse();
    export_survival(false); export_survival(true); nested_and_history(); callable_copy(); carrier_refusal();
#if STORAGE_EXPECTED
    full_page_reentry(); partial_page_detach(false); partial_page_detach(true);
    for (int stage = 0; stage < 4; ++stage) allocation_refusal(stage);
#endif
#if defined(NANO_RECORD_STORAGE_ASAN) && STORAGE_EXPECTED
    poisoned_slot();
#endif
    gc_shutdown(); puts("I complete my binding storage controls."); return 0;
}
