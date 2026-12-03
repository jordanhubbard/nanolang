/* I exercise reservation failure, accounting and actual owner-heap dispatch. */
#include <assert.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
static bool refuse_storage;
static void *reservation_calloc(size_t count, size_t size) {
    return refuse_storage ? NULL : calloc(count, size);
}
#define calloc reservation_calloc
#include "../../src/nanovm/heap.c"
#undef calloc
#include "nanovm/vm.h"
#include "nanovm/vm_ffi.h"
#include "nanovm/cop_protocol.h"
#include "nanoisa/assembler.h"
#include "../../src/nanovm/list_intrinsics.inc"
int g_argc;
char **g_argv;

static void storage(void) {
    VmHeap heap; vm_heap_init(&heap);
    const uint8_t tags[] = {TAG_BOOL, TAG_INT, TAG_STRING, TAG_STRUCT};
    for (size_t i = 0; i < sizeof tags; ++i) {
        VmArray *array = vm_array_new(&heap, tags[i], 8);
        assert(array);
        NanoValue owner = val_array(array);
        vm_retain(&heap, owner);
        uint32_t references = array->header.ref_count;
        void *previous = array->unboxed ? array->packed : array->elements;
        VmHeapStats stats = heap.stats;
        refuse_storage = true;
        assert(!vm_array_reserve_empty(&heap, array, 17));
        refuse_storage = false;
        assert(array->capacity == 8 && !array->length && !array->list_reservation);
        assert((array->unboxed ? array->packed : array->elements) == previous);
        assert(heap.stats.allocated == stats.allocated && heap.stats.freed == stats.freed);
        assert(heap.stats.allocation_calls == stats.allocation_calls);
        assert(vm_array_reserve_empty(&heap, array, 17));
        assert(array->capacity == 17 && array->header.ref_count == references);
        assert(vm_array_reserve_empty(&heap, array, 0));
        assert(array->capacity == 0 && !array->length && array->list_reservation);
        assert(!(array->unboxed ? array->packed : array->elements));
        if (tags[i] == TAG_INT || tags[i] == TAG_BOOL) {
            assert(vm_array_push(&heap, array, tags[i] == TAG_INT ? val_int(42) : val_bool(true)));
            assert(array->capacity == 8 && array->length == 1);
            previous = array->packed;
            stats = heap.stats;
            assert(!vm_array_reserve_empty(&heap, array, 9));
            assert(array->packed == previous && array->capacity == 8 && array->length == 1);
            assert(heap.stats.allocated == stats.allocated && heap.stats.freed == stats.freed);
        }
        bool boxed = !array->unboxed;
        vm_release(&heap, owner); vm_release(&heap, owner);
        if (boxed) assert(array->header.ref_count == 0 && array->header.buffered);
    }
    /* I retain the existing deferred release of boxed suspect roots. */
    assert(heap.stats.num_objects == 2 && heap.cycle_count == 2);
    assert(heap.stats.allocated - heap.stats.freed == 2 * sizeof(VmArray));
    assert(vm_gc_collect_cycles(&heap) == 2);
    assert(!heap.stats.num_objects && heap.stats.allocated == heap.stats.freed);
    vm_heap_destroy(&heap);
}

static void contracts(void) {
    AsmResult error;
    NvmModule *module = asm_assemble(
        ".import \"\" \"vm_list_reserve_empty\" void array int\n"
        ".import \"\" \"vm_list_capacity\" int array\n"
        ".entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n", &error);
    assert(module);
    VmState vm; vm_init(&vm, module); vm.isolate_ffi = true;
    VmHeapStats constants = vm.heap.stats;
    assert(constants.num_objects > 0 && vm.module_constants.count > 0);
    uint32_t *constant_references = calloc(vm.module_constants.count, sizeof *constant_references);
    assert(constant_references);
    for (uint32_t i = 0; i < vm.module_constants.count; ++i)
        constant_references[i] = vm.module_constants.strings[i]->header.ref_count;
    VmArray *array = vm_array_new(&vm.heap, TAG_INT, 8);
    assert(array);
    NanoValue args[] = {val_array(array), val_int(9)}, result = val_void();
    char diagnostic[256] = "";
    assert(!vm_list_intrinsic(module, 0, vm_list_import(module, 0), args, 1,
                              &result, &vm.heap, diagnostic, sizeof diagnostic));
    assert(vm_ffi_call_vm(&vm, module, 0, args, 2, &result, diagnostic, sizeof diagnostic));
    assert(result.tag == TAG_VOID && array->capacity == 9 && vm.cop_pid < 0);
    assert(vm_ffi_call(module, 1, args, 1, &result, &vm.heap, diagnostic, sizeof diagnostic));
    assert(result.tag == TAG_INT && result.as.i64 == 9);
    args[1] = val_int(-1);
    assert(!vm_ffi_call_vm(&vm, module, 0, args, 2, &result, diagnostic, sizeof diagnostic));
    args[1] = val_int(INT64_MAX);
    assert(!vm_ffi_call_vm(&vm, module, 0, args, 2, &result, diagnostic, sizeof diagnostic));
    assert(array->capacity == 9 && !array->length);
    args[1] = val_bool(true);
    assert(!vm_ffi_call_vm(&vm, module, 0, args, 2, &result, diagnostic, sizeof diagnostic));
    args[1] = val_int(1);
    module->import_param_types[0][1] = TAG_BOOL;
    assert(!vm_ffi_call_vm(&vm, module, 0, args, 2, &result, diagnostic, sizeof diagnostic));
    module->import_param_types[0][1] = TAG_INT;
    module->imports[0].return_type = TAG_BOOL;
    assert(!vm_ffi_call_vm(&vm, module, 0, args, 2, &result, diagnostic, sizeof diagnostic));
    module->imports[0].return_type = TAG_VOID;
    assert(vm_list_import(module, 0));
    module->imports[0].module_name_idx = nvm_add_string(module, "foreign", 7);
    assert(!vm_list_import(module, 0));
    module->imports[0].module_name_idx = nvm_add_string(module, "", 0);
    assert(vm_list_import(module, 0));
    assert(vm_ffi_call_cop(&vm, module, 0, args, 2, &result, &vm.heap, diagnostic, sizeof diagnostic));
    assert(array->capacity == 1 && vm.cop_pid < 0);
    CopBatchCall call = {.import_idx = 0, .arg_count = 2, .args = args};
    assert(!vm_ffi_call_cop_batch(&vm, module, &call, 1, &result, &vm.heap, diagnostic, sizeof diagnostic));
    assert(array->capacity == 1 && vm.cop_pid < 0);
    vm_release(&vm.heap, args[0]);
    assert(vm.heap.stats.num_objects == constants.num_objects);
    assert(vm.heap.stats.allocated - vm.heap.stats.freed == constants.allocated - constants.freed);
    for (uint32_t i = 0; i < vm.module_constants.count; ++i)
        assert(vm.module_constants.strings[i]->header.ref_count == constant_references[i]);
    free(constant_references);
    vm_destroy(&vm);
    assert(!vm.heap.stats.num_objects && vm.heap.stats.allocated == vm.heap.stats.freed);
    nvm_module_free(module); vm_ffi_shutdown();
}
int main(void) {
    storage(); contracts();
    puts("I preserve list reservation, aliases, failure state, exact contracts and owner-heap isolation.");
    return 0;
}
