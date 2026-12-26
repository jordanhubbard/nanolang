/* Exercise length-aware VmBString heap accounting and owner-heap intrinsics. */
#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nanovm/heap.h"
#include "nanovm/vm.h"
#include "nanovm/vm_ffi.h"
#include "nanovm/cop_protocol.h"
#include "nanoisa/assembler.h"
#include "../../src/nanovm/bstring_intrinsics.inc"

int g_argc;
char **g_argv;

static void test_bstring_heap_and_utf8(void) {
    VmHeap heap;
    vm_heap_init(&heap);

    const uint8_t raw[] = {'A', 0x00, 'B'};
    VmBString *b = vm_bstring_new(&heap, raw, 3);
    assert(b && b->header.obj_type == TAG_BSTRING && b->length == 3 && !b->is_utf8);
    assert(vm_bstring_utf8_length(b) == -1);
    assert(vm_bstring_utf8_char_at(b, 0) == -1);
    assert(vm_bstring_validate_utf8(b));
    assert(b->is_utf8);
    assert(vm_bstring_utf8_length(b) == 3);
    assert(vm_bstring_utf8_char_at(b, 0) == 'A');
    assert(vm_bstring_utf8_char_at(b, 1) == 0);
    assert(vm_bstring_utf8_char_at(b, 2) == 'B');
    assert(vm_bstring_utf8_char_at(b, 3) == -1);
    assert(vm_bstring_utf8_char_at(b, -1) == -1);

    const uint8_t bad[] = {0xFF, 0xFE};
    VmBString *inv = vm_bstring_new(&heap, bad, 2);
    assert(inv && !vm_bstring_validate_utf8(inv));
    assert(!inv->is_utf8 && vm_bstring_utf8_length(inv) == -1);

    VmBString *joined = vm_bstring_concat(&heap, b, b);
    assert(joined && joined->length == 6 && joined->is_utf8);
    assert(joined->data[1] == 0 && joined->data[4] == 0);

    VmBString *sub = vm_bstring_substr(&heap, joined, 1, 4);
    assert(sub && sub->length == 4 && sub->is_utf8);
    assert(sub->data[0] == 0 && sub->data[1] == 'B' && sub->data[2] == 'A' && sub->data[3] == 0);

    VmBString *clamped = vm_bstring_substr(&heap, b, 1, INT64_MAX);
    assert(clamped && clamped->length == 2 && clamped->data[0] == 0 && clamped->data[1] == 'B');

    VmBString *neg = vm_bstring_substr(&heap, b, -1, 2);
    assert(neg && neg->length == 0 && !neg->is_utf8);

    VmBString *oob = vm_bstring_substr(&heap, b, 99, 5);
    assert(oob && oob->length == 0 && oob->is_utf8);

    VmBString *same = vm_bstring_new(&heap, raw, 3);
    assert(vm_bstring_equal(b, same));
    assert(!vm_bstring_equal(b, inv));

    vm_release(&heap, val_bstring(b));
    vm_release(&heap, val_bstring(inv));
    vm_release(&heap, val_bstring(joined));
    vm_release(&heap, val_bstring(sub));
    vm_release(&heap, val_bstring(clamped));
    vm_release(&heap, val_bstring(neg));
    vm_release(&heap, val_bstring(oob));
    vm_release(&heap, val_bstring(same));
    assert(!heap.stats.num_objects && heap.stats.allocated == heap.stats.freed);
    vm_heap_destroy(&heap);
}

static void test_bstring_intrinsic_contracts(void) {
    AsmResult err;
    NvmModule *module = asm_assemble(
        ".import \"\" \"vm_bstr_new\" bstring string\n"
        ".import \"\" \"vm_bstr_new_binary\" bstring array\n"
        ".import \"\" \"vm_bstr_length\" int bstring\n"
        ".import \"\" \"vm_bstr_byte_at\" int bstring int\n"
        ".import \"\" \"vm_bstr_to_cstr\" string bstring\n"
        ".import \"\" \"vm_bstr_free\" void bstring\n"
        ".entry main\n.function main 0 0 0 int 1\nPUSH_I64 0\nRET\n.end\n",
        &err);
    assert(module);

    VmState vm;
    vm_init(&vm, module);
    vm.isolate_ffi = true;

    /* Build [65u8, 0u8, 66u8] and convert to bstring via vm_bstr_new_binary */
    VmArray *bytes = vm_array_new(&vm.heap, TAG_U8, 4);
    assert(bytes);
    assert(vm_array_push(&vm.heap, bytes, val_u8(65)));
    assert(vm_array_push(&vm.heap, bytes, val_u8(0)));
    assert(vm_array_push(&vm.heap, bytes, val_u8(66)));

    NanoValue args[3] = {val_array(bytes), val_void(), val_void()};
    NanoValue result = val_void();
    char diag[256] = "";
    assert(vm_ffi_call_vm(&vm, module, 1, args, 1, &result, diag, sizeof diag));
    assert(result.tag == TAG_BSTRING && result.as.bstring->length == 3 && vm.cop_pid < 0);
    NanoValue bs = result;

    /* Length retains embedded NUL */
    args[0] = bs;
    assert(vm_ffi_call_vm(&vm, module, 2, args, 1, &result, diag, sizeof diag));
    assert(result.tag == TAG_INT && result.as.i64 == 3);

    /* Byte at valid and invalid indices */
    args[0] = bs;
    args[1] = val_int(1);
    assert(vm_ffi_call_vm(&vm, module, 3, args, 2, &result, diag, sizeof diag));
    assert(result.tag == TAG_INT && result.as.i64 == 0);
    args[1] = val_int(2);
    assert(vm_ffi_call_vm(&vm, module, 3, args, 2, &result, diag, sizeof diag));
    assert(result.tag == TAG_INT && result.as.i64 == 66);
    args[1] = val_int(-1);
    assert(vm_ffi_call_vm(&vm, module, 3, args, 2, &result, diag, sizeof diag));
    assert(result.tag == TAG_INT && result.as.i64 == 0);

    /* bstr_to_cstr truncates at first NUL byte */
    args[0] = bs;
    assert(vm_ffi_call_vm(&vm, module, 4, args, 1, &result, diag, sizeof diag));
    assert(result.tag == TAG_STRING && vmstring_len(result.as.string) == 1);
    assert(strcmp(vmstring_cstr(result.as.string), "A") == 0);
    vm_release(&vm.heap, result);

    /* Refusal: wrong arity directly to vm_bstr_intrinsic must fail closed */
    assert(!vm_bstr_intrinsic(module, 2, vm_bstr_import(module, 2), args, 0,
                              &result, &vm.heap, diag, sizeof diag));

    /* Refusal: passing TAG_STRING to vm_bstr_length must fail closed */
    VmString *plain = vm_string_new(&vm.heap, "hi", 2);
    args[0] = val_string(plain);
    assert(!vm_ffi_call_vm(&vm, module, 2, args, 1, &result, diag, sizeof diag));
    vm_release(&vm.heap, val_string(plain));

    /* Refusal: passing array<int> to vm_bstr_new_binary must fail closed */
    VmArray *ints = vm_array_new(&vm.heap, TAG_INT, 2);
    assert(vm_array_push(&vm.heap, ints, val_int(65)));
    args[0] = val_array(ints);
    assert(!vm_ffi_call_vm(&vm, module, 1, args, 1, &result, diag, sizeof diag));
    vm_release(&vm.heap, val_array(ints));

    /* Refusal: foreign namespace must not match owner-heap bstring intrinsic */
    assert(vm_bstr_import(module, 2));
    module->imports[2].module_name_idx = nvm_add_string(module, "foreign", 7);
    assert(!vm_bstr_import(module, 2));
    module->imports[2].module_name_idx = nvm_add_string(module, "", 0);
    assert(vm_bstr_import(module, 2));

    /* Refusal: isolated batch dispatch must refuse bstring intrinsics */
    args[0] = bs;
    CopBatchCall call = {.import_idx = 2, .arg_count = 1, .args = args};
    assert(!vm_ffi_call_cop_batch(&vm, module, &call, 1, &result, &vm.heap, diag, sizeof diag));

    /* Free intrinsic succeeds and leaves refcount accounting exact */
    assert(vm_ffi_call_vm(&vm, module, 5, args, 1, &result, diag, sizeof diag));
    assert(result.tag == TAG_VOID);

    vm_release(&vm.heap, bs);
    vm_release(&vm.heap, val_array(bytes));
    vm_destroy(&vm);
    assert(!vm.heap.stats.num_objects && vm.heap.stats.allocated == vm.heap.stats.freed);
    nvm_module_free(module);
    vm_ffi_shutdown();
}

int main(void) {
    test_bstring_heap_and_utf8();
    test_bstring_intrinsic_contracts();
    puts("I passed bstring heap and owner-heap intrinsic checks.");
    return 0;
}
