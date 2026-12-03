#include "../list_intrinsic_contracts.h"
#include <limits.h>

static const NanoListIntrinsicContract *vm_list_import(const NvmModule *module, uint32_t index) {
    if (!module || index >= module->import_count || !module->imports || !module->string_lengths) return NULL;
    const NvmImportEntry *import = &module->imports[index];
    const char *space = nvm_get_string(module, import->module_name_idx);
    const char *name = nvm_get_string(module, import->function_name_idx);
    if (import->kind != NVM_IMPORT_FFI || !space || !name || space[0] ||
        module->string_lengths[import->module_name_idx] != 0 ||
        module->string_lengths[import->function_name_idx] != strlen(name)) return NULL;
    return nano_list_intrinsic_contract(name);
}

static bool vm_list_intrinsic(const NvmModule *module, uint32_t index,
                               const NanoListIntrinsicContract *contract,
                               NanoValue *args, int count, NanoValue *result,
                               VmHeap *heap, char *error, size_t error_size) {
    const NvmImportEntry *import = &module->imports[index];
    const uint8_t *types = module->import_param_types ? module->import_param_types[index] : NULL;
    if (!heap || !result || !args || !types || count != contract->argc ||
        import->param_count != contract->argc || import->return_type != contract->result) {
        snprintf(error, error_size, "I require the exact owner-heap list signature");
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (types[i] != contract->parameters[i] || args[i].tag != types[i]) {
            snprintf(error, error_size, "I require exact owner-heap list operand tags");
            return false;
        }
    }
    VmArray *array = args[0].as.array;
    if (!array || array->header.obj_type != TAG_ARRAY) {
        snprintf(error, error_size, "I require a live list receiver");
        return false;
    }
    if (contract->argc == 1) {
        *result = val_int(array->capacity);
        return true;
    }
    int64_t capacity = args[1].as.i64;
    if (capacity < 0 || capacity > INT_MAX ||
        !vm_array_reserve_empty(heap, array, (uint32_t)capacity)) {
        snprintf(error, error_size, "I cannot reserve this empty list capacity");
        return false;
    }
    *result = val_void();
    return true;
}
