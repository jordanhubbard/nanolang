#include "../bstring_intrinsic_contracts.h"

static const NanoBStringIntrinsicContract *vm_bstr_import(const NvmModule *module, uint32_t index) {
    if (!module || index >= module->import_count || !module->imports || !module->string_lengths) return NULL;
    const NvmImportEntry *import = &module->imports[index];
    const char *space = nvm_get_string(module, import->module_name_idx);
    const char *name = nvm_get_string(module, import->function_name_idx);
    if (import->kind != NVM_IMPORT_FFI || !space || !name || space[0] ||
        module->string_lengths[import->module_name_idx] != 0 ||
        module->string_lengths[import->function_name_idx] != strlen(name)) return NULL;
    return nano_bstring_intrinsic_contract(name);
}

static bool vm_bstr_live(const NanoValue *v, VmBString **out, char *error, size_t error_size) {
    VmBString *b = v->as.bstring;
    if (!b || b->header.obj_type != TAG_BSTRING) {
        snprintf(error, error_size, "I require a live bstring receiver");
        return false;
    }
    *out = b;
    return true;
}

static bool vm_bstr_intrinsic(const NvmModule *module, uint32_t index,
                              const NanoBStringIntrinsicContract *contract,
                              NanoValue *args, int count, NanoValue *result,
                              VmHeap *heap, char *error, size_t error_size) {
    const NvmImportEntry *import = &module->imports[index];
    const uint8_t *types = module->import_param_types ? module->import_param_types[index] : NULL;
    if (!heap || !result || !args || !types || count != contract->argc ||
        import->param_count != contract->argc || import->return_type != contract->result) {
        snprintf(error, error_size, "I require the exact owner-heap bstring signature");
        return false;
    }
    for (int i = 0; i < count; ++i) {
        if (types[i] != contract->parameters[i] || args[i].tag != types[i]) {
            snprintf(error, error_size, "I require exact owner-heap bstring operand tags");
            return false;
        }
    }

    const char *name = contract->name;
    if (!strcmp(name, "vm_bstr_new")) {
        VmString *s = args[0].as.string;
        const uint8_t *bytes = s ? (const uint8_t *)vmstring_cstr(s) : (const uint8_t *)"";
        uint32_t len = s ? vmstring_len(s) : 0;
        VmBString *b = vm_bstring_new(heap, bytes, len);
        if (!b) {
            snprintf(error, error_size, "I could not allocate bstring");
            return false;
        }
        *result = val_bstring(b);
        return true;
    }
    if (!strcmp(name, "vm_bstr_new_binary")) {
        VmArray *array = args[0].as.array;
        if (!array || array->header.obj_type != TAG_ARRAY) {
            snprintf(error, error_size, "I require a live u8 array for bstr_new_binary");
            return false;
        }
        if (array->length > 0 && array->elem_type != TAG_U8) {
            snprintf(error, error_size, "I require a u8 byte array for bstr_new_binary");
            return false;
        }
        if (array->length == 0) {
            VmBString *empty = vm_bstring_new(heap, (const uint8_t *)"", 0);
            if (!empty) {
                snprintf(error, error_size, "I could not allocate empty bstring");
                return false;
            }
            *result = val_bstring(empty);
            return true;
        }
        uint8_t *buf = malloc(array->length);
        if (!buf) {
            snprintf(error, error_size, "I could not allocate bstring binary buffer");
            return false;
        }
        for (uint32_t i = 0; i < array->length; ++i) {
            NanoValue elem = vm_array_get(array, i);
            if (elem.tag != TAG_U8) {
                free(buf);
                snprintf(error, error_size, "I require u8 elements for bstr_new_binary");
                return false;
            }
            buf[i] = elem.as.u8;
        }
        VmBString *b = vm_bstring_new(heap, buf, array->length);
        free(buf);
        if (!b) {
            snprintf(error, error_size, "I could not allocate binary bstring");
            return false;
        }
        *result = val_bstring(b);
        return true;
    }
    if (!strcmp(name, "vm_bstr_length")) {
        VmBString *b = NULL;
        if (!vm_bstr_live(&args[0], &b, error, error_size)) return false;
        *result = val_int((int64_t)b->length);
        return true;
    }
    if (!strcmp(name, "vm_bstr_byte_at")) {
        VmBString *b = NULL;
        if (!vm_bstr_live(&args[0], &b, error, error_size)) return false;
        int64_t idx = args[1].as.i64;
        if (idx < 0 || (uint64_t)idx >= (uint64_t)b->length) {
            *result = val_int(0);
        } else {
            *result = val_int((int64_t)b->data[(uint32_t)idx]);
        }
        return true;
    }
    if (!strcmp(name, "vm_bstr_concat")) {
        VmBString *a = NULL, *b = NULL;
        if (!vm_bstr_live(&args[0], &a, error, error_size) ||
            !vm_bstr_live(&args[1], &b, error, error_size)) return false;
        VmBString *out = vm_bstring_concat(heap, a, b);
        if (!out) {
            snprintf(error, error_size, "I could not concatenate bstrings");
            return false;
        }
        *result = val_bstring(out);
        return true;
    }
    if (!strcmp(name, "vm_bstr_substring")) {
        VmBString *b = NULL;
        if (!vm_bstr_live(&args[0], &b, error, error_size)) return false;
        VmBString *out = vm_bstring_substr(heap, b, args[1].as.i64, args[2].as.i64);
        if (!out) {
            snprintf(error, error_size, "I could not slice bstring");
            return false;
        }
        *result = val_bstring(out);
        return true;
    }
    if (!strcmp(name, "vm_bstr_equals")) {
        VmBString *a = NULL, *b = NULL;
        if (!vm_bstr_live(&args[0], &a, error, error_size) ||
            !vm_bstr_live(&args[1], &b, error, error_size)) return false;
        *result = val_bool(vm_bstring_equal(a, b));
        return true;
    }
    if (!strcmp(name, "vm_bstr_validate_utf8")) {
        VmBString *b = NULL;
        if (!vm_bstr_live(&args[0], &b, error, error_size)) return false;
        *result = val_bool(vm_bstring_validate_utf8(b));
        return true;
    }
    if (!strcmp(name, "vm_bstr_utf8_length")) {
        VmBString *b = NULL;
        if (!vm_bstr_live(&args[0], &b, error, error_size)) return false;
        *result = val_int(vm_bstring_utf8_length(b));
        return true;
    }
    if (!strcmp(name, "vm_bstr_utf8_char_at")) {
        VmBString *b = NULL;
        if (!vm_bstr_live(&args[0], &b, error, error_size)) return false;
        *result = val_int(vm_bstring_utf8_char_at(b, args[1].as.i64));
        return true;
    }
    if (!strcmp(name, "vm_bstr_to_cstr")) {
        VmBString *b = NULL;
        if (!vm_bstr_live(&args[0], &b, error, error_size)) return false;
        size_t cstr_len = strnlen((const char *)b->data, b->length);
        VmString *out = vm_string_new(heap, (const char *)b->data, (uint32_t)cstr_len);
        if (!out) {
            snprintf(error, error_size, "I could not convert bstring to string");
            return false;
        }
        *result = val_string(out);
        return true;
    }
    if (!strcmp(name, "vm_bstr_free")) {
        VmBString *b = NULL;
        if (!vm_bstr_live(&args[0], &b, error, error_size)) return false;
        *result = val_void();
        return true;
    }
    snprintf(error, error_size, "Unknown owner-heap bstring intrinsic");
    return false;
}
