/* I retain exact reserved capacities in my existing private array owners. */
static void emit_list_intrinsic_runtime(Nvm2cBuf *b, int need_reserve, int need_capacity) {
    const char *names[] = {"narr", "nsarr", "nrarr"};
    const char *conditions[] = {
        "array.integer == 3 || array.integer == 10 || array.integer == 12 || array.integer == 15",
        "array.integer == 5", "array.integer == 6"
    };
    int present[] = {b->has_integer_arrays, b->has_string_arrays, b->has_record_array_allocations};
    if (need_reserve) {
        nvm2c_puts(b,
            "static inline void nhost_vm_list_reserve_empty(nmap_value array, int64_t requested) {\n"
            "    if (array.kind != 7 || !array.text || requested < 0 || requested > INT32_MAX) NVM2C_ABORT();\n"
            "    size_t capacity = (size_t)requested;\n");
        for (unsigned i = 0; i < 3; ++i) {
            if (!present[i]) continue;
            const char *name = names[i];
            nvm2c_printf(b,
                "    if (%s) {\n"
                "        %s_t a = (%s_t)array.text; struct %s_owner *owner = a->owner;\n"
                "        if (a->len || !owner || owner->data != a->data || capacity > SIZE_MAX / sizeof *a->data) NVM2C_ABORT();\n",
                conditions[i], name, name, name);
            if (!i) nvm2c_puts(b, "        if (owner->environments) NVM2C_ABORT();\n");
            nvm2c_puts(b,
                "        if (capacity == owner->cap) { owner->list_reservation = 1; return; }\n"
                "        size_t bytes = capacity * sizeof *a->data, old = owner->cap * sizeof *a->data;\n"
                "        if (old > owner->bytes || bytes > SIZE_MAX - (owner->bytes - old)) NVM2C_ABORT();\n"
                "        void *replacement = capacity ? calloc(capacity, sizeof *a->data) : NULL;\n"
                "        if (capacity && !replacement) NVM2C_ABORT();\n"
                "        free(owner->data); a->data = replacement; owner->data = replacement; owner->cap = capacity; owner->list_reservation = 1;\n"
                "        nagg_drop(old); owner->bytes -= old; nagg_add(bytes); owner->bytes += bytes;\n"
                "        return;\n    }\n");
        }
        nvm2c_puts(b, "    NVM2C_ABORT();\n}\n");
    }
    if (need_capacity) {
        nvm2c_puts(b,
            "static inline int64_t nhost_vm_list_capacity(nmap_value array) {\n"
            "    if (array.kind != 7 || !array.text) NVM2C_ABORT();\n");
        for (unsigned i = 0; i < 3; ++i) {
            if (!present[i]) continue;
            const char *name = names[i];
            nvm2c_printf(b,
                "    if (%s) {\n"
                "        %s_t a = (%s_t)array.text; struct %s_owner *owner = a->owner;\n"
                "        if (!owner || owner->data != a->data || owner->cap > INT64_MAX) NVM2C_ABORT();\n"
                "        return (int64_t)(owner->cap || owner->list_reservation ? owner->cap : 8);\n    }\n", conditions[i], name, name, name);
        }
        nvm2c_puts(b, "    NVM2C_ABORT();\n}\n");
    }
}
