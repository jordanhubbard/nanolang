/* I change the existing array owner so every alias sees the same reservation. */
static void emit_list_intrinsic_runtime(Nvm2cBuf *b, int reserve, int capacity) {
    const char *names[] = {"narr", "nsarr", "nrarr"};
    const int present[] = {b->has_integer_arrays, b->has_string_arrays, b->has_record_array_allocations};
    char words[192];
    snprintf(words, sizeof words, "kind == %u || kind == %u || kind == %u || kind == %u || kind == %u || kind == %u",
             NVM2C_VK_ARR, NVM2C_VK_BARR, NVM2C_VK_FARR, NVM2C_VK_FNARR, NVM2C_VK_U8ARR, NVM2C_VK_NARR);
    const char *matches[] = {words, "kind == 5", "kind == 6"};

    if (reserve) {
        nvm2c_puts(b,
            "#include <limits.h>\n"
            "static inline void nhost_list_reserve_empty(nmap_value array, int64_t requested) {\n"
            "    if (array.kind != 7 || !array.text || requested < 0 || requested > INT_MAX) NVM2C_ABORT();\n"
            "    int64_t kind = array.integer; (void)kind;\n");
        for (unsigned i = 0; i < 3; ++i) {
            if (!present[i]) continue;
            const char *name = names[i];
            nvm2c_printf(b,
                "    if (%s) {\n"
                "        %s_t a = (%s_t)array.text;\n"
                "        struct %s_owner *owner = a->owner;\n",
                matches[i], name, name, name);
            if (i == 0)
                nvm2c_printf(b,
                    "        size_t width = kind == %u || kind == %u ? 1 : kind == %u || kind == %u ? 8 : %zu;\n",
                    NVM2C_VK_BARR, NVM2C_VK_U8ARR, NVM2C_VK_ARR, NVM2C_VK_FARR, sizeof(NanoValue));
            else
                nvm2c_printf(b, "        size_t width = %zu;\n", sizeof(NanoValue));
            nvm2c_puts(b,
                "        if (a->len || !owner || owner->data != a->data ||\n"
                "            (uint64_t)requested > UINT32_MAX / width ||\n"
                "            (uint64_t)requested > SIZE_MAX / sizeof *a->data) NVM2C_ABORT();\n"
                "        size_t count = (size_t)requested;\n"
                "        if (count != owner->cap) {\n"
                "            size_t old = owner->cap * sizeof *a->data;\n");
            if (i == 0)
                nvm2c_puts(b,
                    "            if (owner->environments) {\n"
                    "                size_t extra = owner->cap * sizeof *owner->environments;\n"
                    "                if (extra > SIZE_MAX - old) NVM2C_ABORT();\n"
                    "                old += extra;\n"
                    "            }\n");
            nvm2c_puts(b,
                "            size_t bytes = count * sizeof *a->data;\n"
                "            if (old > owner->bytes || bytes > SIZE_MAX - (owner->bytes - old)) NVM2C_ABORT();\n"
                "            void *data = count ? calloc(count, sizeof *a->data) : NULL;\n"
                "            if (count && !data) NVM2C_ABORT();\n");
            if (i == 0)
                nvm2c_puts(b, "            free(owner->environments); owner->environments = NULL;\n");
            nvm2c_puts(b,
                "            free(owner->data);\n"
                "            a->data = data; owner->data = data; owner->cap = count;\n"
                "            nagg_drop(old); nagg_add(bytes); owner->bytes = owner->bytes - old + bytes;\n"
                "        }\n"
                "        owner->list_reservation = 1;\n"
                "        return;\n"
                "    }\n");
        }
        nvm2c_puts(b, "    NVM2C_ABORT();\n}\n");
    }
    if (capacity) {
        nvm2c_puts(b,
            "static inline int64_t nhost_list_capacity(nmap_value array) {\n"
            "    if (array.kind != 7 || !array.text) NVM2C_ABORT();\n"
            "    int64_t kind = array.integer; (void)kind;\n");
        for (unsigned i = 0; i < 3; ++i) {
            if (!present[i]) continue;
            const char *name = names[i];
            nvm2c_printf(b,
                "    if (%s) {\n"
                "        %s_t a = (%s_t)array.text;\n"
                "        const struct %s_owner *owner = a->owner;\n"
                "        if (!owner || owner->data != a->data || owner->cap > INT64_MAX) NVM2C_ABORT();\n"
                "        return owner->cap || owner->list_reservation ? (int64_t)owner->cap : 8;\n"
                "    }\n", matches[i], name, name, name);
        }
        nvm2c_puts(b, "    NVM2C_ABORT();\n}\n");
    }
}
