/* I print one named function's emitted NanoISA code bytes as hex (#1287).
 * The .nvm container parse (nvm_deserialize) is a trusted C boundary; the
 * instruction bytes themselves are decoded by my Coq-extracted checker. */
#include "nvm_format.h"
#include "nvm_v2_sections.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s FILE.nvm FUNCTION\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "I cannot read %s\n", argv[1]); return 1; }
    uint8_t *data = NULL;
    size_t size = 0, cap = 0;
    for (;;) {
        if (size == cap) {
            cap = cap ? cap * 2 : 4096;
            uint8_t *grown = realloc(data, cap);
            if (!grown) { free(data); fclose(f); return 1; }
            data = grown;
        }
        size_t got = fread(data + size, 1, cap - size, f);
        size += got;
        if (got == 0) break;
    }
    fclose(f);
    if (size > UINT32_MAX) { free(data); return 1; }
    /* I accept the default v2 container through the production v1 bridge. */
    NvmModule *mod = NULL;
    NvmV2Module v2;
    memset(&v2, 0, sizeof v2);
    if (nvm_v2_module_deserialize(data, size, &v2) == NVM_V2_OK) {
        if (nvm_v2_to_nvm_module(&v2, &mod) != NVM_V2_OK) mod = NULL;
        nvm_v2_module_free(&v2);
    }
    free(data);
    if (!mod) { fprintf(stderr, "I cannot decode the %s container\n", argv[1]); return 1; }
    int status = 1;
    for (uint32_t i = 0; i < mod->function_count; i++) {
        const NvmFunctionEntry *fn = &mod->functions[i];
        if (fn->name_idx >= mod->string_count) continue;
        if (strcmp(mod->strings[fn->name_idx], argv[2]) != 0) continue;
        if ((uint64_t)fn->code_offset + fn->code_length > mod->code_size) break;
        for (uint32_t k = 0; k < fn->code_length; k++)
            printf("%02x", mod->code[fn->code_offset + k]);
        printf("\n");
        status = 0;
        break;
    }
    if (status) fprintf(stderr, "I found no code for %s\n", argv[2]);
    nvm_module_free(mod);
    return status;
}
