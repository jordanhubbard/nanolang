#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "compiler_support.h"
#include "../../src/cJSON.h"
#include "../../src/module_builder.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <inttypes.h>

const char *nlc_module_header_constants(const char *source_path) {
    static _Thread_local char *snapshot;
    char *source = NULL;
    ModuleBuildMetadata *metadata = NULL;
    bool failed = false;
    size_t length = 0;
    struct stat st;
    free(snapshot);
    snapshot = NULL;
    if (!source_path || !source_path[0] || !(source = realpath(source_path, NULL)) ||
        stat(source, &st) != 0 || !S_ISREG(st.st_mode)) goto done;
    char *slash = strrchr(source, '/');
    if (!slash) goto done;
    if (slash == source) slash[1] = '\0';
    else *slash = '\0';
    metadata = module_load_metadata(source);
    if (!metadata) goto done;
    for (size_t i = 0; i < metadata->headers_count && !failed; ++i) {
        char *path = module_find_header(metadata->headers[i]);
        if (!path) continue;
        int count = 0;
        ConstantDef *constants = parse_c_header_constants(path, &count);
        free(path);
        for (int j = 0; j < count; ++j) {
            int extra = snprintf(NULL, 0, "%s=%" PRId64 "\n", constants[j].name, constants[j].value);
            if (extra < 0 || (size_t)extra >= SIZE_MAX - length) { failed = true; break; }
            char *grown = realloc(snapshot, length + (size_t)extra + 1);
            if (!grown) { failed = true; break; }
            snapshot = grown;
            snprintf(snapshot + length, (size_t)extra + 1, "%s=%" PRId64 "\n",
                     constants[j].name, constants[j].value);
            length += (size_t)extra;
        }
        for (int j = 0; j < count; ++j) free(constants[j].name);
        free(constants);
    }
done:
    free(source);
    module_metadata_free(metadata);
    if (failed) { free(snapshot); snapshot = NULL; }
    return snapshot ? snapshot : "";
}

const char *nlc_module_artifact(const char *source_path) {
    static _Thread_local char *snapshot;
    char *source = NULL, *generation = NULL, *library = NULL;
    ModuleBuildMetadata *metadata = NULL;
    ModuleBuildInfo *build = NULL;
    struct stat st;
    free(snapshot);
    snapshot = NULL;
    if (!source_path || !source_path[0] || !(source = realpath(source_path, NULL)) ||
        stat(source, &st) != 0 || !S_ISREG(st.st_mode)) goto done;
    char *slash = strrchr(source, '/');
    if (!slash) goto done;
    if (slash == source) slash[1] = '\0';
    else *slash = '\0';
    metadata = module_load_metadata(source);
    if (!metadata || !metadata->name || !metadata->name[0] ||
        metadata->c_sources_count == 0) goto done;
    const char *guard = getenv("NANOLANG_BOOTSTRAP_NO_CC");
    const char *pins = getenv("NANOLANG_BOOTSTRAP_PINNED_HOSTS");
    if (guard && !strcmp(guard, "1")) {
        /* I reuse the bootstrap driver's verified seed closure. An absent
         * binding cannot request a build from the mutable cache pointer. */
        if (!pins) goto done;
        cJSON *closure = cJSON_ParseWithOpts(pins, NULL, 1);
        const char *path = cJSON_GetStringValue(
            cJSON_GetObjectItemCaseSensitive(closure, metadata->module_dir));
        if (path && path[0] == '/') {
            snapshot = realpath(path, NULL);
            if (snapshot && strcmp(snapshot, path) != 0) {
                free(snapshot);
                snapshot = NULL;
            }
        }
        cJSON_Delete(closure);
        goto verify;
    }
    build = module_build(NULL, metadata);
    if (!build || !build->object_file || !(generation = strdup(build->object_file))) goto done;
    slash = strrchr(generation, '/');
    if (!slash) goto done;
    *slash = '\0';
#ifdef __APPLE__
    const char *extension = "dylib";
#else
    const char *extension = "so";
#endif
    /* I bind the immutable generation returned by this build, not .build/current. */
    int library_length = snprintf(NULL, 0, "%s/lib%s.%s",
                                  generation, metadata->name, extension);
    if (library_length < 0) goto done;
    library = malloc((size_t)library_length + 1U);
    if (!library || snprintf(library, (size_t)library_length + 1U,
                             "%s/lib%s.%s", generation, metadata->name,
                             extension) != library_length) {
        free(library);
        library = NULL;
        goto done;
    }
    snapshot = realpath(library, NULL);
verify:
    if (snapshot && (stat(snapshot, &st) != 0 || !S_ISREG(st.st_mode))) {
        free(snapshot);
        snapshot = NULL;
    }
done:
    free(source);
    free(generation);
    free(library);
    module_build_info_free(build);
    module_metadata_free(metadata);
    return snapshot ? snapshot : "";
}
