/* I keep my bridge private to this artifact, including its helper lifetime. */
#define PYBRIDGE_API static inline
#include "../pybridge/pybridge.c"
#undef PYBRIDGE_API

int64_t mpl_init(int64_t privileged) {
    return nl_pybridge_init("[\"matplotlib\"]", privileged);
}

const char* mpl_render_png(const char* spec_json, int64_t inline_base64) {
    const char *spec = (spec_json && spec_json[0]) ? spec_json : "null";
    const char *inline_val = inline_base64 ? "true" : "false";
    size_t len = (size_t)snprintf(NULL, 0, "{\"spec\":%s,\"inline\":%s}", spec, inline_val);
    char *params = malloc(len + 1);
    if (!params) return strdup("");
    snprintf(params, len + 1, "{\"spec\":%s,\"inline\":%s}", spec, inline_val);

    const char* response = nl_pybridge_request("mpl_render_png", params);
    free(params);
    return response;
}

void mpl_shutdown(void) {
    nl_pybridge_shutdown();
}

/* I return owned text on success and empty failure paths alike. */
void mpl_render_png__nano_string_release_v1(const char *value) { free((void *)value); }
