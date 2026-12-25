#ifndef NANOLANG_PYBRIDGE_H
#define NANOLANG_PYBRIDGE_H

#include <stdint.h>
#include "nanolang.h"

#ifndef PYBRIDGE_API
#define PYBRIDGE_API
#endif

PYBRIDGE_API int64_t nl_pybridge_init(const char* requirements_json, int64_t privileged);
PYBRIDGE_API const char* nl_pybridge_request(const char* op, const char* params_json);
PYBRIDGE_API int64_t nl_pybridge_import(const char* module_name);
PYBRIDGE_API const char* nl_pybridge_call(int64_t handle, const char* method, const char* args_json, const char* kwargs_json);
PYBRIDGE_API const char* nl_pybridge_get(int64_t handle, const char* attr);
PYBRIDGE_API int64_t nl_pybridge_set(int64_t handle, const char* attr, const char* value_json);
PYBRIDGE_API int64_t nl_pybridge_release(int64_t handle);
PYBRIDGE_API const char* nl_pybridge_ping(void);
PYBRIDGE_API const char* nl_pybridge_sysinfo(void);
PYBRIDGE_API const char* nl_pybridge_deps(void);
PYBRIDGE_API void nl_pybridge_shutdown(void);

/* I return independently allocated JSON text, released here or with free. */
PYBRIDGE_API void nl_pybridge_request__nano_string_release_v1(const char *value);
PYBRIDGE_API void nl_pybridge_call__nano_string_release_v1(const char *value);
PYBRIDGE_API void nl_pybridge_get__nano_string_release_v1(const char *value);
PYBRIDGE_API void nl_pybridge_ping__nano_string_release_v1(const char *value);
PYBRIDGE_API void nl_pybridge_sysinfo__nano_string_release_v1(const char *value);
PYBRIDGE_API void nl_pybridge_deps__nano_string_release_v1(const char *value);

#endif
