#ifndef NANOVM_VMD_WINDOWS_H
#define NANOVM_VMD_WINDOWS_H

#include "../platform/windows/local_pipe.h"

/* I give each Windows user and logon session a local daemon namespace. */
static inline bool vmd_windows_name(char *name, size_t size, const char *prefix,
                                    const char *sid) {
    const char *instance = getenv("NANOVMD_SOCKET");
    if (!instance) instance = "default";
    size_t length = strspn(instance, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-");
    DWORD session;
    if (!length || length > 48 || instance[length] ||
        !ProcessIdToSessionId(GetCurrentProcessId(), &session)) return false;
    int n = snprintf(name, size, "%snanolang-vmd-%s-%lu-%s", prefix, sid,
                     (unsigned long)session, instance);
    return n > 0 && (size_t)n < size;
}

#endif
