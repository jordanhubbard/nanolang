#ifndef NL_WINDOWS_LOCAL_PIPE_H
#define NL_WINDOWS_LOCAL_PIPE_H

#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <windows.h>
#include <sddl.h>

static inline char *nl_win_user_sid(HANDLE process) {
    HANDLE token;
    if (!OpenProcessToken(process, TOKEN_QUERY, &token)) return NULL;
    DWORD size = 0;
    GetTokenInformation(token, TokenUser, NULL, 0, &size);
    TOKEN_USER *user = size ? malloc(size) : NULL;
    char *sid = NULL;
    if (user && GetTokenInformation(token, TokenUser, user, size, &size))
        ConvertSidToStringSidA(user->User.Sid, &sid);
    free(user);
    CloseHandle(token);
    return sid;
}

static inline PSECURITY_DESCRIPTOR nl_win_user_pipe_acl(const char *sid) {
    char sddl[256];
    int length = snprintf(sddl, sizeof sddl, "D:P(A;;GA;;;%s)", sid);
    PSECURITY_DESCRIPTOR descriptor = NULL;
    if (length > 0 && (size_t)length < sizeof sddl)
        ConvertStringSecurityDescriptorToSecurityDescriptorA(sddl, SDDL_REVISION_1,
                                                            &descriptor, NULL);
    return descriptor;
}

#endif
