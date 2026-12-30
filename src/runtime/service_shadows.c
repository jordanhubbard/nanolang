#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE 1
#include "service_shadows.h"
#include "shadow_timeout.h"
#include "service_policy.h"
#include "../nanoisa/services_indirect_public.h"
#include "../nanoisa/file_indirect_public.h"
#include "../nanoisa/socket_indirect_public.h"
#include "../nanoisa/websocket_indirect_public.h"
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef _WIN32
#include <poll.h>
#endif

static bool record(FILE *log, const char *event, size_t index,
                   const NlServiceShadow *shadow) {
    if (fprintf(log, "%s %zu ", event, index) < 0) return false;
    const char *fields[] = {shadow->origin, shadow->name};
    for (unsigned i = 0; i < 2; ++i) {
        for (const unsigned char *p = (const unsigned char *)fields[i]; *p; ++p)
            if (fprintf(log, "%02x", *p) < 0) return false;
        if (fputc(i ? '\n' : ' ', log) == EOF) return false;
    }
    return fflush(log) == 0 && fsync(fileno(log)) == 0;
}

static bool elapsed(struct timespec start, unsigned seconds, bool *failed) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) { *failed = true; return true; }
    return now.tv_sec - start.tv_sec > seconds ||
        (now.tv_sec - start.tv_sec == seconds && now.tv_nsec >= start.tv_nsec);
}

static NlServiceShadowReport execute(const NlServiceShadow *suite, size_t count, unsigned catalog, bool files, bool tcp, const NvmWebSocketHostPolicy *websocket, FILE *log) {
    NlServiceShadowReport report = {NL_SERVICE_SHADOW_FAILED, 0};
    const NvmFileIndirectOptions options = {NVM_FILE_INDIRECT_RUNTIME_REVISION,
                                         NVM_FILE_INDIRECT_FUEL_MAX};
    for (size_t i = 0; i < count; ++i) {
        if (!record(log, "START", i, &suite[i])) return report;
        if(catalog==4) {
        NvmWebSocketHostGrant *grant=NULL;
        if(nvm_websocket_host_grant_create(websocket,&grant)!=NVM_WEBSOCKET_HOST_OK)return report;
        const NvmWebSocketIndirectOptions ws_options={1,NVM_WEBSOCKET_INDIRECT_FUEL_MAX};
        NvmWebSocketScalar scalar={0};
        NvmWebSocketIndirectExecutionReport result=nvm_websocket_execute_indirect_bytes(grant,suite[i].bytes,suite[i].size,&ws_options,&scalar);
        NvmWebSocketHostStatus revoked=nvm_websocket_host_grant_revoke(grant);
        NvmWebSocketHostStatus destroyed=nvm_websocket_host_grant_destroy(&grant);
        if(result.runtime.status!=NVM_WEBSOCKET_RUNTIME_OK || !result.runtime.acquired || result.runtime.cleanup.cleanup_failures ||
           revoked!=NVM_WEBSOCKET_HOST_OK || destroyed!=NVM_WEBSOCKET_HOST_OK || grant || scalar.value!=0)return report;
        } else if(catalog==3) {
        NlServicePolicy policy;
        if(!nl_service_policy_read(suite[i].bytes,suite[i].size,files,tcp,websocket && websocket->allow_connections,&policy) || policy.profile!=3 || !policy.allowed)return report;
        NvmServicesHostGrant *grant=NULL;
        if(nl_service_policy_grant(&policy,websocket,&grant)!=NVM_SERVICES_HOST_OK)return report;
        const NvmServicesIndirectOptions mixed_options={1,NVM_SERVICES_INDIRECT_FUEL_MAX};
        NvmServicesScalar scalar={0};
        NvmServicesIndirectExecutionReport result=nvm_services_execute_indirect_bytes(grant,suite[i].bytes,suite[i].size,&mixed_options,&scalar);
        NvmServicesHostStatus revoked=nvm_services_host_grant_revoke(grant);
        NvmServicesHostStatus destroyed=nvm_services_host_grant_destroy(&grant);
        if(result.runtime.status!=NVM_SERVICES_RUNTIME_OK || !result.runtime.acquired || result.runtime.cleanup.cleanup_failures ||
           revoked!=NVM_SERVICES_HOST_OK || destroyed!=NVM_SERVICES_HOST_OK || grant || scalar.value!=0)return report;
        } else if(catalog==2) {
        const NvmSocketIndirectOptions tcp_options={1,NVM_SOCKET_INDIRECT_FUEL_MAX};
        NvmSocketHostGrant *grant = NULL;
        if (nvm_socket_host_grant_create_tcp_connections(&grant) != NVM_SOCKET_HOST_OK)
            return report;
        NvmSocketScalar scalar = {0};
        NvmSocketIndirectExecutionReport result = nvm_socket_execute_indirect_bytes(
            grant, suite[i].bytes, suite[i].size, &tcp_options, &scalar);
        NvmSocketHostStatus revoked = nvm_socket_host_grant_revoke(grant);
        NvmSocketHostStatus destroyed = nvm_socket_host_grant_destroy(&grant);
        if (result.runtime.status != NVM_SOCKET_RUNTIME_OK || !result.runtime.acquired ||
            result.runtime.cleanup.cleanup_failures || revoked != NVM_SOCKET_HOST_OK ||
            destroyed != NVM_SOCKET_HOST_OK || grant || scalar.value != 0) return report;
        } else {
        NvmFileHostGrant *grant = NULL;
        if (nvm_file_host_grant_create_temporary_files(&grant) != NVM_FILE_HOST_OK)
            return report;
        NvmFileScalar scalar = {0};
        NvmFileIndirectExecutionReport result = nvm_file_execute_indirect_bytes(
            grant, suite[i].bytes, suite[i].size, &options, &scalar);
        NvmFileHostStatus revoked = nvm_file_host_grant_revoke(grant);
        NvmFileHostStatus destroyed = nvm_file_host_grant_destroy(&grant);
        if (result.runtime.status != NVM_FILE_RUNTIME_OK || !result.runtime.acquired ||
            result.runtime.cleanup.cleanup_failures || revoked != NVM_FILE_HOST_OK ||
            destroyed != NVM_FILE_HOST_OK || grant || scalar.value != 0) return report;
        }
        if (!record(log, "DONE", i, &suite[i])) return report;
        ++report.completed;
    }
    report.status = NL_SERVICE_SHADOW_OK;
    return report;
}

#ifdef _WIN32
/*
 * I pass the already lowered suite through an inherited temporary stream.
 * The worker uses those exact bytes, even if the source changes after lowering.
 * I recreate the selected host policy in the worker from values, not pointers.
 */
static const char worker_role[] = "service-shadows";
static const char worker_fds[] = "NL_SERVICE_SHADOW_FDS";
enum {FILE_GRANT = 1, TCP_GRANT = 2, WEBSOCKET_POLICY = 4, WS_CONNECT = 8, WS_LOOKUP = 16};

int nl_service_shadow_worker(void) {
    if (!nl_win_is_reexec_role(worker_role)) return -1;
    const char *spec = getenv(worker_fds);
    int fds[3], parsed = 0;
    if (!spec || sscanf(spec, "%d,%d,%d%n", &fds[0], &fds[1], &fds[2], &parsed) != 3 ||
        spec[parsed] || fds[0] < 3 || fds[1] < 3 || fds[2] < 3 ||
        fds[0] == fds[1] || fds[1] == fds[2] || fds[0] == fds[2]) return 1;
    if (nl_win_fork_reexec(worker_role, NULL, 0) != 0) return 1;
    _putenv_s(worker_fds, "");

    FILE *input = fdopen(fds[0], "rb");
    FILE *log = fdopen(fds[1], "ab");
    if (!input || !log || dup2(fds[1], STDOUT_FILENO) < 0 ||
        dup2(fds[1], STDERR_FILENO) < 0) return 1;

    size_t header[6];
    if (fread(header, sizeof header, 1, input) != 1 ||
        header[0] < 1 || header[0] > 4 || header[1] > 4096 ||
        header[2] > 31 || header[3] > UINT32_MAX || header[4] > UINT32_MAX ||
        header[5] >= 4096) return 1;
    const unsigned catalog = (unsigned)header[0];
    const size_t count = header[1], flags = header[2];
    char helper[4096];
    if (fread(helper, 1, header[5], input) != header[5]) return 1;
    helper[header[5]] = '\0';
    NvmWebSocketHostPolicy policy = {
        (uint32_t)header[3], (flags & WS_CONNECT) != 0, (flags & WS_LOOKUP) != 0,
        (uint32_t)header[4], header[5] ? helper : NULL
    };
    NlServiceShadow *suite = calloc(count ? count : 1, sizeof *suite);
    if (!suite) return 1;
    NlServiceShadowReport report = {NL_SERVICE_SHADOW_SYSTEM, 0};
    size_t i;
    for (i = 0; i < count; ++i) {
        size_t sizes[3];
        if (fread(sizes, sizeof sizes, 1, input) != 1 ||
            sizes[0] == 0 || sizes[1] == 0 || sizes[1] > 4096 ||
            sizes[2] == 0 || sizes[2] > 4096) break;
        uint8_t *bytes = malloc(sizes[0]);
        char *origin = calloc(sizes[1] + 1, 1);
        char *name = calloc(sizes[2] + 1, 1);
        suite[i] = (NlServiceShadow){bytes, sizes[0], origin, name};
        if (!bytes || !origin || !name ||
            fread(bytes, sizes[0], 1, input) != 1 ||
            fread(origin, sizes[1], 1, input) != 1 ||
            fread(name, sizes[2], 1, input) != 1) break;
    }
    if (i == count && fgetc(input) == EOF && !ferror(input))
        report = execute(suite, count, catalog, (flags & FILE_GRANT) != 0,
                         (flags & TCP_GRANT) != 0, (flags & WEBSOCKET_POLICY) ? &policy : NULL, log);
    for (size_t j = 0; j < count; ++j) {
        free((void *)suite[j].bytes);
        free((void *)suite[j].origin);
        free((void *)suite[j].name);
    }
    free(suite);
    fclose(input);
    if (fclose(log)) report.status = NL_SERVICE_SHADOW_SYSTEM;
    ssize_t sent = write(fds[2], &report, sizeof report);
    close(fds[2]);
    return sent == sizeof report ? 0 : 1;
}

static pid_t start_windows_worker(const NlServiceShadow *suite, size_t count,
                                  unsigned catalog, bool files, bool tcp,
                                  const NvmWebSocketHostPolicy *websocket, FILE *log, int completion) {
    const char *helper = websocket ? websocket->resolver_helper : NULL;
    size_t length = helper ? strnlen(helper, 4096) : 0;
    if (helper && (!length || length >= 4096)) { errno = EINVAL; return -1; }
    unsigned flags = (files ? FILE_GRANT : 0) | (tcp ? TCP_GRANT : 0);
    if (websocket) {
        flags |= WEBSOCKET_POLICY;
        if (websocket->allow_connections) flags |= WS_CONNECT;
        if (websocket->allow_lookup) flags |= WS_LOOKUP;
    }
    FILE *input = nl_win_tmpfile();
    if (!input) return -1;
    size_t header[] = {catalog, count, flags, websocket ? websocket->revision : 0,
                       websocket ? websocket->max_timeout_ms : 0, length};
    bool ready = fwrite(header, sizeof header, 1, input) == 1 &&
        (!length || fwrite(helper, 1, length, input) == length);
    for (size_t i = 0; ready && i < count; ++i) {
        size_t sizes[] = {suite[i].size, strlen(suite[i].origin), strlen(suite[i].name)};
        ready = fwrite(sizes, sizeof sizes, 1, input) == 1 &&
            fwrite(suite[i].bytes, sizes[0], 1, input) == 1 &&
            fwrite(suite[i].origin, sizes[1], 1, input) == 1 &&
            fwrite(suite[i].name, sizes[2], 1, input) == 1;
    }
    int fds[] = {fileno(input), fileno(log), completion};
    char spec[64];
    snprintf(spec, sizeof spec, "%d,%d,%d", fds[0], fds[1], fds[2]);
    pid_t child = -1;
    if (ready && fflush(input) == 0 && fseek(input, 0, SEEK_SET) == 0 &&
        _putenv_s(worker_fds, spec) == 0) {
        child = nl_win_fork_reexec_group(worker_role, fds, 3);
        _putenv_s(worker_fds, "");
    }
    int saved = errno;
    fclose(input);
    errno = saved;
    return child;
}
#endif

static NlServiceShadowReport run_shadows(const NlServiceShadow *suite, size_t count,
                                            unsigned catalog, bool files, bool tcp, const NvmWebSocketHostPolicy *websocket, const char *path) {
    NlServiceShadowReport report = {NL_SERVICE_SHADOW_INVALID, 0};
    if ((catalog!=1 && catalog!=2 && catalog!=3 && catalog!=4) || (!suite && count) || count > 4096 || !path || !*path) return report;
    for (size_t i = 0; i < count; ++i)
        if (!suite[i].bytes || !suite[i].size || !suite[i].origin || !suite[i].name ||
            !*suite[i].origin || !*suite[i].name ||
            strnlen(suite[i].origin, 4097) > 4096 || strnlen(suite[i].name, 4097) > 4096)
            return report;
    if(catalog==4) {
        if(!websocket && count){report.status=NL_SERVICE_SHADOW_DENIED;return report;}
    } else if(catalog==3) {
        for(size_t i=0;i<count;i++) {
            NlServicePolicy policy;
            if(!nl_service_policy_read(suite[i].bytes,suite[i].size,files,tcp,websocket && websocket->allow_connections,&policy) || policy.profile!=3)return report;
            if(!policy.allowed){report.status=NL_SERVICE_SHADOW_DENIED;return report;}
        }
    } else if (!(catalog==1?files:tcp) && count) { report.status = NL_SERVICE_SHADOW_DENIED; return report; }
    int seconds = nl_shadow_timeout_seconds(10);
    if (seconds < 0) return report;
    report.status = NL_SERVICE_SHADOW_SYSTEM;
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return report;
    FILE *log = fdopen(fd, "w");
    if (!log) { close(fd); return report; }
    for (size_t i = 0; i < count; ++i)
        if (!record(log, "SELECT", i, &suite[i])) { fclose(log); return report; }
    int channel[2];
    if (pipe(channel)) { fclose(log); return report; }
    if (fcntl(channel[0], F_SETFL, O_NONBLOCK) < 0 ||
        fcntl(channel[0], F_SETFD, FD_CLOEXEC) < 0 ||
        fcntl(channel[1], F_SETFD, FD_CLOEXEC) < 0) {
        close(channel[0]); close(channel[1]); fclose(log); return report;
    }
    struct timespec start;
    if (clock_gettime(CLOCK_MONOTONIC, &start)) {
        close(channel[0]); close(channel[1]); fclose(log); return report;
    }
    fflush(NULL);
#ifdef _WIN32
    pid_t child = start_windows_worker(suite, count, catalog, files, tcp, websocket, log, channel[1]);
    int fork_error = errno;
#else
    pid_t child = fork();
    int fork_error = errno;
    if (!child) {
        close(channel[0]);
        if (setpgid(0, 0)) {
            dprintf(fd,"I cannot establish my shadow process group: %s.\n",strerror(errno));_exit(1);
        }
        if (dup2(fd, STDOUT_FILENO) < 0 || dup2(fd, STDERR_FILENO) < 0) {
            dprintf(fd,"I cannot redirect my shadow log: %s.\n",strerror(errno));_exit(1);
        }
        NlServiceShadowReport result = execute(suite, count, catalog, files, tcp, websocket, log);
        if (fclose(log)) result.status = NL_SERVICE_SHADOW_SYSTEM;
        ssize_t sent;
        do { sent = write(channel[1], &result, sizeof result); } while (sent < 0 && errno == EINTR);
        close(channel[1]);
        _exit(sent == sizeof result ? 0 : 1);
    }
#endif
    close(channel[1]);
    bool close_failed = fclose(log) != 0;
    if (child < 0) { fprintf(stderr,"I cannot start my shadow child: %s.\n",strerror(fork_error));close(channel[0]);return report; }
    /* Both sides establish the group so termination also reaches descendants. */
    (void)setpgid(child, child);
    int status = 0;
    pid_t waited;
    bool clock_failed = false, timeout = false;
    struct timespec pause = {0, 10000000};
    for (;;) {
        waited = waitpid(child, &status, WNOHANG);
        if (waited == child || (waited < 0 && errno != EINTR)) break;
        if (waited < 0) waited = 0;
        if (elapsed(start, (unsigned)seconds, &clock_failed)) { timeout = true; break; }
        nanosleep(&pause, NULL);
    }
    /* I sample completion at reap and apply lateness only to a valid success. */
    bool reaped_late = waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
        elapsed(start, (unsigned)seconds, &clock_failed);
    /* I remove descendants on successful completion as well as failure. */
    bool kill_failed = kill(-child, SIGKILL) != 0 && errno != ESRCH;
    if (waited != child && waited >= 0) {
#ifdef _WIN32
        /* My job includes the worker. TerminateProcess can report access
         * denied once TerminateJobObject has terminated it. */
        if (kill_failed) (void)kill(child, SIGKILL);
#else
        if (kill(child, SIGKILL) && errno != ESRCH) kill_failed = true;
#endif
        struct timespec cleanup;
        if (clock_gettime(CLOCK_MONOTONIC, &cleanup)) clock_failed = true;
        else for (;;) {
            waited = waitpid(child, &status, WNOHANG);
            if (waited == child || (waited < 0 && errno != EINTR)) break;
            if (waited < 0) waited = 0;
            if (elapsed(cleanup, 1, &clock_failed)) break;
            nanosleep(&pause, NULL);
        }
    }
    NlServiceShadowReport received = {NL_SERVICE_SHADOW_SYSTEM, 0};
    ssize_t got = -1;
#ifdef _WIN32
    struct pollfd completion = {.fd = channel[0], .events = POLLIN};
    if (poll(&completion, 1, 0) == 1 && (completion.revents & POLLIN))
#endif
        do { got = read(channel[0], &received, sizeof received); } while (got < 0 && errno == EINTR);
    close(channel[0]);
    if (close_failed || kill_failed || clock_failed || waited != child) {
        fprintf(stderr,"I cannot finish shadow supervision (log %u, cleanup %u, clock %u, waited %ld, child %ld).\n",
            (unsigned)close_failed,(unsigned)kill_failed,(unsigned)clock_failed,(long)waited,(long)child);return report;
    }
    if (timeout) { report.status = NL_SERVICE_SHADOW_TIMEOUT; return report; }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || got != sizeof received) {
        fprintf(stderr,"I lost my shadow child report (exit %d, signal %d, bytes %ld).\n",
            WIFEXITED(status)?WEXITSTATUS(status):-1,WIFSIGNALED(status)?WTERMSIG(status):0,(long)got);return report;
    }
    if (received.status > NL_SERVICE_SHADOW_SYSTEM || received.completed > count ||
        (received.status == NL_SERVICE_SHADOW_OK && received.completed != count)) return report;
    if (reaped_late && received.status == NL_SERVICE_SHADOW_OK) {
        report.status = NL_SERVICE_SHADOW_TIMEOUT;
        return report;
    }
    return received;
}

NlServiceShadowReport nl_service_run_shadows(const NlServiceShadow *suite,size_t count,
    bool allowed,const char *path) {
    return nl_service_run_catalog_shadows(suite,count,1,allowed,path);
}

NlServiceShadowReport nl_service_run_catalog_shadows(const NlServiceShadow *suite,size_t count,
    unsigned catalog,bool allowed,const char *path) {
    if(catalog!=1 && catalog!=2)return (NlServiceShadowReport){NL_SERVICE_SHADOW_INVALID,0};
    return run_shadows(suite,count,catalog,catalog==1&&allowed,catalog==2&&allowed,NULL,path);
}
NlServiceShadowReport nl_service_run_mixed_shadows(const NlServiceShadow *suite,size_t count,
    bool files,bool tcp,const char *path) {
    return run_shadows(suite,count,3,files,tcp,NULL,path);
}

NlServiceShadowReport nl_service_run_websocket_shadows(const NlServiceShadow *suite,size_t count,
    const NvmWebSocketHostPolicy *policy,const char *path) {
    return run_shadows(suite,count,4,false,false,policy,path);
}

NlServiceShadowReport nl_service_run_mixed_config_shadows(const NlServiceShadow *suite,size_t count,
    bool files,bool tcp,const NvmWebSocketHostPolicy *policy,const char *path) {
    return run_shadows(suite,count,3,files,tcp,policy,path);
}
