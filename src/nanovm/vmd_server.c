/*
 * vmd_server.c - NanoVM Daemon Server Implementation
 *
 * Accepts connections on a Unix domain socket. Each client connection
 * spawns a thread that deserializes the .nvm blob, runs it through
 * vm_execute() with output redirected over the socket, and sends
 * the exit code back.
 *
 * Key insight: vm_call_function() already uses vm_out(vm) for TRAP_PRINT.
 * We create a custom FILE* (via funopen) that sends VMD_MSG_OUTPUT messages
 * over the socket, then set vm->output to that FILE*. The core execution
 * path is completely unchanged — validating the co-processor trap model.
 */

/* kill(), signal(), pthread_*, poll() need _GNU_SOURCE (provided by CFLAGS) */

#include "vmd_server.h"
#include "vmd_protocol.h"
#include "vm.h"
#include "vm_ffi.h"
#include "../nanoisa/nvm_format.h"
#include "../nanoisa/verifier.h"
#include "../../modules/nanoisa/nanoisa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <poll.h>
#include <pthread.h>
#ifdef _WIN32
#include "vmd_windows.h"
#else
#include <sys/socket.h>
#include <sys/un.h>
#endif
#include <sys/stat.h>
#include <fcntl.h>

/* ========================================================================
 * Globals
 * ======================================================================== */

#ifdef _WIN32
static volatile LONG g_shutdown = 0;
static BOOL WINAPI vmd_console_stop(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
    InterlockedExchange(&g_shutdown, 1);
    return TRUE;
}
static bool shutdown_requested(void) {
    return InterlockedCompareExchange(&g_shutdown, 0, 0) != 0;
}
#else
static volatile sig_atomic_t g_shutdown = 0;
#endif
static pthread_mutex_t g_client_count_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_active_clients = 0;

/* ========================================================================
 * Signal handling
 * ======================================================================== */

#ifndef _WIN32
static void signal_handler(int sig) {
    (void)sig;
    g_shutdown = 1;
}

static void setup_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    /* Ignore SIGPIPE — we handle write errors via return codes */
    sa.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &sa, NULL);
}
#endif

/* ========================================================================
 * Socket-backed FILE* for output streaming
 *
 * On macOS we use funopen(); on Linux we use fopencookie().
 * The write callback sends each chunk as a VMD_MSG_OUTPUT message.
 * ======================================================================== */

#ifdef _WIN32
/* I collect VM output in a private binary stream and send it before the exit
 * frame. The Windows CRT does not expose a FILE write callback. */
static FILE *socket_fopen(int fd) {
    (void)fd;
    return nl_win_tmpfile();
}

static bool send_windows_output(int fd, FILE *stream) {
    if (fflush(stream) || fseek(stream, 0, SEEK_SET)) return false;
    char buf[8192];
    size_t count;
    while ((count = fread(buf, 1, sizeof buf, stream)) > 0)
        if (!vmd_msg_send_output(fd, buf, (uint32_t)count)) return false;
    return !ferror(stream);
}
#else
typedef struct {
    int fd;
} SocketCookie;

#ifdef __APPLE__

static int socket_write(void *cookie, const char *buf, int len) {
    SocketCookie *sc = cookie;
    if (len > 0) {
        vmd_msg_send_output(sc->fd, buf, (uint32_t)len);
    }
    return len;
}

static int socket_close(void *cookie) {
    free(cookie);
    return 0;
}

static FILE *socket_fopen(int fd) {
    SocketCookie *sc = malloc(sizeof(SocketCookie));
    if (!sc) return NULL;
    sc->fd = fd;
    FILE *f = funopen(sc, NULL, socket_write, NULL, socket_close);
    if (!f) { free(sc); return NULL; }
    /* Line-buffered so each print statement flushes */
    setvbuf(f, NULL, _IOLBF, 0);
    return f;
}

#else /* Linux */

static ssize_t socket_write_cookie(void *cookie, const char *buf, size_t len) {
    SocketCookie *sc = cookie;
    if (len > 0) {
        vmd_msg_send_output(sc->fd, buf, (uint32_t)len);
    }
    return (ssize_t)len;
}

static int socket_close_cookie(void *cookie) {
    free(cookie);
    return 0;
}

static FILE *socket_fopen(int fd) {
    SocketCookie *sc = malloc(sizeof(SocketCookie));
    if (!sc) return NULL;
    sc->fd = fd;
    cookie_io_functions_t funcs = {
        .read  = NULL,
        .write = socket_write_cookie,
        .seek  = NULL,
        .close = socket_close_cookie,
    };
    FILE *f = fopencookie(sc, "w", funcs);
    if (!f) { free(sc); return NULL; }
    setvbuf(f, NULL, _IOLBF, 0);
    return f;
}

#endif
#endif

/* ========================================================================
 * Per-client execution (runs in its own thread)
 * ======================================================================== */

typedef struct {
    int client_fd;
    bool verbose;
} ClientCtx;

static void *client_thread(void *arg) {
    ClientCtx *ctx = arg;
    int fd = ctx->client_fd;
    bool verbose = ctx->verbose;
    free(ctx);

    /* Read one message from the client */
    VmdMsgHeader hdr;
    if (!vmd_msg_recv_header(fd, &hdr)) {
        if (verbose) fprintf(stderr, "[vmd] Client read error\n");
        goto done;
    }

    switch (hdr.msg_type) {
    case VMD_MSG_PING:
        vmd_msg_send_simple(fd, VMD_MSG_PONG);
        break;

    case VMD_MSG_SHUTDOWN:
        vmd_msg_send_simple(fd, VMD_MSG_PONG);
#ifdef _WIN32
        FlushFileBuffers((HANDLE)_get_osfhandle(fd));
        InterlockedExchange(&g_shutdown, 1);
#else
        g_shutdown = 1;
#endif
        break;

    case VMD_MSG_STATUS: {
        pthread_mutex_lock(&g_client_count_mutex);
        int n = g_active_clients;
        pthread_mutex_unlock(&g_client_count_mutex);
        char status[128];
        snprintf(status, sizeof(status), "active_clients=%d", n);
        vmd_msg_send(fd, VMD_MSG_STATUS_RSP, status, (uint32_t)strlen(status));
        break;
    }

    case VMD_MSG_LOAD_EXEC: {
        if (hdr.payload_len == 0 || hdr.payload_len > VMD_MAX_PAYLOAD) {
            vmd_msg_send_error(fd, "Invalid payload size");
            break;
        }

        /* Read .nvm blob */
        uint8_t *blob = malloc(hdr.payload_len);
        if (!blob) {
            vmd_msg_send_error(fd, "Out of memory");
            break;
        }

        if (!vmd_msg_recv_payload(fd, blob, hdr.payload_len)) {
            free(blob);
            vmd_msg_send_error(fd, "Payload read error");
            break;
        }

        NanoisaErr load_error;
        NvmModule *module = nanoisa_load_bytes(blob, hdr.payload_len,
                                                &load_error);
        free(blob);

        if (!module) {
            vmd_msg_send_error(fd, load_error.message);
            break;
        }

        /* Verify bytecode safety before execution. The daemon previously
         * skipped this (unlike the standalone path in main.c), so a client
         * could hand it a blob with an out-of-range function code_offset or
         * bad jump/call indices and reach OOB code fetches in vm_core_execute.
         * Verify here too so daemon and standalone share the same trust gate. */
        NvmVerifyResult vr = nvm_verify(module);
        if (!vr.ok) {
            nvm_module_free(module);
            vmd_msg_send_error(fd, vr.error_msg[0] ? vr.error_msg
                                                   : "Bytecode verification failed");
            break;
        }

        if (verbose) {
            fprintf(stderr, "[vmd] Executing program (%u bytes, %u functions)\n",
                    hdr.payload_len, module->function_count);
        }

        /* I allocate VM state only for execution, not on every client's
         * bounded pthread stack (including ping/status clients). */
        VmState *vm = malloc(sizeof(*vm));
        if (!vm) {
            vmd_msg_send_error(fd, "I cannot allocate daemon VM state.");
            nvm_module_free(module);
            break;
        }

        /* Create socket-backed FILE* for output streaming */
        FILE *sock_out = socket_fopen(fd);
        if (!sock_out) {
            vmd_msg_send_error(fd, "I cannot create the daemon output stream.");
            free(vm);
            nvm_module_free(module);
            break;
        }

        /* Initialize VM state */
        vm_init(vm, module);
        vm->output = sock_out;  /* Redirect output over socket */

        /* Enable co-process FFI isolation if module needs extern calls.
         * The cop is launched lazily on first TRAP_EXTERN_CALL, not here.
         * Each client thread gets its own cop (1:1 thread-to-cop mapping).
         * If the cop crashes, it's relaunched on the next FFI call. */
        if (module->header.flags & NVM_FLAG_NEEDS_EXTERN) {
            vm->isolate_ffi = true;
        }

        VmResult result = vm_execute(vm);

        int32_t exit_code = 0;
#ifdef _WIN32
        if (!send_windows_output(fd, sock_out)) {
            vmd_msg_send_error(fd, "I cannot send my daemon output.");
            exit_code = 1;
        }
#else
        fflush(sock_out);
#endif
        if (result != VM_OK) {
            exit_code = 1;
            /* Format error like standalone: "Runtime error: <type>\n  <detail>" */
            char errbuf[512];
            if (vm->error_msg[0]) {
                snprintf(errbuf, sizeof(errbuf), "Runtime error: %s\n  %s",
                         vm_error_string(result), vm->error_msg);
            } else {
                snprintf(errbuf, sizeof(errbuf), "Runtime error: %s",
                         vm_error_string(result));
            }
            vmd_msg_send_error(fd, errbuf);
        }

        vmd_msg_send_exit(fd, exit_code);

        if (vm->isolate_ffi) vm_ffi_cop_stop(vm);
        vm_destroy(vm);
        free(vm);
        if (sock_out) fclose(sock_out);
        nvm_module_free(module);
        break;
    }

    default:
        vmd_msg_send_error(fd, "Unknown message type");
        break;
    }

done:
#ifdef _WIN32
    FlushFileBuffers((HANDLE)_get_osfhandle(fd));
#endif
    close(fd);
    pthread_mutex_lock(&g_client_count_mutex);
    g_active_clients--;
    pthread_mutex_unlock(&g_client_count_mutex);
    return NULL;
}

/* I count the connection before creating its thread, so idle shutdown cannot
 * race a client that has been accepted but has not started executing. */
static void start_client(int fd, bool verbose) {
    ClientCtx *ctx = malloc(sizeof *ctx);
    if (ctx) {
        *ctx = (ClientCtx){fd, verbose};
        pthread_mutex_lock(&g_client_count_mutex);
        g_active_clients++;
        pthread_mutex_unlock(&g_client_count_mutex);
        pthread_t tid;
        if (!pthread_create(&tid, NULL, client_thread, ctx)) {
            pthread_detach(tid);
            return;
        }
        pthread_mutex_lock(&g_client_count_mutex);
        g_active_clients--;
        pthread_mutex_unlock(&g_client_count_mutex);
        free(ctx);
    }
    close(fd);
}

#ifdef _WIN32
static HANDLE new_listener(const char *name, SECURITY_ATTRIBUTES *security, bool first) {
    return CreateNamedPipeA(name, PIPE_ACCESS_DUPLEX |
        (first ? FILE_FLAG_FIRST_PIPE_INSTANCE : 0),
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_NOWAIT | PIPE_REJECT_REMOTE_CLIENTS,
        PIPE_UNLIMITED_INSTANCES, 65536, 65536, 0, security);
}

int vmd_server_run(const VmdServerConfig *cfg) {
    char name[256], mutex_name[256];
    char *sid = nl_win_user_sid(GetCurrentProcess());
    bool named = sid && vmd_windows_name(name, sizeof name, "\\\\.\\pipe\\", sid) &&
        vmd_windows_name(mutex_name, sizeof mutex_name, "Local\\", sid);
    PSECURITY_DESCRIPTOR acl = named ? nl_win_user_pipe_acl(sid) : NULL;
    if (sid) LocalFree(sid);
    if (!acl) {
        fprintf(stderr, "[vmd] I cannot create my local daemon endpoint.\n");
        return 1;
    }
    SECURITY_ATTRIBUTES security = {sizeof security, acl, FALSE};
    HANDLE mutex = CreateMutexA(&security, FALSE, mutex_name);
    DWORD lock = mutex ? WaitForSingleObject(mutex, 0) : WAIT_FAILED;
    int status = 1;
    if (lock != WAIT_OBJECT_0 && lock != WAIT_ABANDONED) goto done;
    HANDLE listener = new_listener(name, &security, true);
    if (listener == INVALID_HANDLE_VALUE) goto done;

    SetConsoleCtrlHandler(vmd_console_stop, TRUE);
    ULONGLONG idle = GetTickCount64();
    ULONGLONG timeout = cfg->idle_timeout_sec > 0
        ? (ULONGLONG)cfg->idle_timeout_sec * 1000 : 0;
    status = 0;
    while (!shutdown_requested()) {
        BOOL connected = ConnectNamedPipe(listener, NULL);
        DWORD error = connected ? ERROR_SUCCESS : GetLastError();
        if (connected || error == ERROR_PIPE_CONNECTED) {
            /* Keep one instance present while handing the old one to its client. */
            HANDLE client = listener;
            listener = new_listener(name, &security, false);
            DWORD mode = PIPE_WAIT;
            int fd = SetNamedPipeHandleState(client, &mode, NULL, NULL)
                ? _open_osfhandle((intptr_t)client, _O_BINARY | _O_NOINHERIT) : -1;
            if (fd >= 0) start_client(fd, cfg->verbose);
            else CloseHandle(client);
            idle = GetTickCount64();
            if (listener == INVALID_HANDLE_VALUE) { status = 1; break; }
            continue;
        }
        if (error == ERROR_NO_DATA) {
            DisconnectNamedPipe(listener);
        } else if (error != ERROR_PIPE_LISTENING) {
            status = 1;
            break;
        }

        pthread_mutex_lock(&g_client_count_mutex);
        bool active = g_active_clients != 0;
        pthread_mutex_unlock(&g_client_count_mutex);
        if (active) idle = GetTickCount64();
        if (timeout && GetTickCount64() - idle >= timeout) break;
        Sleep(10);
    }
    if (listener != INVALID_HANDLE_VALUE) CloseHandle(listener);
    SetConsoleCtrlHandler(vmd_console_stop, FALSE);
done:
    if (mutex) CloseHandle(mutex);
    LocalFree(acl);
    return status;
}
#else
/* ========================================================================
 * PID file management
 * ======================================================================== */

static bool write_pid_file(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return false;
    fprintf(f, "%d\n", (int)getpid());
    fclose(f);
    return true;
}

static void remove_pid_file(const char *path) {
    unlink(path);
}

/* Check if a daemon is already running. Returns its PID or 0. */
static pid_t check_pid_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int pid = 0;
    if (fscanf(f, "%d", &pid) != 1) {
        fclose(f);
        return 0;
    }
    fclose(f);
    if (pid > 0 && kill((pid_t)pid, 0) == 0) {
        return (pid_t)pid;
    }
    return 0;
}

/* ========================================================================
 * Main server loop
 * ======================================================================== */

int vmd_server_run(const VmdServerConfig *cfg) {
    char sock_path[256], pid_file[256];
    vmd_socket_path(sock_path, sizeof(sock_path));
    vmd_pid_path(pid_file, sizeof(pid_file));
    struct sockaddr_un addr;
    size_t socket_length = strlen(sock_path);
    if (!socket_length || socket_length >= sizeof(addr.sun_path)) {
        fprintf(stderr, "[vmd] I cannot represent this Unix socket path without truncation.\n");
        return 1;
    }

    /* Check for existing daemon */
    pid_t existing = check_pid_file(pid_file);
    if (existing) {
        fprintf(stderr, "[vmd] Daemon already running (pid %d)\n", (int)existing);
        return 1;
    }

    setup_signals();

    /* Create socket */
    int server_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (server_fd < 0) {
        perror("[vmd] socket");
        return 1;
    }

    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, socket_length + 1);

    /* Remove stale socket */
    unlink(sock_path);

    if (bind(server_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("[vmd] bind");
        close(server_fd);
        return 1;
    }

    /* Restrict socket to owner only */
    chmod(sock_path, 0700);

    if (listen(server_fd, 16) < 0) {
        perror("[vmd] listen");
        close(server_fd);
        unlink(sock_path);
        return 1;
    }

    /* Write PID file */
    if (!write_pid_file(pid_file)) {
        perror("[vmd] pid file");
        close(server_fd);
        unlink(sock_path);
        return 1;
    }

    if (cfg->foreground || cfg->verbose) {
        fprintf(stderr, "[vmd] Listening on %s (pid %d)\n", sock_path, (int)getpid());
    }

    /* Accept loop with poll() for idle timeout */
    int idle_timeout_ms = cfg->idle_timeout_sec > 0
                        ? cfg->idle_timeout_sec * 1000
                        : -1;  /* infinite */

    while (!g_shutdown) {
        struct pollfd pfd = { .fd = server_fd, .events = POLLIN };
        int nready = poll(&pfd, 1, idle_timeout_ms);

        if (nready < 0) {
            if (errno == EINTR) continue;
            perror("[vmd] poll");
            break;
        }

        if (nready == 0) {
            /* Idle timeout — check if any clients are still active */
            pthread_mutex_lock(&g_client_count_mutex);
            int active = g_active_clients;
            pthread_mutex_unlock(&g_client_count_mutex);

            if (active == 0) {
                if (cfg->verbose) {
                    fprintf(stderr, "[vmd] Idle timeout, shutting down\n");
                }
                break;
            }
            continue;
        }

        int client_fd = accept(server_fd, NULL, NULL);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            perror("[vmd] accept");
            continue;
        }

        start_client(client_fd, cfg->verbose);
    }

    /* Cleanup */
    close(server_fd);
    unlink(sock_path);
    remove_pid_file(pid_file);

    if (cfg->foreground || cfg->verbose) {
        fprintf(stderr, "[vmd] Shutdown complete\n");
    }

    return 0;
}
#endif
