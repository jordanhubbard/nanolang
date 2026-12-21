#include "pty.h"

#ifdef _WIN32
#ifndef NTDDI_VERSION
#define NTDDI_VERSION NTDDI_WIN10_RS5
#endif

#include <limits.h>
#include <stdbool.h>
#include <sys/wait.h>
#include <windows.h>
#include "nl_posix_compat.h"

typedef struct WindowsPty {
    int64_t id;
    HPCON console;
    HANDLE input;
    HANDLE output;
    pid_t child;
    struct WindowsPty *next;
} WindowsPty;

static WindowsPty *sessions;
static int64_t next_id = 1;
static char read_buffer[4097];

static WindowsPty *find_pty(int64_t id) {
    for (WindowsPty *session = sessions; session; session = session->next) {
        if (session->id == id) return session;
    }
    return NULL;
}

static bool valid_size(int64_t rows, int64_t cols) {
    return rows > 0 && rows <= SHRT_MAX && cols > 0 && cols <= SHRT_MAX;
}

int64_t nl_pty_open(int64_t rows, int64_t cols) {
    if (!valid_size(rows, cols) || next_id == INT64_MAX) return -1;
    WindowsPty *session = calloc(1, sizeof(*session));
    if (!session) return -1;

    HANDLE child_input = NULL, child_output = NULL;
    HRESULT opened = E_FAIL;
    if (CreatePipe(&child_input, &session->input, NULL, 0) &&
        CreatePipe(&session->output, &child_output, NULL, 0)) {
        COORD size = {(SHORT)cols, (SHORT)rows};
        opened = CreatePseudoConsole(size, child_input, child_output, 0, &session->console);
    }
    if (child_input) CloseHandle(child_input);
    if (child_output) CloseHandle(child_output);
    if (FAILED(opened)) {
        if (session->input) CloseHandle(session->input);
        if (session->output) CloseHandle(session->output);
        free(session);
        return -1;
    }

    session->id = next_id++;
    session->next = sessions;
    sessions = session;
    return session->id;
}

static char **child_environment(const char *key, const char *value, char **entry) {
    if (!key || !*key) return NULL;
    const char *text = value ? value : "";
    size_t length = strlen(key);
    size_t entry_size = length + strlen(text) + 2;
    *entry = malloc(entry_size);
    if (!*entry) return NULL;
    snprintf(*entry, entry_size, "%s=%s", key, text);

    extern char **environ;
    size_t count = 0;
    while (environ && environ[count]) count++;
    char **env = calloc(count + 2, sizeof(*env));
    if (!env) return NULL;
    size_t used = 0;
    for (size_t i = 0; i < count; i++) {
        if (_strnicmp(environ[i], key, length) == 0 && environ[i][length] == '=') continue;
        env[used++] = environ[i];
    }
    env[used] = *entry;
    return env;
}

int64_t nl_pty_fork_exec(int64_t id, const char *program, const char *args,
                          const char *envkey, const char *envval) {
    WindowsPty *session = find_pty(id);
    if (!session || session->child || !program || !*program || (envkey && strchr(envkey, '='))) return -1;
    char *arguments = strdup(args ? args : "");
    if (!arguments) return -1;
    char *argv[128] = {(char *)program};
    size_t count = 1;
    /* I accept the same space-separated argument list as my POSIX PTY. */
    for (char *part = strtok(arguments, " "); part && count < 127; part = strtok(NULL, " ")) {
        argv[count++] = part;
    }

    char *entry = NULL;
    char **env = child_environment(envkey, envval, &entry);
    int result = ENOMEM;
    if (!envkey || !*envkey || env) {
        result = nl_win_spawn_pty(&session->child, program, argv, env, session->console);
    }
    free(env);
    free(entry);
    free(arguments);
    return result == 0 ? (int64_t)session->child : -1;
}

const char *nl_pty_read(int64_t id) {
    WindowsPty *session = find_pty(id);
    DWORD available = 0, count = 0;
    if (session && PeekNamedPipe(session->output, NULL, 0, NULL, &available, NULL) && available) {
        DWORD limit = sizeof(read_buffer) - 1;
        if (available > limit) available = limit;
        if (!ReadFile(session->output, read_buffer, available, &count, NULL)) count = 0;
    }
    read_buffer[count] = '\0';
    return read_buffer;
}

int64_t nl_pty_write(int64_t id, const char *data) {
    if (!data || !*data) return 0;
    WindowsPty *session = find_pty(id);
    size_t length = strlen(data);
    DWORD count = 0;
    if (!session || length > MAXDWORD || !WriteFile(session->input, data, (DWORD)length, &count, NULL)) return -1;
    return (int64_t)count;
}

void nl_pty_resize(int64_t id, int64_t pid, int64_t rows, int64_t cols) {
    (void)pid;
    WindowsPty *session = find_pty(id);
    if (session && valid_size(rows, cols)) {
        COORD size = {(SHORT)cols, (SHORT)rows};
        ResizePseudoConsole(session->console, size);
    }
}

void nl_pty_close(int64_t id) {
    WindowsPty **slot = &sessions;
    while (*slot && (*slot)->id != id) slot = &(*slot)->next;
    if (!*slot) return;
    WindowsPty *session = *slot;
    *slot = session->next;

    /* I close the reader before closing the console, so teardown cannot wait
     * for this caller to consume a final frame. */
    CloseHandle(session->input);
    CloseHandle(session->output);
    ClosePseudoConsole(session->console);
    if (session->child > 0 && waitpid(session->child, NULL, WNOHANG) == 0) {
        if (kill(session->child, SIGTERM) == 0) waitpid(session->child, NULL, 0);
    }
    free(session);
}

int64_t nl_pty_is_alive(int64_t pid) {
    if (pid <= 0 || pid > INT_MAX) return 0;
    pid_t result = waitpid((pid_t)pid, NULL, WNOHANG);
    return result == 0 || (result < 0 && errno == EINTR);
}
#endif
