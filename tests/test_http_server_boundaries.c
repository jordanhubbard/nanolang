/* I exercise real HTTP parsing, ownership and loopback I/O; submitted code is mocked. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <unistd.h>
#include <uv.h>
#include <arpa/inet.h>

static void *allocations[1024];
static size_t live_allocations;
static long fail_after = -1;
static int io_fault, system_calls, real_io, write_failure, close_after_write;
static uv_write_t *pending_write;
static uv_write_cb pending_callback;
static const uv_buf_t *pending_buffers;
static unsigned pending_count, write_completions;
static int last_write_status;
static void *wire_server;
static int (*real_write)(uv_write_t *, uv_stream_t *, const uv_buf_t[], unsigned, uv_write_cb) = uv_write;
static void *checked_malloc(size_t n) {
    if (!fail_after) return NULL;
    if (fail_after > 0) --fail_after;
    void *p = malloc(n);
    if (p) {
        assert(live_allocations < 1024);
        allocations[live_allocations++] = p;
        memset(p, 0xa5, n);
    }
    return p;
}
static void *checked_calloc(size_t count, size_t width) {
    if (count && width > SIZE_MAX / count) return NULL;
    void *p = checked_malloc(count * width);
    if (p) memset(p, 0, count * width);
    return p;
}
static void checked_free(void *p) {
    for (size_t i = 0; i < live_allocations; ++i)
        if (allocations[i] == p) { allocations[i] = allocations[--live_allocations]; break; }
    free(p);
}
static char *checked_strdup(const char *text) {
    size_t n = strlen(text) + 1;
    char *p = checked_malloc(n);
    if (p) memcpy(p, text, n);
    return p;
}
static int checked_seek(FILE *f, long offset, int origin) {
    if (io_fault == 1 || (io_fault == 5 && origin == SEEK_SET)) return -1;
    return fseek(f, offset, origin);
}
static long checked_tell(FILE *f) {
    if (io_fault == 2) return -1;
    if (io_fault == 6) return LONG_MAX;
    return ftell(f);
}
static size_t checked_read(void *p, size_t width, size_t count, FILE *f) {
    return fread(p, width, io_fault == 3 && count ? count - 1 : count, f);
}
static int checked_error(FILE *f) { return io_fault == 4 || ferror(f); }
static int checked_system(const char *command) {
    assert(command && *command);
    ++system_calls;
    return 0;
}
static int checked_write(uv_write_t *, uv_stream_t *, const uv_buf_t[], unsigned, uv_write_cb);
#define malloc checked_malloc
#define calloc checked_calloc
#define free checked_free
#define strdup checked_strdup
#define fseek checked_seek
#define ftell checked_tell
#define fread checked_read
#ifdef ferror
#undef ferror
#endif
#define ferror checked_error
#define system checked_system
#define uv_write checked_write
#include "../modules/http_server/http_server.c"
#undef malloc
#undef calloc
#undef free
#undef strdup
#undef fseek
#undef ftell
#undef fread
#undef ferror
#undef system
#undef uv_write

static void completed_write(uv_write_t *request, int status) {
    uv_write_cb callback = pending_callback;
    pending_callback = NULL;
    ++write_completions;
    last_write_status = status;
    callback(request, status);
}
static int checked_write(uv_write_t *request, uv_stream_t *stream, const uv_buf_t buffers[],
                         unsigned count, uv_write_cb callback) {
    if (write_failure) return UV_EPIPE;
    assert(callback && !pending_callback);
    pending_callback = callback;
    if (real_io) {
        if (close_after_write) {
            int bytes = 1024;
            assert(uv_send_buffer_size((uv_handle_t *)stream, &bytes) == 0);
        }
        int result = real_write(request, stream, buffers, count, completed_write);
        if (result < 0) pending_callback = NULL;
        if (!result && close_after_write) {
            void *server = wire_server;
            wire_server = NULL;
            nl_http_server_free(server);
        }
        return result;
    }
    pending_write = request;
    pending_buffers = buffers;
    pending_count = count;
    return 0;
}
static void clear_request(http_request_t *request) {
    checked_free(request->body);
    memset(request, 0, sizeof *request);
}
static void parser_controls(void) {
    const char request[] = "POST /api/execute HTTP/1.1\r\nHost: local\r\nContent-Length: 3\r\n\r\nabc";
    http_request_t parsed = {0};
    for (size_t i = 0; i < sizeof request - 1; ++i) {
        char *bytes = malloc(i ? i : 1);
        memcpy(bytes, request, i);
        assert(parse_http_request(&parsed, bytes, i) == 1);
        assert(!parsed.body && !parsed.complete && parsed.header_count <= 2);
        free(bytes);
    }
    char *complete = malloc(sizeof request - 1);
    memcpy(complete, request, sizeof request - 1);
    assert(parse_http_request(&parsed, complete, sizeof request - 1) == 0);
    assert(parsed.body_length == 3 && !strcmp(parsed.body, "abc"));
    free(complete);
    clear_request(&parsed);
    const char *bad[] = {
        "\r\n", "GET / HTTP/1.1\n\r\n", "GET _private.txt HTTP/1.1\r\n\r\n",
        "GET http://local/file HTTP/1.1\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 3\r\n\r\nabc",
        "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 999999999999999999999999\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 1x\r\n\r\n",
        "POST / HTTP/1.1\r\nContent-Length: 0\r\n\r\nextra",
        "GET / HTTP/1.1\r\n Authorization: value\r\n\r\n"
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; ++i) {
        assert(parse_http_request(&parsed, bad[i], strlen(bad[i])) == -1);
        clear_request(&parsed);
    }
    char text[4096];
    for (size_t length = 255; length <= 256; ++length) {
        size_t used = (size_t)snprintf(text, sizeof text, "GET / HTTP/1.1\r\nX:");
        assert(used < sizeof text);
        memset(text + used, 'a', length - 2); used += length - 2;
        memcpy(text + used, "\r\n\r\n", 4); used += 4;
        assert(parse_http_request(&parsed, text, used) == (length == 255 ? 0 : -1));
        clear_request(&parsed);
    }
    for (size_t length = 1023; length <= 2048; length += length == 1023 ? 1 : 1024) {
        memset(text, 'a', length);
        memcpy(text, "GET /", 5);
        memcpy(text + length - 9, " HTTP/1.1", 9);
        memcpy(text + length, "\r\n\r\n", 4);
        assert(parse_http_request(&parsed, text, length + 4) == (length == 1023 ? 0 : -1));
        clear_request(&parsed);
    }
    /* I refuse an unterminated request-line fragment once it reaches the bound. */
    memset(text, 'a', sizeof text);
    memcpy(text, "GET /", 5);
    assert(parse_http_request(&parsed, text, 1023) == 1);
    text[1023] = '\r';
    assert(parse_http_request(&parsed, text, 1024) == 1);
    assert(parse_http_request(&parsed, text, 1024 + 1) == -1);
    text[1023] = 'a';
    assert(parse_http_request(&parsed, text, 1024) == -1);
    clear_request(&parsed);
    for (int count = 64; count <= 65; ++count) {
        size_t used = (size_t)snprintf(text, sizeof text, "GET / HTTP/1.1\r\n");
        assert(used < sizeof text);
        for (int i = 0; i < count; ++i) {
            int printed = snprintf(text + used, sizeof text - used, "X: a\r\n");
            assert(printed > 0 && (size_t)printed < sizeof text - used);
            used += (size_t)printed;
        }
        memcpy(text + used, "\r\n", 2);
        assert(parse_http_request(&parsed, text, used + 2) == (count == 64 ? 0 : -1));
        clear_request(&parsed);
    }
    const char nul_header[] = "GET /\0 HTTP/1.1\r\n\r\n";
    assert(parse_http_request(&parsed, nul_header, sizeof nul_header - 1) == -1);
    clear_request(&parsed);
    const char spaced[] = "POST / HTTP/1.1\r\ncontent-length:\t3 \t\r\n\r\nabc";
    assert(parse_http_request(&parsed, spaced, sizeof spaced - 1) == 0);
    assert(parsed.body_length == 3); clear_request(&parsed);
    const char options[] = "OPTIONS * HTTP/1.1\r\n\r\n";
    assert(parse_http_request(&parsed, options, sizeof options - 1) == 0);
    assert(!strcmp(parsed.path, "*")); clear_request(&parsed);
    fail_after = 0;
    assert(parse_http_request(&parsed, request, sizeof request - 1) == -1 && !parsed.body);
    fail_after = -1;
    clear_request(&parsed);
    assert(!live_allocations);
}
static const char token[] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
static void authority_controls(void) {
    unsetenv("NANO_HTTP_EXECUTE_TOKEN");
    assert(!configured_execution_token());
    assert(setenv("NANO_HTTP_EXECUTE_TOKEN", "weak", 1) == 0);
    assert(!configured_execution_token());
    assert(setenv("NANO_HTTP_EXECUTE_TOKEN", token, 1) == 0);
    char *snapshot = configured_execution_token();
    assert(snapshot && snapshot != getenv("NANO_HTTP_EXECUTE_TOKEN"));
    assert(unsetenv("NANO_HTTP_EXECUTE_TOKEN") == 0 && !strcmp(snapshot, token));
    http_server_t server = {0};
    http_request_t request = {0};
    strcpy(request.method, "POST"); strcpy(request.path, "/api/execute");
    request.body = "fn main() -> int { return 0 }";
    request.body_length = strlen(request.body);
    snprintf(request.headers[0], sizeof request.headers[0], "Authorization: Bearer %s", token);
    request.header_count = 1;
    http_response_t response;
    http_response_init(&response); handle_request(&server, &request, &response);
    assert(response.status_code == 403 && !system_calls);
    http_response_free(&response);
    server.execute_token = snapshot;
    for (int fault = 0; fault < 4; ++fault) {
        request.header_count = fault == 0 ? 0 : fault == 3 ? 2 : 1;
        snprintf(request.headers[0], sizeof request.headers[0], "Authorization: Bearer %s", token);
        if (fault == 1) request.headers[0][22] = 'x';
        if (fault == 2) request.headers[0][strlen(request.headers[0]) - 1] = 'x';
        strcpy(request.headers[1], request.headers[0]);
        http_response_init(&response); handle_request(&server, &request, &response);
        assert(response.status_code == 403 && !system_calls);
        http_response_free(&response);
    }
    request.header_count = 1;
    snprintf(request.headers[0], sizeof request.headers[0], "aUtHoRiZaTiOn:\t bEaReR %s \t", token);
    http_response_init(&response); handle_request(&server, &request, &response);
    assert(response.status_code == 200 && system_calls == 2);
    for (int i = 0; i < response.header_count; ++i)
        assert(!strstr(response.headers[i], "Access-Control-Allow-Origin"));
    http_response_free(&response);
    const char *methods[] = {"GET", "OPTIONS"};
    for (size_t i = 0; i < sizeof methods / sizeof *methods; ++i) {
        strcpy(request.method, methods[i]);
        http_response_init(&response); handle_request(&server, &request, &response);
        assert(response.status_code == 405 && system_calls == 2);
        http_response_free(&response);
    }
    strcpy(request.method, "POST");
    request.body = "a\0b"; request.body_length = 3;
    http_response_init(&response); handle_request(&server, &request, &response);
    assert(response.status_code == 400 && system_calls == 2);
    http_response_free(&response);
    checked_free(snapshot);
    fail_after = 0;
    assert(setenv("NANO_HTTP_EXECUTE_TOKEN", token, 1) == 0);
    assert(!configured_execution_token());
    fail_after = -1;
    unsetenv("NANO_HTTP_EXECUTE_TOKEN");
    assert(!live_allocations);
}
static void write_controls(void) {
    for (int status = 0; status < 2; ++status) {
        http_response_t response; http_response_init(&response);
        http_response_text(&response, "I retain my body through completion.");
        assert(send_response(NULL, &response));
        http_response_free(&response);
        assert(pending_count == 2 && pending_callback);
        assert(strstr(pending_buffers[0].base, "HTTP/1.1 200 OK\r\n"));
        assert(!memcmp(pending_buffers[1].base, "I retain my body", 16));
        completed_write(pending_write, status ? UV_ECANCELED : 0);
        assert(!live_allocations);
    }
    http_response_t response; http_response_init(&response);
    http_response_text(&response, "I keep caller ownership if allocation fails.");
    fail_after = 0; assert(!send_response(NULL, &response) && response.body); fail_after = -1;
    http_response_free(&response);
    http_response_init(&response); http_response_text(&response, "I reclaim a rejected write.");
    write_failure = 1; assert(!send_response(NULL, &response)); write_failure = 0;
    http_response_free(&response); assert(!live_allocations && !pending_callback);
    http_response_init(&response); http_response_text(&response, "");
    assert(send_response(NULL, &response) && pending_count == 1);
    completed_write(pending_write, 0);
    http_response_free(&response); assert(!live_allocations);
}
static void file_controls(const char *directory) {
    http_server_t server = {0}; server.static_dir = (char *)directory;
    http_request_t request = {0}; strcpy(request.path, "/asset.txt");
    for (io_fault = 0; io_fault <= 6; ++io_fault) {
        http_response_t response; http_response_init(&response);
        serve_static_file(&server, &request, &response);
        assert(response.status_code == (io_fault ? 500 : 200));
        if (!io_fault) assert(response.body_length == 131072 && response.body[17] == (char)(17 * 17));
        http_response_free(&response);
        assert(!live_allocations);
    }
    io_fault = 0;
    strcpy(request.path, "_private.txt");
    http_response_t response; http_response_init(&response);
    serve_static_file(&server, &request, &response);
    assert(response.status_code == 403);
    http_response_free(&response); assert(!live_allocations);
}

typedef struct {
    uv_tcp_t peer;
    uv_connect_t connection;
    uv_write_t request;
    uv_buf_t request_buffer;
    char input[512];
    char output[140000];
    size_t received;
} wire_context;
static void wire_allocate(uv_handle_t *handle, size_t size, uv_buf_t *buffer) {
    (void)handle;
    buffer->base = malloc(size); assert(buffer->base); buffer->len = size;
}
static void wire_read(uv_stream_t *stream, ssize_t size, const uv_buf_t *buffer) {
    wire_context *context = stream->data;
    if (size > 0) {
        assert((size_t)size < sizeof context->output - context->received);
        memcpy(context->output + context->received, buffer->base, (size_t)size);
        context->received += (size_t)size;
    }
    free(buffer->base);
    if (size < 0) {
        assert(size == UV_EOF || size == UV_ECONNRESET);
        uv_close((uv_handle_t *)stream, NULL);
        if (wire_server) { void *server = wire_server; wire_server = NULL; nl_http_server_free(server); }
    }
}
static void wire_written(uv_write_t *request, int status) { (void)request; assert(!status); }
static void wire_connected(uv_connect_t *connection, int status) {
    assert(!status);
    wire_context *context = connection->data;
    context->request_buffer = uv_buf_init(context->input, (unsigned)strlen(context->input));
    assert(uv_read_start((uv_stream_t *)&context->peer, wire_allocate, wire_read) == 0);
    assert(real_write(&context->request, (uv_stream_t *)&context->peer,
                      &context->request_buffer, 1, wire_written) == 0);
}
static void count_handles(uv_handle_t *handle, void *data) { (void)handle; ++*(unsigned *)data; }
static void wire_control(const char *directory, int mode) {
    wire_context context = {0};
    http_server_t *server = nl_http_server_create(0); assert(server);
    wire_server = server;
    nl_http_server_set_static(server, directory);
    uv_loop_t *loop = server->loop;
    struct sockaddr_in address; assert(uv_ip4_addr("127.0.0.1", 0, &address) == 0);
    assert(uv_tcp_bind(&server->server, (const struct sockaddr *)&address, 0) == 0);
    assert(uv_listen((uv_stream_t *)&server->server, 8, on_connection) == 0);
    int size = sizeof address;
    assert(uv_tcp_getsockname(&server->server, (struct sockaddr *)&address, &size) == 0);
    assert(ntohl(address.sin_addr.s_addr) == 0x7f000001);
    assert(uv_tcp_init_ex(loop, &context.peer, AF_INET) == 0);
    context.peer.data = &context; context.connection.data = &context;
    if (mode == 2) {
        int bytes = 1024; assert(uv_recv_buffer_size((uv_handle_t *)&context.peer, &bytes) == 0);
    }
    strcpy(context.input, mode == 1 ?
        "POST /api/execute HTTP/1.1\r\nContent-Length: 3\r\n\r\nabc" :
        "GET /asset.txt HTTP/1.1\r\nHost: local\r\n\r\n");
    real_io = 1; close_after_write = mode == 2;
    unsigned before = write_completions;
    assert(uv_tcp_connect(&context.connection, &context.peer, (const struct sockaddr *)&address, wire_connected) == 0);
    assert(run_http_loop(loop, UV_RUN_DEFAULT) == 0);
    real_io = close_after_write = 0;
    assert(write_completions == before + 1 && !pending_callback && !wire_server);
    if (mode != 2) {
        context.output[context.received] = '\0';
        assert(!strncmp(context.output, mode ? "HTTP/1.1 403" : "HTTP/1.1 200", 12));
        char *body = strstr(context.output, "\r\n\r\n"); assert(body); body += 4;
        if (!mode) {
            assert(context.received - (size_t)(body - context.output) == 131072);
            for (size_t i = 0; i < 131072; ++i) assert((unsigned char)body[i] == (unsigned char)(i * 17));
        }
    } else printf("I release a live write on server close (status=%d).\n", last_write_status);
    unsigned handles = 0; uv_walk(loop, count_handles, &handles);
    assert(!handles && !live_allocations && !g_server);
}
int main(void) {
    alarm(20);
    parser_controls(); authority_controls(); write_controls();
    const char *tmp = getenv("TMPDIR"); if (!tmp) tmp = "/tmp";
    char directory[4096]; assert(snprintf(directory, sizeof directory, "%s/http-boundaries-XXXXXX", tmp) < (int)sizeof directory);
    assert(mkdtemp(directory));
    char filename[4096]; assert(snprintf(filename, sizeof filename, "%s/asset.txt", directory) < (int)sizeof filename);
    FILE *file = fopen(filename, "wb"); assert(file);
    for (size_t i = 0; i < 131072; ++i) assert(fputc((unsigned char)(i * 17), file) != EOF);
    assert(fclose(file) == 0);
    char outside[4096]; assert(snprintf(outside, sizeof outside, "%s_private.txt", directory) < (int)sizeof outside);
    file = fopen(outside, "wb"); assert(file);
    assert(fputs("I stay outside the configured directory.", file) >= 0 && fclose(file) == 0);
    file_controls(directory);
    for (int i = 0; i < 3; ++i) wire_control(directory, i);
    for (int i = 0; i < 4; ++i) {
        void *server = nl_http_server_create(0); assert(server);
        if (!i) nl_http_server_stop(server);
        nl_http_server_free(server); assert(!live_allocations && !g_server);
    }
    assert(unlink(filename) == 0 && unlink(outside) == 0 && rmdir(directory) == 0);
    assert(!live_allocations);
    puts("I preserve parser bounds/fragments, execution authority, file errors and actual asynchronous loopback lifetimes.");
    return 0;
}
