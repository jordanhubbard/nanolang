/*
 * HTTP Server Implementation for NanoLang
 * Built on libuv for async I/O with simple HTTP/1.1 parsing
 * 
 * Features:
 * - Route-based request handling
 * - Static file serving
 * - JSON API support
 * - Middleware support
 * - Query parameters and path parameters
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <uv.h>
#include <ctype.h>
#include <limits.h>
#include "http_server.h"

#define MAX_ROUTES 256
#define MAX_HEADERS 64
#define MAX_BUFFER 65536
#define MAX_PATH 1024

/* HTTP Request structure */
typedef struct {
    char method[16];
    char path[MAX_PATH];
    char query[MAX_PATH];
    char version[16];
    char headers[MAX_HEADERS][256];
    int header_count;
    char* body;
    size_t body_length;
    int complete;
} http_request_t;

/* HTTP Response structure */
typedef struct {
    int status_code;
    char status_message[64];
    char headers[MAX_HEADERS][256];
    int header_count;
    char* body;
    size_t body_length;
} http_response_t;

/* Route handler callback type */
typedef void (*route_handler_t)(http_request_t* req, http_response_t* res);

/* Route definition */
typedef struct {
    char method[16];
    char path[MAX_PATH];
    route_handler_t handler;
} route_t;

typedef struct client_context client_t;

/* Server context */
typedef struct {
    uv_loop_t* loop;
    uv_tcp_t server;
    route_t routes[MAX_ROUTES];
    int route_count;
    char* static_dir;
    int port;
    char *execute_token;
    size_t references;
    int closing;
    int running;
    client_t *clients;
} http_server_t;

/* Client connection */
struct client_context {
    uv_tcp_t handle;
    http_server_t* server;
    http_request_t request;
    char read_buffer[MAX_BUFFER];
    size_t read_pos;
    client_t *previous, *next;
};

/* Global server instance (for FFI callbacks) */
static http_server_t* g_server = NULL;
static unsigned http_loop_depth;

static int run_http_loop(uv_loop_t *loop, uv_run_mode mode) {
    ++http_loop_depth;
    int result = uv_run(loop, mode);
    --http_loop_depth;
    return result;
}

static void release_server(http_server_t *server) {
    if (--server->references) return;
    free(server->static_dir);
    free(server->execute_token);
    if (g_server == server) g_server = NULL;
    free(server);
}

/* I snapshot explicit execution authority; missing or invalid configuration denies. */
static char *configured_execution_token(void) {
    const char *token = getenv("NANO_HTTP_EXECUTE_TOKEN");
    if (!token) return NULL;
    for (size_t i = 0; i < 64; ++i) {
        unsigned char c = (unsigned char)token[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
              (c >= 'A' && c <= 'F'))) return NULL;
    }
    if (token[64]) return NULL;
    char *copy = malloc(65);
    if (copy) memcpy(copy, token, 65);
    return copy;
}

/* ========================================================================
 * HTTP Response Helpers
 * ======================================================================== */

static void http_response_init(http_response_t* res) {
    res->status_code = 200;
    strcpy(res->status_message, "OK");
    res->header_count = 0;
    res->body = NULL;
    res->body_length = 0;
}

static void http_response_set_status(http_response_t* res, int code, const char* message) {
    res->status_code = code;
    snprintf(res->status_message, sizeof(res->status_message), "%s", message);
}

static void http_response_add_header(http_response_t* res, const char* name, const char* value) {
    if (res->header_count < MAX_HEADERS) {
        snprintf(res->headers[res->header_count], 256, "%s: %s", name, value);
        res->header_count++;
    }
}

static void http_response_set_body(http_response_t* res, const char* body) {
    if (res->body) free(res->body);
    res->body_length = strlen(body);
    res->body = malloc(res->body_length + 1);
    if (res->body) {
        memcpy(res->body, body, res->body_length);
        res->body[res->body_length] = '\0';
    } else res->body_length = 0;
}

static void http_response_json(http_response_t* res, const char* json) {
    http_response_add_header(res, "Content-Type", "application/json");
    http_response_set_body(res, json);
}

static void http_response_html(http_response_t* res, const char* html) {
    http_response_add_header(res, "Content-Type", "text/html; charset=utf-8");
    http_response_set_body(res, html);
}

static void http_response_text(http_response_t* res, const char* text) {
    http_response_add_header(res, "Content-Type", "text/plain; charset=utf-8");
    http_response_set_body(res, text);
}

static void http_response_free(http_response_t* res) {
    if (res->body) {
        free(res->body);
        res->body = NULL;
    }
}

/* ========================================================================
 * HTTP Request Parsing
 * ======================================================================== */

static void parse_query_string(const char* uri, char* path, char* query) {
    const char* q = strchr(uri, '?');
    if (q) {
        size_t path_len = q - uri;
        strncpy(path, uri, path_len);
        path[path_len] = '\0';
        strcpy(query, q + 1);
    } else {
        strcpy(path, uri);
        query[0] = '\0';
    }
}

static int parse_request_line(http_request_t* req, const char* line) {
    char uri[MAX_PATH];
    if (sscanf(line, "%15s %1023s %15s", req->method, uri, req->version) != 3) {
        return -1;
    }
    if (uri[0] != '/' && !(strcmp(req->method, "OPTIONS") == 0 && strcmp(uri, "*") == 0)) return -1;
    parse_query_string(uri, req->path, req->query);
    return 0;
}

/* I compare HTTP field names as ASCII, independently of the process locale. */
static const char *request_header_value(const char *line, const char *name) {
    size_t i;
    for (i = 0; name[i]; ++i) {
        unsigned char c = (unsigned char)line[i];
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c != (unsigned char)name[i]) return NULL;
    }
    if (line[i] != ':') return NULL;
    const char *value = line + i + 1;
    while (*value == ' ' || *value == '\t') ++value;
    return value;
}

static int parse_header_line(http_request_t* req, const char* line) {
    size_t length = strlen(line);
    const char *colon = strchr(line, ':');
    if (req->header_count >= MAX_HEADERS || length >= sizeof req->headers[0] ||
        !colon || colon == line) return -1;
    for (const char *p = line; p != colon; ++p) {
        unsigned char c = (unsigned char)*p;
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || strchr("!#$%&'*+-.^_\x60|~", c))) return -1;
    }
    for (const char *p = colon + 1; *p; ++p)
        if (((unsigned char)*p < 32 && *p != '\t') || (unsigned char)*p == 127) return -1;
    memcpy(req->headers[req->header_count++], line, length + 1);
    return 0;
}

static int parse_http_request(http_request_t* req, const char* data, size_t len) {
    if (!req || (!data && len) || len >= MAX_BUFFER) return -1;
    if (req->complete) return 0;
    if (!len) return 1;
    const char *line_start = data, *end = data + len;
    int first_line = 1;
    req->header_count = 0;
    for (;;) {
        const char *line_end = line_start;
        while ((size_t)(end - line_end) >= 2 &&
               !(line_end[0] == '\r' && line_end[1] == '\n')) ++line_end;
        if ((size_t)(end - line_end) < 2) {
            size_t pending = (size_t)(end - line_start);
            if (pending && end[-1] == '\r') --pending;
            if (pending >= (first_line ? MAX_PATH : sizeof req->headers[0]) ||
                memchr(line_start, '\0', pending) || memchr(line_start, '\r', pending) ||
                memchr(line_start, '\n', pending)) return -1;
            return 1;
        }
        size_t line_len = (size_t)(line_end - line_start);
        if (!line_len) {
            if (first_line) return -1;
            line_start = line_end + 2;
            break;
        }
        if (line_len >= MAX_PATH || memchr(line_start, '\0', line_len) ||
            memchr(line_start, '\r', line_len) || memchr(line_start, '\n', line_len)) return -1;
        char line[MAX_PATH];
        memcpy(line, line_start, line_len);
        line[line_len] = '\0';
        if (first_line) {
            if (parse_request_line(req, line) < 0) return -1;
            first_line = 0;
        } else if (parse_header_line(req, line) < 0) return -1;
        line_start = line_end + 2;
    }
    size_t body_length = 0;
    int have_length = 0;
    for (int i = 0; i < req->header_count; ++i) {
        const char *value = request_header_value(req->headers[i], "content-length");
        if (request_header_value(req->headers[i], "transfer-encoding")) return -1;
        if (!value) continue;
        if (have_length++ || *value < '0' || *value > '9') return -1;
        while (*value >= '0' && *value <= '9') {
            unsigned digit = (unsigned)(*value++ - '0');
            if (body_length > (MAX_BUFFER - 1u - digit) / 10u) return -1;
            body_length = body_length * 10 + digit;
        }
        while (*value == ' ' || *value == '\t') ++value;
        if (*value) return -1;
    }
    size_t available = (size_t)(end - line_start);
    if (available < body_length) return 1;
    if (available != body_length) return -1;
    if (body_length) {
        req->body = malloc(body_length + 1);
        if (!req->body) return -1;
        memcpy(req->body, line_start, body_length);
        req->body[body_length] = '\0';
    }
    req->body_length = body_length;
    req->complete = 1;
    return 0;
}

/* ========================================================================
 * Route Matching
 * ======================================================================== */

static route_t* find_route(http_server_t* server, const char* method, const char* path) {
    for (int i = 0; i < server->route_count; i++) {
        if (strcmp(server->routes[i].method, method) == 0 &&
            strcmp(server->routes[i].path, path) == 0) {
            return &server->routes[i];
        }
    }
    return NULL;
}

/* ========================================================================
 * Static File Serving
 * ======================================================================== */

static const char* get_mime_type(const char* path) {
    const char* ext = strrchr(path, '.');
    if (!ext) return "application/octet-stream";
    
    if (strcmp(ext, ".html") == 0) return "text/html";
    if (strcmp(ext, ".htm") == 0) return "text/html";
    if (strcmp(ext, ".css") == 0) return "text/css";
    if (strcmp(ext, ".js") == 0) return "application/javascript";
    if (strcmp(ext, ".json") == 0) return "application/json";
    if (strcmp(ext, ".png") == 0) return "image/png";
    if (strcmp(ext, ".jpg") == 0) return "image/jpeg";
    if (strcmp(ext, ".jpeg") == 0) return "image/jpeg";
    if (strcmp(ext, ".gif") == 0) return "image/gif";
    if (strcmp(ext, ".svg") == 0) return "image/svg+xml";
    if (strcmp(ext, ".ico") == 0) return "image/x-icon";
    if (strcmp(ext, ".txt") == 0) return "text/plain";
    if (strcmp(ext, ".xml") == 0) return "application/xml";
    if (strcmp(ext, ".pdf") == 0) return "application/pdf";
    
    return "application/octet-stream";
}

static void serve_static_file(http_server_t* server, http_request_t* req, http_response_t* res) {
    if (req->path[0] != '/') {
        http_response_set_status(res, 403, "Forbidden");
        http_response_text(res, "I require an origin-form static path.");
        return;
    }
    if (!server->static_dir) {
        http_response_set_status(res, 404, "Not Found");
        http_response_text(res, "404 Not Found");
        return;
    }

    /* Build file path */
    char filepath[MAX_PATH * 2], with_index[MAX_PATH + sizeof "index.html"];
    const char* req_path = req->path;
    if (strcmp(req->path, "/") == 0) {
        req_path = "/index.html";
    } else if (req->path[0] != '\0' && req->path[strlen(req->path) - 1] == '/') {
        int n = snprintf(with_index, sizeof with_index, "%sindex.html", req->path);
        if (n < 0 || (size_t)n >= sizeof with_index) goto read_failure;
        req_path = with_index;
    }
    int n = snprintf(filepath, sizeof filepath, "%s%s", server->static_dir, req_path);
    if (n < 0 || (size_t)n >= sizeof filepath) goto read_failure;
    
    /* Security: prevent directory traversal */
    if (strstr(filepath, "..") != NULL) {
        http_response_set_status(res, 403, "Forbidden");
        http_response_text(res, "403 Forbidden");
        return;
    }
    
    /* Try to open file */
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        http_response_set_status(res, 404, "Not Found");
        http_response_text(res, "404 Not Found");
        return;
    }
    
    /* Get file size */
    long size;
    if (fseek(f, 0, SEEK_END) || (size = ftell(f)) < 0 ||
        (uintmax_t)size >= SIZE_MAX || (uintmax_t)size > UINT_MAX || fseek(f, 0, SEEK_SET)) {
        fclose(f);
        goto read_failure;
    }
    
    /* Read file */
    char* content = malloc((size_t)size + 1);
    if (!content) {
        fclose(f);
        goto read_failure;
    }
    
    size_t received = fread(content, 1, (size_t)size, f);
    int failed = ferror(f);
    fclose(f);
    if (received != (size_t)size || failed) {
        free(content);
        goto read_failure;
    }
    content[received] = '\0';
    
    /* Set content type and body */
    http_response_add_header(res, "Content-Type", get_mime_type(filepath));
    res->body = content;
    res->body_length = received;
    return;
read_failure:
    http_response_set_status(res, 500, "Internal Server Error");
    http_response_text(res, "I cannot read this static file.");
}

/* ========================================================================
 * Code Execution API (for playground)
 * ======================================================================== */

#include <sys/wait.h>

#define EVAL_MAX_OUTPUT 65536

/* Helper to escape JSON strings */
static char* json_escape_eval(const char* input) {
    if (!input) return strdup("");
    
    size_t len = strlen(input);
    char* output = malloc(len * 2 + 1);  /* Worst case: every char escaped */
    if (!output) return strdup("");
    
    size_t j = 0;
    for (size_t i = 0; i < len; i++) {
        char c = input[i];
        switch (c) {
            case '"':  output[j++] = '\\'; output[j++] = '"'; break;
            case '\\': output[j++] = '\\'; output[j++] = '\\'; break;
            case '\n': output[j++] = '\\'; output[j++] = 'n'; break;
            case '\r': output[j++] = '\\'; output[j++] = 'r'; break;
            case '\t': output[j++] = '\\'; output[j++] = 't'; break;
            default:   output[j++] = c; break;
        }
    }
    output[j] = '\0';
    return output;
}

/* Execute code and return JSON result */
static char* execute_nanolang_code(const char* source) {
    char* result = malloc(EVAL_MAX_OUTPUT);
    if (!result) return strdup("{\"success\":false,\"error\":\"Memory allocation failed\"}");
    
    if (!source || strlen(source) == 0) {
        snprintf(result, EVAL_MAX_OUTPUT, "{\"success\":false,\"error\":\"No code provided\"}");
        return result;
    }

    /* Create temp file for source */
    char src_template[] = "/tmp/nano_eval_XXXXXX";
    int src_fd = mkstemp(src_template);
    if (src_fd < 0) {
        snprintf(result, EVAL_MAX_OUTPUT, "{\"success\":false,\"error\":\"Failed to create temp file\"}");
        return result;
    }

    FILE *src_file = fdopen(src_fd, "w");
    if (!src_file) {
        close(src_fd);
        unlink(src_template);
        snprintf(result, EVAL_MAX_OUTPUT, "{\"success\":false,\"error\":\"Failed to open temp file\"}");
        return result;
    }

    fputs(source, src_file);
    fclose(src_file);

    /* Create temp file for binary */
    char bin_template[] = "/tmp/nano_eval_bin_XXXXXX";
    int bin_fd = mkstemp(bin_template);
    if (bin_fd < 0) {
        unlink(src_template);
        snprintf(result, EVAL_MAX_OUTPUT, "{\"success\":false,\"error\":\"Failed to create binary temp file\"}");
        return result;
    }
    close(bin_fd);

    /* Compile with output capture */
    char compile_cmd[4096];
    char compile_output_file[] = "/tmp/nano_compile_out_XXXXXX";
    int compile_out_fd = mkstemp(compile_output_file);
    if (compile_out_fd < 0) {
        unlink(src_template);
        unlink(bin_template);
        snprintf(result, EVAL_MAX_OUTPUT, "{\"success\":false,\"error\":\"Failed to create output file\"}");
        return result;
    }
    close(compile_out_fd);

    snprintf(compile_cmd, sizeof(compile_cmd), 
             "NANO_MODULE_PATH=modules ./bin/nanoc %s -o %s >%s 2>&1", 
             src_template, bin_template, compile_output_file);
    
    int compile_status = system(compile_cmd);

    /* Read compile output */
    char compile_output[EVAL_MAX_OUTPUT / 2];
    memset(compile_output, 0, sizeof(compile_output));
    FILE* compile_out = fopen(compile_output_file, "r");
    if (compile_out) {
        size_t read_len = fread(compile_output, 1, sizeof(compile_output) - 1, compile_out);
        compile_output[read_len] = '\0';
        fclose(compile_out);
    }
    unlink(compile_output_file);

    if (compile_status != 0) {
        unlink(src_template);
        unlink(bin_template);
        char* escaped_output = json_escape_eval(compile_output);
        snprintf(result, EVAL_MAX_OUTPUT, 
                 "{\"success\":false,\"error\":\"Compilation failed\",\"output\":\"%s\"}", 
                 escaped_output);
        free(escaped_output);
        return result;
    }

    /* Run with output capture */
    char run_output_file[] = "/tmp/nano_run_out_XXXXXX";
    int run_out_fd = mkstemp(run_output_file);
    if (run_out_fd < 0) {
        unlink(src_template);
        unlink(bin_template);
        snprintf(result, EVAL_MAX_OUTPUT, "{\"success\":false,\"error\":\"Failed to create run output file\"}");
        return result;
    }
    close(run_out_fd);

    char run_cmd[4096];
    snprintf(run_cmd, sizeof(run_cmd), "%s >%s 2>&1", bin_template, run_output_file);
    int run_status = system(run_cmd);

    /* Read run output */
    char run_output[EVAL_MAX_OUTPUT / 2];
    memset(run_output, 0, sizeof(run_output));
    FILE* run_out = fopen(run_output_file, "r");
    if (run_out) {
        size_t read_len = fread(run_output, 1, sizeof(run_output) - 1, run_out);
        run_output[read_len] = '\0';
        fclose(run_out);
    }
    unlink(run_output_file);

    /* Cleanup */
    unlink(src_template);
    unlink(bin_template);

    /* Build result JSON */
    int success = WIFEXITED(run_status) && WEXITSTATUS(run_status) == 0;
    char* escaped_compile = json_escape_eval(compile_output);
    char* escaped_run = json_escape_eval(run_output);
    
    snprintf(result, EVAL_MAX_OUTPUT,
             "{\"success\":%s,\"compile_output\":\"%s\",\"output\":\"%s\",\"exit_code\":%d}",
             success ? "true" : "false",
             escaped_compile,
             escaped_run,
             WIFEXITED(run_status) ? WEXITSTATUS(run_status) : -1);
    
    free(escaped_compile);
    free(escaped_run);
    
    return result;
}

static int execution_authorized(const http_server_t *server, const http_request_t *req) {
    if (!server->execute_token || req->header_count < 0 || req->header_count > MAX_HEADERS) return 0;
    const char *credential = NULL;
    for (int i = 0; i < req->header_count; ++i) {
        const char *value = request_header_value(req->headers[i], "authorization");
        if (!value) continue;
        if (credential) return 0;
        credential = value;
    }
    if (!credential) return 0;
    const char scheme[] = "bearer ";
    for (size_t i = 0; i < sizeof scheme - 1; ++i) {
        unsigned char c = (unsigned char)credential[i];
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (c != (unsigned char)scheme[i]) return 0;
    }
    credential += sizeof scheme - 1;
    while (*credential == ' ') ++credential;
    const char *end = credential + strlen(credential);
    while (end != credential && (end[-1] == ' ' || end[-1] == '\t')) --end;
    if ((size_t)(end - credential) != 64) return 0;
    volatile unsigned char difference = 0;
    for (size_t i = 0; i < 64; ++i)
        difference |= (unsigned char)credential[i] ^ (unsigned char)server->execute_token[i];
    return difference == 0;
}

static void handle_execute_api(http_request_t* req, http_response_t* res) {
    /* Only accept POST requests */
    if (strcmp(req->method, "POST") != 0) {
        http_response_set_status(res, 405, "Method Not Allowed");
        http_response_json(res, "{\"success\":false,\"error\":\"Use POST method\"}");
        return;
    }
    
    /* Get code from request body */
    const char* code = req->body;
    if (!code || !req->body_length || memchr(code, '\0', req->body_length)) {
        http_response_set_status(res, 400, "Bad Request");
        http_response_json(res, "{\"success\":false,\"error\":\"No code in request body\"}");
        return;
    }
    
    /* Execute the code */
    char* result = execute_nanolang_code(code);
    
    /* Send response */
    http_response_json(res, result);
    
    free(result);
}

static void handle_options_cors(http_response_t* res) {
    http_response_set_status(res, 204, "No Content");
    http_response_add_header(res, "Access-Control-Allow-Origin", "*");
    http_response_add_header(res, "Access-Control-Allow-Methods", "POST, OPTIONS");
    http_response_add_header(res, "Access-Control-Allow-Headers", "Content-Type");
    http_response_add_header(res, "Access-Control-Max-Age", "86400");
}

/* ========================================================================
 * Request Handling
 * ======================================================================== */

static void handle_request(http_server_t* server, http_request_t* req, http_response_t* res) {
    if (!strcmp(req->path, "/api/execute")) {
        if (!execution_authorized(server, req)) {
            http_response_set_status(res, 403, "Forbidden");
            http_response_json(res, "{\"success\":false,\"error\":\"I require explicit execution authority.\"}");
            return;
        }
        handle_execute_api(req, res);
        return;
    }
    /* Handle CORS preflight */
    if (strcmp(req->method, "OPTIONS") == 0) {
        handle_options_cors(res);
        return;
    }
    
    /* Try to find matching route */
    route_t* route = find_route(server, req->method, req->path);
    
    if (route && route->handler) {
        /* Call route handler */
        route->handler(req, res);
    } else {
        /* Try static file serving */
        serve_static_file(server, req, res);
    }
}

static void on_close(uv_handle_t *handle);
#define HTTP_HEADER_BUFFER_SIZE (MAX_HEADERS * 258 + 256)
typedef struct {
    uv_write_t request;
    uv_stream_t *client;
    uv_buf_t buffers[2];
    char *body;
    char headers[HTTP_HEADER_BUFFER_SIZE];
} http_write_t;

static void on_write(uv_write_t *request, int status) {
    http_write_t *write = (http_write_t *)request;
    uv_stream_t *client = write->client;
    (void)status;
    free(write->body);
    free(write);
    if (client && !uv_is_closing((uv_handle_t *)client)) uv_close((uv_handle_t *)client, on_close);
}

/* I move response ownership to completion, including cancellation. */
static int send_response(uv_stream_t *client, http_response_t *res) {
    if (res->header_count < 0 || res->header_count > MAX_HEADERS || res->body_length > UINT_MAX) return 0;
    http_write_t *write = malloc(sizeof *write);
    if (!write) return 0;
    size_t pos = 0;
#define APPEND_RESPONSE(...) do { \
    int n = snprintf(write->headers + pos, sizeof write->headers - pos, __VA_ARGS__); \
    if (n < 0 || (size_t)n >= sizeof write->headers - pos) { free(write); return 0; } \
    pos += (size_t)n; \
} while (0)
    APPEND_RESPONSE("HTTP/1.1 %d %s\r\n", res->status_code, res->status_message);
    if (res->body) APPEND_RESPONSE("Content-Length: %zu\r\n", res->body_length);
    for (int i = 0; i < res->header_count; ++i) APPEND_RESPONSE("%s\r\n", res->headers[i]);
    APPEND_RESPONSE("Connection: close\r\n\r\n");
#undef APPEND_RESPONSE
    if (res->body_length > SIZE_MAX - pos) { free(write); return 0; }
    write->client = client;
    write->body = res->body;
    write->buffers[0] = uv_buf_init(write->headers, (unsigned)pos);
    write->buffers[1] = uv_buf_init(write->body, (unsigned)res->body_length);
    unsigned count = write->body && res->body_length ? 2 : 1;
    res->body = NULL;
    res->body_length = 0;
    int result = uv_write(&write->request, client, write->buffers, count, on_write);
    if (result < 0) {
        /* A rejected write has no completion callback. My caller closes. */
        write->client = NULL;
        on_write(&write->request, result);
        return 0;
    }
    return 1;
}

/* ========================================================================
 * UV Callbacks
 * ======================================================================== */

static void on_close(uv_handle_t* handle) {
    client_t* client = (client_t*)handle->data;
    http_server_t *server = client->server;
    if (client->previous) client->previous->next = client->next;
    else server->clients = client->next;
    if (client->next) client->next->previous = client->previous;
    free(client->request.body);
    free(client);
    release_server(server);
}

static void finish_response(uv_stream_t *stream, http_response_t *response) {
    uv_read_stop(stream);
    int queued = send_response(stream, response);
    http_response_free(response);
    if (!queued && !uv_is_closing((uv_handle_t *)stream)) uv_close((uv_handle_t *)stream, on_close);
}

static void on_read(uv_stream_t* stream, ssize_t nread, const uv_buf_t* buf) {
    client_t* client = (client_t*)stream->data;
    
    if (nread <= 0) {
        free(buf->base);
        if (nread < 0 && !uv_is_closing((uv_handle_t *)stream)) uv_close((uv_handle_t *)stream, on_close);
        return;
    }
    int result = -1;
    int too_large = client->read_pos >= MAX_BUFFER || (size_t)nread >= MAX_BUFFER - client->read_pos;
    if (!too_large) {
        memcpy(client->read_buffer + client->read_pos, buf->base, (size_t)nread);
        client->read_pos += (size_t)nread;
    }
    free(buf->base);
    if (!too_large) result = parse_http_request(&client->request, client->read_buffer, client->read_pos);
    if (result > 0) return;
    http_response_t response;
    http_response_init(&response);
    if (too_large || result < 0) {
        http_response_set_status(&response, too_large ? 413 : 400, too_large ? "Payload Too Large" : "Bad Request");
        http_response_text(&response, "I cannot accept this request.");
    } else handle_request(client->server, &client->request, &response);
    finish_response(stream, &response);
}

static void alloc_buffer(uv_handle_t* handle, size_t suggested_size, uv_buf_t* buf) {
    (void)handle;
    if (suggested_size > MAX_BUFFER) suggested_size = MAX_BUFFER;
    buf->base = malloc(suggested_size);
    buf->len = buf->base ? suggested_size : 0;
}

static void on_connection(uv_stream_t* server, int status) {
    if (status < 0) return;
    
    http_server_t* http_server = (http_server_t*)server->data;
    if (http_server->closing) return;
    
    client_t* client = calloc(1, sizeof(client_t));
    if (!client) return;
    if (uv_tcp_init(http_server->loop, &client->handle)) { free(client); return; }
    client->server = http_server;
    client->handle.data = client;
    client->next = http_server->clients;
    if (client->next) client->next->previous = client;
    http_server->clients = client;
    ++http_server->references;
    
    if (uv_accept(server, (uv_stream_t*)&client->handle) == 0) {
        if (uv_read_start((uv_stream_t*)&client->handle, alloc_buffer, on_read))
            uv_close((uv_handle_t*)&client->handle, on_close);
    } else {
        uv_close((uv_handle_t*)&client->handle, on_close);
    }
}

/* ========================================================================
 * Public API for NanoLang FFI
 * ======================================================================== */

/* Create new HTTP server */
void* nl_http_server_create(int64_t port) {
    http_server_t* server = calloc(1, sizeof(http_server_t));
    if (!server) return NULL;
    
    server->loop = uv_default_loop();
    server->execute_token = configured_execution_token();
    if (!server->loop || uv_tcp_init(server->loop, &server->server)) {
        free(server->execute_token); free(server); return NULL;
    }
    server->references = 1;
    server->port = (int)port;
    server->route_count = 0;
    server->static_dir = NULL;
    
    server->server.data = server;
    
    g_server = server;
    return server;
}

/* Set static file directory */
void nl_http_server_set_static(void* server_ptr, const char* dir) {
    http_server_t* server = (http_server_t*)server_ptr;
    if (server->static_dir) free(server->static_dir);
    server->static_dir = strdup(dir);
}

/* Add route (called from NanoLang - stores route for later lookup) */
int64_t nl_http_server_add_route(void* server_ptr, const char* method, const char* path, int64_t handler_id) {
    http_server_t* server = (http_server_t*)server_ptr;
    
    if (server->route_count >= MAX_ROUTES) return -1;
    
    route_t* route = &server->routes[server->route_count];
    strncpy(route->method, method, sizeof(route->method) - 1);
    strncpy(route->path, path, sizeof(route->path) - 1);
    route->handler = (route_handler_t)handler_id; /* Store handler ID for now */
    
    server->route_count++;
    return server->route_count - 1;
}

/* Start server */
int64_t nl_http_server_start(void* server_ptr) {
    http_server_t* server = (http_server_t*)server_ptr;
    if (server->closing || server->running || http_loop_depth) return UV_EBUSY;
    
    struct sockaddr_in addr;
    uv_ip4_addr("0.0.0.0", server->port, &addr);
    
    int result = uv_tcp_bind(&server->server, (const struct sockaddr*)&addr, 0);
    if (result != 0) return result;
    
    result = uv_listen((uv_stream_t*)&server->server, 128, on_connection);
    if (result != 0) return result;
    
    printf("HTTP server listening on http://0.0.0.0:%d\n", server->port);
    
    ++server->references;
    server->running = 1;
    int result_code = run_http_loop(server->loop, UV_RUN_DEFAULT);
    server->running = 0;
    while (server->closing && server->references > 1) run_http_loop(server->loop, UV_RUN_NOWAIT);
    release_server(server);
    return result_code;
}

/* Stop server */
void nl_http_server_stop(void* server_ptr) {
    http_server_t* server = (http_server_t*)server_ptr;
    uv_stop(server->loop);
}

static void on_server_close(uv_handle_t *handle) {
    release_server((http_server_t *)handle->data);
}

/* I close and drain my handles before releasing their shared server state. */
void nl_http_server_free(void* server_ptr) {
    http_server_t* server = (http_server_t*)server_ptr;
    if (!server || server->closing) return;
    server->closing = 1;
    ++server->references;
    uv_loop_t *loop = server->loop;
    for (client_t *client = server->clients, *next; client; client = next) {
        next = client->next;
        if (!uv_is_closing((uv_handle_t *)&client->handle)) uv_close((uv_handle_t *)&client->handle, on_close);
    }
    uv_close((uv_handle_t *)&server->server, on_server_close);
    if (!http_loop_depth)
        while (server->references > 1) run_http_loop(loop, UV_RUN_NOWAIT);
    release_server(server);
}

/* Helper: Get request method */
const char* nl_http_request_method(void* req_ptr) {
    http_request_t* req = (http_request_t*)req_ptr;
    return req->method;
}

/* Helper: Get request path */
const char* nl_http_request_path(void* req_ptr) {
    http_request_t* req = (http_request_t*)req_ptr;
    return req->path;
}

/* Helper: Get request query string */
const char* nl_http_request_query(void* req_ptr) {
    http_request_t* req = (http_request_t*)req_ptr;
    return req->query;
}

/* Helper: Get request body */
const char* nl_http_request_body(void* req_ptr) {
    http_request_t* req = (http_request_t*)req_ptr;
    return req->body ? req->body : "";
}

/* Helper: Set response status */
void nl_http_response_status(void* res_ptr, int64_t code, const char* message) {
    http_response_t* res = (http_response_t*)res_ptr;
    http_response_set_status(res, (int)code, message);
}

/* Helper: Set response header */
void nl_http_response_header(void* res_ptr, const char* name, const char* value) {
    http_response_t* res = (http_response_t*)res_ptr;
    http_response_add_header(res, name, value);
}

/* Helper: Send JSON response */
void nl_http_response_send_json(void* res_ptr, const char* json) {
    http_response_t* res = (http_response_t*)res_ptr;
    http_response_json(res, json);
}

/* Helper: Send HTML response */
void nl_http_response_send_html(void* res_ptr, const char* html) {
    http_response_t* res = (http_response_t*)res_ptr;
    http_response_html(res, html);
}

/* Helper: Send text response */
void nl_http_response_send_text(void* res_ptr, const char* text) {
    http_response_t* res = (http_response_t*)res_ptr;
    http_response_text(res, text);
}

