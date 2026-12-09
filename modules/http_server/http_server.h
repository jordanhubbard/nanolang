#ifndef NANOLANG_HTTP_SERVER_H
#define NANOLANG_HTTP_SERVER_H

#include <stdint.h>

/* Opaque types for NanoLang FFI */
typedef void* nl_HttpServer;
typedef void* nl_HttpRequest;
typedef void* nl_HttpResponse;

/* I declare the same opaque-pointer and int64_t ABI my implementation exports. */
nl_HttpServer nl_http_server_create(int64_t port);
void nl_http_server_set_static(nl_HttpServer server, const char *dir);
int64_t nl_http_server_add_route(nl_HttpServer server, const char *method,
                                 const char *path, int64_t handler_id);
int64_t nl_http_server_start(nl_HttpServer server);
void nl_http_server_stop(nl_HttpServer server);
void nl_http_server_free(nl_HttpServer server);

const char *nl_http_request_method(nl_HttpRequest request);
const char *nl_http_request_path(nl_HttpRequest request);
const char *nl_http_request_query(nl_HttpRequest request);
const char *nl_http_request_body(nl_HttpRequest request);

void nl_http_response_status(nl_HttpResponse response, int64_t code, const char *message);
void nl_http_response_header(nl_HttpResponse response, const char *name, const char *value);
void nl_http_response_send_json(nl_HttpResponse response, const char *json);
void nl_http_response_send_html(nl_HttpResponse response, const char *html);
void nl_http_response_send_text(nl_HttpResponse response, const char *text);

#endif /* NANOLANG_HTTP_SERVER_H */

