# HTTP Server Module

I serve HTTP using libuv, with bounded request parsing and explicit authority
for my optional code-execution endpoint.

## Features

- I retain response bytes until asynchronous writes complete or are cancelled.
- I serve static files with MIME types and checked seek/read results.
- I register routes by method and path and build JSON responses.
- I reject truncated paths and paths containing '..'. My static directory and
  its symlinks remain trusted operator configuration.
- I accept assembled requests below 65,536 bytes, request lines up to 1,023
  bytes, and at most 64 header lines of up to 255 bytes each.
- I require an unambiguous Content-Length for a request body. I refuse
  duplicate lengths, transfer encodings, and pipelined trailing bytes.

## Execution authority and lifetime

I disable /api/execute unless my operator supplies NANO_HTTP_EXECUTE_TOKEN as
exactly 64 hexadecimal characters before creating the server. I snapshot that
value at creation; changing the environment does not change a running server's
authority. Invalid configuration or a failed token allocation leaves execution
disabled. My operator must generate the value from 32 cryptographically random
bytes; I check its format, not its entropy.

I accept execution only for a single matching Authorization: Bearer TOKEN
credential and a POST with a nonempty, NUL-free body. I do not advertise
cross-origin access to this endpoint. My ordinary static/API server grants no
implicit code-execution authority.

I run admitted code with my process user's host privileges; I provide no
sandbox or TLS. My operator must use trusted local transport or a
TLS-terminating authenticated proxy when using the bearer credential.

I accept origin-form request targets and OPTIONS with an asterisk target.
I expect public server calls on the event-loop thread, outside callbacks from
a foreign uv_run. I use the default libuv loop; freeing outside my active loop
drives close callbacks and can run other ready callbacks on that loop.
Freeing a server closes
its listener and clients; pending writes retain their bytes until their
callbacks complete, including cancellation. I release server state after the
last owned handle closes.

## Installation

The module requires libuv to be installed:

```bash
# macOS
brew install libuv

# Ubuntu/Debian
sudo apt-get install libuv1-dev

# Fedora/RHEL
sudo dnf install libuv-devel
```

## Quick Start

### Static File Server

```nano
import "modules/http_server/http_server.nano" as Server

fn main() -> int {
    let server: Server.HttpServer = (Server.create 8080)
    (Server.set_static_dir server "./public")
    (println "Static file server running on http://localhost:8080")
    (Server.start server)
    return 0
}
```

### Simple REST API

```nano
import "modules/http_server/http_server.nano" as Server

fn main() -> int {
    let server: Server.HttpServer = (Server.create 8080)
    
    # Note: Route handlers are currently managed in C
    # Full NanoLang handler support coming soon
    
    (println "API server running on http://localhost:8080")
    (Server.start server)
    return 0
}
```

## API Reference

### Server Management

- `create(port: int) -> HttpServer` - Create server on port
- `set_static_dir(server, dir: string)` - Enable static file serving
- `start(server) -> int` - Start server (blocks)
- `stop(server)` - Stop server
- `free_server(server)` - Free resources

### Request Accessors

- `request_method(req) -> string` - Get HTTP method
- `request_path(req) -> string` - Get request path
- `request_query(req) -> string` - Get query string
- `request_body(req) -> string` - Get request body

### Response Builders

- `response_status(res, code: int, message: string)` - Set status
- `response_header(res, name: string, value: string)` - Add header
- `send_json(res, json: string)` - Send JSON response
- `send_html(res, html: string)` - Send HTML response
- `send_text(res, text: string)` - Send text response

### Convenience Functions

- `send_ok_json(res, json: string)` - Send 200 OK with JSON
- `send_error_json(res, code: int, message: string)` - Send error JSON
- `send_not_found(res)` - Send 404 response

## Supported MIME Types

The server automatically detects MIME types for:

- HTML: `.html`, `.htm`
- CSS: `.css`
- JavaScript: `.js`
- JSON: `.json`
- Images: `.png`, `.jpg`, `.jpeg`, `.gif`, `.svg`, `.ico`
- Documents: `.txt`, `.xml`, `.pdf`

## Security

- **Directory Traversal Protection**: Automatically blocks `..` in paths
- **Connection Limits**: Configurable connection backlog
- **Request Size Limits**: 64KB maximum request size

## Performance

- **Async I/O**: Non-blocking operations via libuv
- **Connection Pooling**: Efficient client connection management
- **Zero-Copy**: Minimal memory allocations

## Roadmap

- [ ] Full NanoLang route handler support (currently C-side only)
- [ ] Middleware system
- [ ] WebSocket support
- [ ] HTTPS/TLS support
- [ ] Request body parsing (JSON, form data)
- [ ] Cookie support
- [ ] Session management
- [ ] Compression (gzip, deflate)
- [ ] Rate limiting
- [ ] CORS support

## Examples

See `examples/network/http_hello_world.nano` and `examples/network/http_static_server.nano` for the current static-serving examples. I do not currently provide a REST routing example.

## License

MIT
