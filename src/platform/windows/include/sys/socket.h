/* sys/socket.h for native Windows: Winsock sockets presented as CRT file
 * descriptors, so read(), write(), poll() and close() keep working on them.
 * socketpair() is a connected loopback TCP pair; AF_UNIX uses afunix.h.
 * Descriptor passing (SCM_RIGHTS) has no Windows equivalent and is refused. */
#ifndef NL_WIN_SYS_SOCKET_H
#define NL_WIN_SYS_SOCKET_H
/* winnt.h declares an enumerator TokenType; my compiler has a type of that
 * name. I rename Windows' copy while its headers are parsed. */
#define TokenType nl_win_winnt_TokenType
#include <winsock2.h>
#include <ws2tcpip.h>
#include <afunix.h>
#undef TokenType
#include <sys/types.h>
#ifdef __cplusplus
extern "C" {
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef MSG_DONTWAIT
#define MSG_DONTWAIT 0
#endif
#ifndef SOCK_CLOEXEC
#define SOCK_CLOEXEC 0x80000
#endif
#ifndef SOCK_NONBLOCK
#define SOCK_NONBLOCK 0x800
#endif
#ifndef SHUT_RD
#define SHUT_RD SD_RECEIVE
#define SHUT_WR SD_SEND
#define SHUT_RDWR SD_BOTH
#endif
#ifndef EAI_SYSTEM
#define EAI_SYSTEM (-11)
#endif
typedef unsigned short sa_family_t;
int nl_win_socket(int domain, int type, int protocol);
int nl_win_socketpair(int domain, int type, int protocol, int fds[2]);
int nl_win_bind(int fd, const struct sockaddr *addr, socklen_t len);
int nl_win_listen(int fd, int backlog);
int nl_win_accept(int fd, struct sockaddr *addr, socklen_t *len);
int nl_win_connect(int fd, const struct sockaddr *addr, socklen_t len);
ssize_t nl_win_send(int fd, const void *buf, size_t len, int flags);
ssize_t nl_win_recv(int fd, void *buf, size_t len, int flags);
int nl_win_setsockopt(int fd, int level, int name, const void *value, socklen_t len);
int nl_win_getsockopt(int fd, int level, int name, void *value, socklen_t *len);
int nl_win_shutdown(int fd, int how);
int nl_win_is_socket_fd(int fd);
#define socket(d, t, p) nl_win_socket((d), (t), (p))
#define socketpair(d, t, p, f) nl_win_socketpair((d), (t), (p), (f))
#define bind(f, a, l) nl_win_bind((f), (a), (l))
#define listen(f, b) nl_win_listen((f), (b))
#define accept(f, a, l) nl_win_accept((f), (a), (l))
#define connect(f, a, l) nl_win_connect((f), (a), (l))
#define send(f, b, l, fl) nl_win_send((f), (b), (l), (fl))
#define recv(f, b, l, fl) nl_win_recv((f), (b), (l), (fl))
#define setsockopt(f, lv, n, v, l) nl_win_setsockopt((f), (lv), (n), (v), (l))
#define getsockopt(f, lv, n, v, l) nl_win_getsockopt((f), (lv), (n), (v), (l))
#define shutdown(f, h) nl_win_shutdown((f), (h))
#ifdef __cplusplus
}
#endif
#endif
