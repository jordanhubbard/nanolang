/* poll.h for native Windows: readiness over CRT descriptors backed by pipes,
 * files, consoles and (through Winsock) sockets. Pipes report POLLIN when
 * bytes are buffered and POLLHUP once the writer is gone; regular files are
 * always ready.
 *
 * Winsock owns the names struct pollfd and POLL*, with a SOCKET-typed fd. I
 * take its constants, then rename pollfd/poll so my callers get the POSIX
 * int-typed descriptor instead. Winsock must therefore come first. */
#ifndef NL_WIN_POLL_H
#define NL_WIN_POLL_H
#include <sys/socket.h>
#define pollfd nl_posix_pollfd
#define poll nl_posix_poll
struct nl_posix_pollfd { int fd; short events; short revents; };
typedef unsigned long nfds_t;
int nl_posix_poll(struct nl_posix_pollfd *fds, nfds_t nfds, int timeout);
#endif
