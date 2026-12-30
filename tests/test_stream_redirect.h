#ifndef TEST_STREAM_REDIRECT_H
#define TEST_STREAM_REDIRECT_H

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static inline int test_check_stream_call(int result, const char *operation) {
    if (result < 0) {
        perror(operation);
        exit(EXIT_FAILURE);
    }
    return result;
}

static inline int test_redirect_stream(FILE *stream, int destination) {
    test_check_stream_call(fflush(stream), "I could not flush the stream");
    int fd = test_check_stream_call(fileno(stream), "I could not get the stream descriptor");
    int saved_fd = test_check_stream_call(dup(fd), "I could not save the stream descriptor");
    test_check_stream_call(dup2(destination, fd), "I could not redirect the stream");
    return saved_fd;
}

static inline void test_restore_stream(FILE *stream, int saved_fd) {
    test_check_stream_call(fflush(stream), "I could not flush the redirected stream");
    int fd = test_check_stream_call(fileno(stream), "I could not get the stream descriptor");
    test_check_stream_call(dup2(saved_fd, fd), "I could not restore the stream");
    test_check_stream_call(close(saved_fd), "I could not close the saved descriptor");
}

static inline int test_suppress_stream(FILE *stream) {
    int null_fd = test_check_stream_call(open("/dev/null", O_WRONLY), "I could not open /dev/null");
    int saved_fd = test_redirect_stream(stream, null_fd);
    test_check_stream_call(close(null_fd), "I could not close the /dev/null descriptor");
    return saved_fd;
}

#endif
