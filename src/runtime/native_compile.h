#ifndef NL_RUNTIME_NATIVE_COMPILE_H
#define NL_RUNTIME_NATIVE_COMPILE_H
/* I keep native compiler supervision in one private header so my focused
 * regression can observe it directly. Only service_product.c includes it. */
#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* I bound external native compilation separately from the shadow deadline. */
static bool compile_native(const char *command) {
    struct timespec start,now,pause={0,10000000};
    if(clock_gettime(CLOCK_MONOTONIC,&start))return false;
#ifdef _WIN32
    pid_t child=nl_win_spawn_shell_group(command,-1,-1,1);
#else
    pid_t child=fork();
    if(child==0) {
        if(setpgid(0,0))_exit(1);
        execl("/bin/sh","sh","-c",command,(char *)NULL);_exit(1);
    }
#endif
    if(child<0)return false;
    (void)setpgid(child,child);
    int status=0;bool ok=false,reaped=false;
    for(;;) {
        pid_t done=waitpid(child,&status,WNOHANG);
        if(done==child) {
            reaped=true;
            /* A delayed polling wakeup must not admit a compiler that finished after my deadline. */
            ok=WIFEXITED(status)&&WEXITSTATUS(status)==0 &&
               !clock_gettime(CLOCK_MONOTONIC,&now) && now.tv_sec-start.tv_sec<120;
            break;
        }
        if(done<0 && errno!=EINTR)break;
        if(clock_gettime(CLOCK_MONOTONIC,&now) || now.tv_sec-start.tv_sec>=120)break;
        nanosleep(&pause,NULL);
    }
    bool terminated=kill(-child,SIGKILL)==0 || errno==ESRCH;
    /* I never signal or wait for a child I have already reaped. */
    if(!reaped) {
        (void)kill(child,SIGKILL);
        /* I never wait indefinitely for native compiler cleanup. */
        for(unsigned i=0;i<100;i++) {
            pid_t done=waitpid(child,&status,WNOHANG);
            if(done==child || (done<0 && errno==ECHILD))break;
            nanosleep(&pause,NULL);
        }
    }
    return ok && terminated;
}

#endif
