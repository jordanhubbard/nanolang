#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>
int delayed_finish(void) {
 signal(SIGALRM,SIG_IGN);
 fprintf(stderr,"REAP_CONTROL_READY %ld\n",(long)getpid());fflush(stderr);
 struct timespec t={1,200000000};while(nanosleep(&t,&t)<0){}
 return 42;
}
