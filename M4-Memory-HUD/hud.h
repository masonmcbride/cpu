/* Single-producer CPU trace. Include in the .c/.cpp that owns the kernel.
   Call these functions from one thread. Use unique, whitespace-free names.
   A missing local viewer disables tracing without changing your computation. */
#ifndef M4_HUD_H
#define M4_HUD_H
#include <stdint.h>
#include <inttypes.h>
#include <time.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>

static int hud_fd = -1;
static uint64_t hud_epoch;
static uint64_t hud_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000 + t.tv_nsec/1000;
}
static void hud_close(void) {
    if (hud_fd >= 0) close(hud_fd);
    hud_fd = -1;
}
static void hud_send(const char *s, int n) {
    if (n < 1 || n >= 2048) {hud_close();return;}
    while (hud_fd>=0 && n>0) {
#ifdef MSG_NOSIGNAL
        ssize_t k=send(hud_fd,s,(size_t)n,MSG_NOSIGNAL);
#else
        ssize_t k=send(hud_fd,s,(size_t)n,0);
#endif
        if(k<=0) {hud_close();return;}
        s+=k; n-=(int)k;
    }
}
#define HUD_EMIT(...) do { if(hud_fd>=0) {char hud_buf_[2048]; \
    int hud_n_=snprintf(hud_buf_,sizeof(hud_buf_),__VA_ARGS__); \
    hud_send(hud_buf_,hud_n_);} } while (0)
static inline int hud_begin(const char *kernel) {
    hud_close();
    const char *home=getenv("HOME");
    char path[4096], token[65];int port;
    if(!home || snprintf(path,sizeof(path),"%s/.m4-hud/endpoint",home)>=(int)sizeof(path)) return 0;
    FILE *f=fopen(path,"r");
    if(!f) return 0;
    int n=fscanf(f,"%d %64s",&port,token);
    fclose(f);
    if(n!=2 || port<1 || port>65535) return 0;
    struct sockaddr_in addr;
    memset(&addr,0,sizeof(addr));
    addr.sin_family=AF_INET;
#ifdef __APPLE__
    addr.sin_len=sizeof(addr);
#endif
    addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    addr.sin_port=htons((uint16_t)port);
    hud_fd=socket(AF_INET,SOCK_STREAM,0);
    if(hud_fd<0) return 0;
#ifdef SO_NOSIGPIPE
    int one=1;
    if(setsockopt(hud_fd,SOL_SOCKET,SO_NOSIGPIPE,&one,sizeof(one))) {hud_close();return 0;}
#endif
    if(connect(hud_fd,(struct sockaddr*)&addr,sizeof(addr))) {hud_close();return 0;}
    int immediate=1;
    setsockopt(hud_fd,IPPROTO_TCP,TCP_NODELAY,&immediate,sizeof(immediate));
    HUD_EMIT("%s\n",token);
    char ok;
    if(hud_fd<0 || recv(hud_fd,&ok,1,0)!=1 || ok!='+'){hud_close();return 0;}
    hud_epoch=hud_now();
    HUD_EMIT("B 0 %s %ld\n",kernel,(long)getpid());
    return hud_fd>=0;
}
static inline void hud_matrix(const char *name, const void *p, size_t rows,
                              size_t cols, size_t ld, size_t bytes) {
    HUD_EMIT("M %" PRIu64 " %s 0x%" PRIxPTR " %zu %zu %zu %zu\n",
        hud_now()-hud_epoch,name,(uintptr_t)p,rows,cols,ld,bytes);
}
#define HUD_MATRIX(ptr,rows,cols,ld) hud_matrix(#ptr,(ptr),(rows),(cols),(ld),sizeof(*(ptr)))
typedef struct { const char *name,*op; size_t r,c,h,w; } hud_box;
static inline hud_box hud_rect(const char *name,const char *op,size_t r,size_t c,size_t h,size_t w) {
    hud_box b={name,op,r,c,h,w};return b;
}
#define HUD_TILE(ptr,op,r,c,h,w) hud_rect(#ptr,#op,(r),(c),(h),(w))
static inline void hud_step(const char *phase, const hud_box *a, size_t count) {
    if(hud_fd<0) return;
    char s[2048];
    int n=snprintf(s,sizeof(s),"T %" PRIu64 " %s",hud_now()-hud_epoch,phase);
    for(size_t i=0;i<count;i++) {
        if(n<0 || n>2045) {hud_close();return;}
        const hud_box b=a[i];
        int k=snprintf(s+n,sizeof(s)-(size_t)n," %s,%s,%zu,%zu,%zu,%zu",
                       b.name,b.op,b.r,b.c,b.h,b.w);
        if(k<0 || k>=2047-n) {hud_close();return;}
        n+=k;
    }
    if (n<0 || n>2045){hud_close();return;}
    s[n++]='\n'; hud_send(s,n);
}
#define HUD_STEP(phase,...) do { if(hud_fd>=0) { const hud_box hud_boxes_[]={__VA_ARGS__}; \
    hud_step((phase),hud_boxes_,sizeof(hud_boxes_)/sizeof(hud_box)); } } while(0)
#define HUD_RELEASE(ptr) HUD_EMIT("F %" PRIu64 " %s\n",hud_now()-hud_epoch,#ptr)
static inline void hud_end(void) {
    HUD_EMIT("E %" PRIu64 "\n",hud_now()-hud_epoch);hud_close();
}
#endif
