/* Resident-page sampling for the transformer process's own anonymous mappings.
   mincore returns VM status, without reading matrix data or faulting it in. */
#ifndef HUD_PAGES_H
#define HUD_PAGES_H
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <poll.h>
#include <errno.h>
#include "traffic.h"

typedef struct {
    const char *name;
    void *ptr;
    size_t length, pages;
    char *previous;
} Mapping;
static Mapping maps[8];
static int mapped;
static size_t page_size;
static uint64_t next_scan;

static void pages_begin(void){
    page_size=(size_t)getpagesize();
    uint64_t ram=0;
    size_t size=sizeof ram;
    if(sysctlbyname("hw.memsize",&ram,&size,NULL,0))ram=0;
    HUD_EMIT("G %" PRIu64 " %zu %" PRIu64 "\n",hud_now()-hud_epoch,page_size,ram);
}
static float *matrix(const char *name,int rows,int cols){
    size_t length=(size_t)rows*cols*sizeof(float),pages=(length+page_size-1)/page_size;
    void *p=mmap(NULL,length,PROT_READ|PROT_WRITE,MAP_ANON|MAP_PRIVATE,-1,0);
    char *previous=calloc((pages+3)/4+1,1);
    if(p==MAP_FAILED||!previous||mapped==8){perror("matrix mapping");exit(2);}
    maps[mapped++]=(Mapping){name,p,length,pages,previous};
    hud_matrix(name,p,rows,cols,cols,sizeof(float));
    return p;
}

static void pages_scan(int force){
    if(hud_fd<0)return;
    uint64_t now=hud_now();
    if(!force&&now<next_scan)return;
    traffic_sample(0);
    /* Largest supported matrix is 256 MiB. Use one bit per page, in
       increasing address order from the low bit of each hex digit. */
    char state[65536],bits[16385];
    for(int i=0;i<mapped;i++){
        Mapping *m=&maps[i];
        uint64_t start=hud_now()-hud_epoch;
        if(m->pages>sizeof state||mincore(m->ptr,m->length,state)){
            m->previous[0]=0;
            HUD_EMIT("P %" PRIu64 " %s %" PRIu64 " ?\n",hud_now()-hud_epoch,m->name,start);
            continue;
        }
        uint64_t end=hud_now()-hud_epoch;
        size_t n=(m->pages+3)/4;
        for(size_t k=0;k<n;k++){
            unsigned v=0;
            for(size_t j=0;j<4&&4*k+j<m->pages;j++)
                if(state[4*k+j]&MINCORE_INCORE)v|=1u<<j;
            bits[k]="0123456789abcdef"[v];
        }
        bits[n]=0;
        HUD_EMIT("P %" PRIu64 " %s %" PRIu64 " ",end,m->name,start);
        if(!strcmp(bits,m->previous)){
            hud_send("=\n",2);
        }else{
            memcpy(m->previous,bits,n+1);
            bits[n]='\n';
            for(size_t x=0;x<n+1;x+=1800)hud_send(bits+x,(int)(n+1-x>1800?1800:n+1-x));
        }
    }
    next_scan=hud_now()+25000;
}

/* The controller can request a clean release over the same local socket.
   Disconnect, expiry, and a closed viewer's collector all end the hold. */
static void pages_hold(void){
    if(hud_fd<0)return;
    uint64_t deadline=hud_now()+300000000;
    while(hud_fd>=0&&hud_now()<deadline){
        HUD_EMIT("H %" PRIu64 " inspect\n",hud_now()-hud_epoch);
        struct pollfd reply={hud_fd,POLLIN,0};
        int r=poll(&reply,1,500);
        if(r>0){
            char command;
            if(recv(hud_fd,&command,1,0)<=0||command=='r')break;
        }else if(r<0&&errno!=EINTR)break;
        pages_scan(1);
    }
}
static void pages_release(void){
    while(mapped){
        Mapping *m=&maps[--mapped];
        if(munmap(m->ptr,m->length)){perror("munmap");exit(2);}
        HUD_EMIT("F %" PRIu64 " %s\n",hud_now()-hud_epoch,m->name);
        free(m->previous);
    }
}
#endif
