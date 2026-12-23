#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
/* Standalone example of a different kernel, including a padded leading
   dimension. Start hud.py first. Compile with cc -O2 custom.c -o custom. */
#define _POSIX_C_SOURCE 200809L
#include "hud.h"
int main(void) {
    enum {rows=1024,cols=768,ld=784,block=64};
    if (!hud_begin("scaled_add")) {
        fprintf(stderr, "Start the viewer first and wait for other kernels to finish.\n");
        return 1;
    }
    float *features=calloc(rows*ld,sizeof(float)), *residual=calloc(rows*ld,sizeof(float));
    if (!features || !residual) return 2;
    HUD_MATRIX(features,rows,cols,ld);
    HUD_MATRIX(residual,rows,cols,ld);
    HUD_STEP("init", HUD_TILE(features,W,0,0,rows,cols), HUD_TILE(residual,W,0,0,rows,cols));
    for (int r=0;r<rows;r++) for (int c=0;c<cols;c++) {
        features[r*ld+c]=0.5f;residual[r*ld+c]=1;
    }
    for (int i=0;i<rows;i+=block) for (int j=0;j<cols;j+=block) {
        HUD_STEP("add", HUD_TILE(features,R,i,j,block,block), HUD_TILE(residual,RW,i,j,block,block));
        for (int r=i;r<i+block;r++) for (int c=j;c<j+block;c++)
            residual[r*ld+c]+=2*features[r*ld+c];
        struct timespec delay={0,20000000}; /* Optional 20 ms inspection pause. */
        nanosleep(&delay,NULL);
    }
    double checksum=0;
    for (int r=0;r<rows;r++) for(int c=0;c<cols;c++)checksum+=residual[r*ld+c];
    printf("Checksum %.0f\n",checksum);
    HUD_RELEASE(features);free(features);
    HUD_RELEASE(residual);free(residual);
    hud_end();
    return checksum==2*rows*cols?0:3;
}
