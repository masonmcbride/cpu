#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "hud.h"
#include <math.h>
#include <errno.h>

static int pace=0;
static inline int min2(int x,int y) {return x<y?x:y;}
static void dwell(void) {
    if(pace) {
        struct timespec t={0,pace*1000L};
        nanosleep(&t,NULL);
    }
}
static float *buffer(int n,int m) {
    void *p=NULL;
    if(posix_memalign(&p,128,(size_t)n*m*sizeof(float))) {perror("allocate");exit(2);}
    return p;
}
static void fill(float *x,int n,int m,int seed,const char *name) {
    uint32_t s=seed;
    for(int r=0;r<n;r+=64) {
        int h=min2(64,n-r);
        HUD_STEP("init",hud_rect(name,"W",r,0,h,m));
        if(!seed) memset(x+r*m,0,(size_t)m*h*sizeof(float));
        else for(int i=r*m;i<(r+h)*m;i++) {
            s=s*1664525U+1013904223U;
            x[i]=((int)(s>>16)-32768)*(1.0f/32768);
        }
        dwell();
    }
}
static void report(float *x,int n,double err,uint64_t start) {
    double sum=0; for(int i=0;i<n;i++) sum+=x[i];
    printf("Compute %.4f s   checksum %.9g   max probe error %.3g\n",
         (hud_now()-start)*1e-6,sum,err);
    if(!(err < 0.002) || !isfinite(sum)) {fprintf(stderr,"Numerical check failed\n");exit(3);}
}
static void gemm(int n,int b) {
    float *A=buffer(n,n); HUD_MATRIX(A,n,n,n);
    float *B=buffer(n,n); HUD_MATRIX(B,n,n,n);
    float *C=buffer(n,n); HUD_MATRIX(C,n,n,n);
    fill(A,n,n,7,"A");fill(B,n,n,11,"B");fill(C,n,n,0,"C");
    uint64_t start=hud_now();
    for(int i=0;i<n;i+=b) for(int j=0;j<n;j+=b) for(int k=0;k<n;k+=b) {
        int h=min2(b,n-i),w=min2(b,n-j),d=min2(b,n-k);
        HUD_STEP("multiply",HUD_TILE(A,R,i,k,h,d),HUD_TILE(B,R,k,j,d,w),HUD_TILE(C,RW,i,j,h,w));
        for(int r=i;r<i+h;r++) {
            float *restrict out=C+r*n+j;
            for(int q=k;q<k+d;q++) {
                const float a=A[r*n+q], *restrict v=B+q*n+j;
                for(int c=0;c<w;c++) out[c]+=a*v[c];
            }
        }
        dwell();
    }
    HUD_STEP("check",HUD_TILE(C,R,0,0,n,n));
    double err=0;
    for(int t=0;t<17;t++) {
        int i=(t*593)%n,j=(t*421)%n; double ref=0;
        for(int k=0;k<n;k++) ref+=(double)A[i*n+k]*B[k*n+j];
        err=fmax(err,fabs(ref-C[i*n+j]));
    }
    report(C,n*n,err,start);
    HUD_RELEASE(C);free(C);HUD_RELEASE(B);free(B);HUD_RELEASE(A);free(A);
}
/* Single-head noncausal scaled dot-product attention. Online normalization
   keeps one output block and a short score vector instead of an N x N array. */
static void attention(int n,int b) {
    const int d=128;
    float *Q=buffer(n,d); HUD_MATRIX(Q,n,d,d);
    float *K=buffer(n,d); HUD_MATRIX(K,n,d,d);
    float *V=buffer(n,d); HUD_MATRIX(V,n,d,d);
    float *O=buffer(n,d); HUD_MATRIX(O,n,d,d);
    fill(Q,n,d,13,"Q");fill(K,n,d,23,"K");fill(V,n,d,37,"V");fill(O,n,d,0,"O");
    float scale=1.f/sqrtf((float)d);
    uint64_t start=hud_now();
    for(int i=0;i<n;i+=b) {
        int h=min2(n-i,b);
        float hi[128],den[128],s[128];
        for(int r=0;r<h;r++){hi[r]=-INFINITY;den[r]=0;}
        for(int j=0;j<n;j+=b) {
            int w=min2(n-j,b);
            HUD_STEP("attention",HUD_TILE(Q,R,i,0,h,d),HUD_TILE(K,R,j,0,w,d),
                     HUD_TILE(V,R,j,0,w,d),HUD_TILE(O,RW,i,0,h,d));
            for(int r=0;r<h;r++) {
                float *restrict out=O+(i+r)*d;
                float top=hi[r];
                for(int c=0;c<w;c++) {
                    float a=0;
                    for(int l=0;l<d;l++) a+=Q[(i+r)*d+l]*K[(j+c)*d+l];
                    s[c]=scale*a;
                    top=fmaxf(top,s[c]);
                }
                float alpha=expf(hi[r]-top);hi[r]=top;den[r]*=alpha;
                for(int l=0;l<d;l++) out[l]*=alpha;
                for(int c=0;c<w;c++) {
                    float weight=expf(s[c]-top);
                    den[r]+=weight;
                    for(int l=0;l<d;l++) out[l]+=weight*V[(j+c)*d+l];
                }
            }
            dwell();
        }
        HUD_STEP("normalize",HUD_TILE(O,RW,i,0,h,d));
        for(int r=0;r<h;r++) for(int l=0;l<d;l++) O[(i+r)*d+l]/=den[r];
    }
    HUD_STEP("check",HUD_TILE(O,R,0,0,n,d));
    double err=0;
    for(int p=0;p<9;p++) {
        int r=p*431%n,t=p*17%d;
        double num=0,den=0;
        for(int j=0;j<n;j++) {
            double z=0;for(int l=0;l<d;l++) z+=(double)Q[r*d+l]*K[j*d+l];
            double a=exp(z/sqrt((double)d));num+=a*V[j*d+t];den+=a;
        }
        err=fmax(err,fabs(num/den-O[r*d+t]));
    }
    report(O,n*d,err,start);
    HUD_RELEASE(O);free(O);HUD_RELEASE(V);free(V);HUD_RELEASE(K);free(K);HUD_RELEASE(Q);free(Q);
}
int main(int argc,char **argv) {
    if(argc!=5) {fprintf(stderr,"kernels gemm|attention n block pause_us\n");return 1;}
    int n=atoi(argv[2]),b=atoi(argv[3]);pace=atoi(argv[4]);
    if(n<1 || n>8192 || b<1 || b>128 || pace<0 || pace>500000) return 1;
    if(!hud_begin(argv[1])) fprintf(stderr,"Viewer offline. Running without a trace.\n");
    if(!strcmp(argv[1],"gemm")) gemm(n,b);
    else if(!strcmp(argv[1],"attention")) attention(n,b);
    else return 1;
    hud_end();return 0;
}
