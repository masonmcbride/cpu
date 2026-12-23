/* Blocked causal multi-head self-attention. The last input row is a
   separate decode step. Keys and values from the prompt stay in place. */
#define _DARWIN_C_SOURCE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <math.h>
#include "pages.h"

enum { HEAD=128, COLS=512 };
static int d, b, paced, tile_wait;
static float *X, *W, *Q, *K, *V, *S, *A, *Y;
static int min2(int x,int y){return x<y?x:y;}
static void delay(void){
    pages_scan(0);
    if(tile_wait){
        struct timespec t={tile_wait/1000000,(tile_wait%1000000)*1000L};
        nanosleep(&t,NULL);
    }
}
static void fill(const char *name,float *x,int rows,uint32_t seed,float scale){
    tile_wait=paced?1000000/((rows+127)/128):0;
    for(int i=0;i<rows;i+=128){
        int h=min2(128,rows-i);
        HUD_STEP("init",hud_rect(name,"W",i,0,h,d));
        for(int j=i*d;j<(i+h)*d;j++){
            seed=1664525U*seed+1013904223U;
            x[j]=((int)(seed>>16)-32768)*(scale/32768.f);
        }
        if(!paced&&(i/128+1)%((rows+1023)/1024)==0)pages_scan(1);
        delay();
    }
    pages_scan(1);
}
/* Record the first output float immediately after the declared tile. */
static void sample(float v){
    if(!isfinite(v)){fprintf(stderr,"Non-finite sample\n");exit(3);}
    size_t cpu;
    int caller=pthread_cpu_number_np(&cpu)?-1:(int)cpu;
    HUD_EMIT("V %" PRIu64 " %.9g %d\n",hud_now()-hud_epoch,(double)v,caller);
    delay();
}
static void project(int first,int count,int p,int decode){
    float *src=p==3?A:X;
    float *dst[]={Q,K,V,Y};
    const char *names[]={"Q","K","V","Y"};
    const char *phases[][4]={{"pre.Q","pre.K","pre.V","pre.out"},
                             {"dec.Q","dec.K","dec.V","dec.out"}};
    for(int i=first;i<first+count;i+=b){
        int h=min2(b,first+count-i);
        for(int col=0;col<d;col+=COLS){
            int w=min2(COLS,d-col);
            HUD_STEP(phases[decode][p],hud_rect(p==3?"A":"X","R",i,0,h,d),
                     HUD_TILE(W,R,p*d,col,d,w),hud_rect(names[p],"W",i,col,h,w));
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,h,w,d,1,
                        src+i*d,d,W+p*d*d+col,d,0,dst[p]+i*d+col,d);
            sample(dst[p][i*d+col]);
        }
        if(!paced&&!decode&&((i-first)/b+1)%((count+8*b-1)/(8*b))==0)pages_scan(1);
    }
}

static void attend(int first,int count,int decode){
    const float scale=1.f/sqrtf(HEAD);
    for(int i=first;i<first+count;i+=b){
        int h=min2(b,first+count-i);
        for(int a=0;a<d;a+=HEAD){
            float top[128],den[128];
            for(int r=0;r<h;r++){top[r]=-INFINITY;den[r]=0;}
            float *out=A+i*d+a;
            for(int j=0;j<i+h;j+=b){
                int w=min2(b,i+h-j);
                HUD_STEP(decode?"dec.score":"pre.score",HUD_TILE(Q,R,i,a,h,HEAD),
                         HUD_TILE(K,R,j,a,w,HEAD),HUD_TILE(S,W,0,0,h,w));
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,h,w,HEAD,scale,
                            Q+i*d+a,d,K+j*d+a,d,0,S,b);
                sample(S[0]);
                if(j) {
                    HUD_STEP(decode?"dec.softmax":"pre.softmax",HUD_TILE(S,RW,0,0,h,w),HUD_TILE(A,RW,i,a,h,HEAD));
                }else {
                    HUD_STEP(decode?"dec.softmax":"pre.softmax",HUD_TILE(S,RW,0,0,h,w));
                }
                for(int r=0;r<h;r++){
                    float *s=S+r*b, hi=top[r];
                    int valid=min2(w,i+r+1-j);
                    for(int c=0;c<valid;c++)hi=fmaxf(s[c],hi);
                    float factor=expf(top[r]-hi);
                    top[r]=hi;
                    den[r]*=factor;
                    if(j)for(int c=0;c<HEAD;c++)out[r*d+c]*=factor;
                    for(int c=0;c<valid;c++){s[c]=expf(s[c]-hi);den[r]+=s[c];}
                    for(int c=valid;c<w;c++)s[c]=0;
                }
                sample(S[0]);
                HUD_STEP(decode?"dec.mix":"pre.mix",HUD_TILE(S,R,0,0,h,w),HUD_TILE(V,R,j,a,w,HEAD),
                         hud_rect("A",j?"RW":"W",i,a,h,HEAD));
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,h,HEAD,w,1,
                            S,b,V+j*d+a,d,j?1:0,out,d);
                sample(out[0]);
            }
            HUD_STEP(decode?"dec.norm":"pre.norm",HUD_TILE(A,RW,i,a,h,HEAD));
            for(int r=0;r<h;r++)for(int c=0;c<HEAD;c++)out[r*d+c]/=den[r];
            sample(out[0]);
        }
    }
}
static void step(int first,int n,int decode){
    int blocks=(n+b-1)/b;
    /* Spread the optional eight seconds across the two initial fills,
       four projections, prompt attention and decode. Sleeps can overrun. */
    int projection_wait=paced?(decode?75000:1000000)/(blocks*((d+COLS-1)/COLS)):0;
    for(int p=0;p<3;p++){
        tile_wait=projection_wait;
        project(first,n,p,decode);
        pages_scan(1);
    }
    int per_head=decode?3*((first+n+b-1)/b)+1:3*blocks*(blocks+1)/2+blocks;
    tile_wait=paced?(decode?700000:1000000)/((d/HEAD)*per_head):0;
    attend(first,n,decode);
    pages_scan(1);
    tile_wait=projection_wait;
    project(first,n,3,decode);
    pages_scan(1);
    tile_wait=0;
    for(int i=first;i<first+n;i+=b){
        int h=min2(b,first+n-i);
        HUD_STEP(decode?"dec.residual":"pre.residual",HUD_TILE(X,R,i,0,h,d),HUD_TILE(Y,RW,i,0,h,d));
        for(int j=i*d;j<(i+h)*d;j++)Y[j]+=X[j];
        sample(Y[i*d]);
    }
}

/* Q and K are immutable after projection. Read vectors for the first
   score in each decode tile after the timed passes, before releasing them. */
static void vector_dump(const char *name,const float *m,int row,int col){
    static const char digits[]="0123456789abcdef";
    char encoded[HEAD*8+1];
    for(int i=0;i<HEAD;i++){
        uint32_t word;
        memcpy(&word,m+row*d+col+i,sizeof word);
        for(int j=0;j<8;j++)encoded[8*i+j]=digits[(word>>(28-4*j))&15];
    }
    encoded[HEAD*8]=0;
    HUD_EMIT("D %" PRIu64 " %s %d %d %s\n",hud_now()-hud_epoch,name,row,col,encoded);
}
static void decode_vectors(int n){
    if(hud_fd<0)return;
    for(int a=0;a<d;a+=HEAD){
        vector_dump("Q",Q,n,a);
        for(int j=0;j<=n;j+=b)vector_dump("K",K,j,a);
    }
}

static double maxerr;
static void compare(double a,double ref){
    if(!isfinite(a)||!isfinite(ref)){fprintf(stderr,"Invalid result\n");exit(3);}
    maxerr=fmax(maxerr,fabs(a-ref));
}
/* Scalar FP64 references use full causal rows, independent of the online
   recurrence. Check the three projections and the final residual as well. */
static void verify(int n){
    int rows[]={0,min2(n,b-1),min2(n,b),n/2,n-1,n};
    float *qkv[]={Q,K,V};
    for(int t=0;t<6;t++)for(int a=0;a<d;a+=HEAD){
        int i=rows[t],c=a+(17*t+a/HEAD)%HEAD;
        for(int p=0;p<3;p++){
            double z=0;
            for(int k=0;k<d;k++)z+=(double)X[i*d+k]*W[(p*d+k)*d+c];
            compare(qkv[p][i*d+c],z);
        }
        double num=0,den=0;
        for(int j=0;j<=i;j++){
            double dot=0;
            for(int k=a;k<a+HEAD;k++)dot+=(double)Q[i*d+k]*K[j*d+k];
            double scale=exp(dot/sqrt((double)HEAD));
            num+=scale*V[j*d+c];den+=scale;
        }
        compare(A[i*d+c],num/den);
        double y=X[i*d+c];
        for(int k=0;k<d;k++)y+=(double)A[i*d+k]*W[(3*d+k)*d+c];
        compare(Y[i*d+c],y);
    }
    HUD_STEP("check",HUD_TILE(Y,R,0,0,n+1,d));
    double sum=0;
    for(int j=0;j<(n+1)*d;j++)sum+=Y[j];
    printf("Checked %d probes · max error %.2g · checksum %.7g\n",30*(d/HEAD),maxerr,sum);
    if(!isfinite(sum)||!(maxerr<.0003))exit(3);
}
int main(int argc,char **argv){
    if(argc!=5&&(argc!=6||strcmp(argv[5],"--hold")))return 1;
    int n=atoi(argv[1]);b=atoi(argv[2]);d=atoi(argv[3]);paced=atoi(argv[4]);
    if(n<1||n>4096||d<HEAD||d>4096||d%HEAD||b<1||b>128||paced<0||paced>100000)return 1;
    int profile=getenv("M4_HUD_PROFILE")!=NULL;
    if(profile&&getchar()==EOF)return 2;
    if(!hud_begin("transformer"))fprintf(stderr,"Running without a trace\n");
    if(profile){
        struct timespec wall;
        clock_gettime(CLOCK_REALTIME,&wall);
        uint64_t origin=(uint64_t)wall.tv_sec*1000000+wall.tv_nsec/1000-(hud_now()-hud_epoch);
        printf("%" PRIu64 "\n",origin);fflush(stdout);
    }
    pages_begin();
    traffic_begin(paced);
    X=matrix("X",n+1,d);W=matrix("W",4*d,d);Q=matrix("Q",n+1,d);
    K=matrix("K",n+1,d);V=matrix("V",n+1,d);S=matrix("S",b,b);
    A=matrix("A",n+1,d);Y=matrix("Y",n+1,d);
    pages_scan(1);
    fill("X",X,n+1,3,1);fill("W",W,4*d,17,sqrtf(3.f/d));
    step(0,n,0);
    step(n,1,1);
    verify(n);
    decode_vectors(n);
    pages_scan(1);
    traffic_sample(1);
    if(argc==6)pages_hold();
    pages_release();
    traffic_close();
    hud_end();return 0;
}
