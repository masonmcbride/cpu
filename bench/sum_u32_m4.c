#define _DARWIN_C_SOURCE  // M4 Pro: clang -O3 sum_u32_m4.c -o sum_u32_m4 && ./sum_u32_m4
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>
typedef uint32_t Word; typedef uint64_t Sum;
enum { K=1024, Job=1024*K, Jobs=4096, Window=2*K, Workers=12, Wide=0x422 };
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Failed at line %d: %s\n",__LINE__,#x); exit(1); } } while(0)
#define STORE(V,I) "st1w {" V "},pn8,[x10,#" #I ",mul vl]\n"
#define WRITE STORE("z16.s-z19.s",0) STORE("z20.s-z23.s",4) STORE("z24.s-z27.s",8) STORE("z28.s-z31.s",12)
#define LOAD(R,I,J) "ld1w {z0.s-z3.s},pn8/z,[x"#R ",#"#I",mul vl]\nld1w {z4.s-z7.s},pn8/z,[x"#R ",#"#J",mul vl]\n"
#define MATCH(Y,X,S) "udot za.d[w8,2,vgx4]," Y "," Y "\nudot za.d[w8,3,vgx4]," Y "," X "\nadd {" S "},{" S "},z15.s\n"
#define VERIFY LOAD(10,0,4) MATCH("{z0.h-z3.h}","{z16.h-z19.h}","z16.s-z19.s") MATCH("{z4.h-z7.h}","{z20.h-z23.h}","z20.s-z23.s") \
               LOAD(10,8,12) MATCH("{z0.h-z3.h}","{z24.h-z27.h}","z24.s-z27.s") \
               "eor z4.d,z4.d,z28.d\neor z5.d,z5.d,z29.d\neor z6.d,z6.d,z30.d\neor z7.d,z7.d,z31.d\nudot za.d[w8,2,vgx4],{z4.h-z7.h},z12.h\nadd {z28.s-z31.s},{z28.s-z31.s},z15.s\n"
#define SUM2(I,J) LOAD(12,I,J) "umlal za.s[w8,0:1,vgx4],{z0.h-z3.h},z12.h\numlal za.s[w8,0:1,vgx4],{z4.h-z7.h},z12.h\n"
#define SUMS SUM2(0,4) SUM2(8,12)
#define FOLD(I,T,P) "mova {z0." #T "-z3." #T "},za." #T "[w8," #I ",vgx4]\nadd z0." #T ",z0." #T ",z1." #T "\n" \
    "add z2." #T ",z2." #T ",z3." #T "\nadd z0." #T ",z0." #T ",z2." #T "\nuaddv d0," #P ",z0." #T "\nfmov %" #I ",d0\n"
static __attribute__((noinline,aligned(256),target("arch=armv8.6-a+sme2+sme-i16i64"))) Sum kernel(Word *p, Word first, unsigned n, unsigned cpu) {
    if ((Wide>>cpu)&1) { Sum lo,hi,yy,xy; __asm__ volatile(
            "smstart\nzero {za}\nptrue pn8.s\nptrue p6.s\nptrue p7.d\nmov w8,#0\nmov w9,%w[first]\n"
            ".irp i,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\n" "index z\\i\\().s,w9,#1\nadd w9,w9,#16\n.endr\n"
            "mov w9,#256\ndup z15.s,w9\nmov z12.h,#1\nmov x10,%[p]\nadd x9,x10,#2,lsl #12\nlsr w11,%w[n],#8\n"
            "mov x12,x10\nmov w13,#4\nsub w11,w11,#4\n2:\n" WRITE VERIFY "add x10,x10,#1024\nsubs w13,w13,#1\nb.ne 2b\n"
            ".p2align 6\n1:\n" WRITE SUMS VERIFY
            "add x10,x10,#1024\ncmp x10,x9\ncsel x10,x10,%[p],lo\nadd x12,x12,#1024\ncmp x12,x9\ncsel x12,x12,%[p],lo\nsubs w11,w11,#1\nb.ne 1b\n"
            "mov w13,#4\n3:\n" SUMS "add x12,x12,#1024\nsubs w13,w13,#1\nb.ne 3b\n"
            FOLD(0,s,p6) FOLD(1,s,p6) FOLD(2,d,p7) FOLD(3,d,p7) "smstop\n"
            : "=&r"(lo),"=&r"(hi),"=&r"(yy),"=&r"(xy) : [p]"r"(p),[first]"r"(first),[n]"r"(n)
            : "cc","memory","x8","x9","x10","x11","x12","x13","x14","v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12",
              "v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
        Sum h=first>>16,l=(first&65535),m=n/256,w=192;
        Sum xx=m*w*(6*(h*h+l*(l+w-1))+(w-1)*(2*w-1)+768*(m-1)*(2*l+w-1)+65536*(m-1)*(2*m-1))/6;
        CHECK(xx+yy==2*xy); return lo+(hi<<16); }
    if (cpu<4) { uint32x4_t x[8],bad[2]={0}; uint64x2_t acc[4]={0};
        for(int j=0;j<8;j++) x[j]=first+4*j+(uint32x4_t){0,1,2,3};
        for(unsigned i=0;i<n;i+=32) { Word *line=p+i%Window;
            for(int g=0;g<8;g+=2) {
                for(int j=g;j<g+2;j++) { vst1q_u32(line+4*j,x[j]); } __asm__ volatile("" : : "r"(line) : "memory");
                for(int j=g;j<g+2;j++) { bad[j%2]|=vabdq_u32(x[j],vld1q_u32(line+4*j)); x[j]+=32; } __asm__ volatile("" : : "r"(line) : "memory");
                for(int j=g;j<g+2;j++) acc[j%4]=vpadalq_u32(acc[j%4],vld1q_u32(line+4*j)); } }
        CHECK(!vmaxvq_u32(bad[0]|bad[1])); return vaddvq_u64(acc[0]+acc[1]+acc[2]+acc[3]); }
#define OUT(I,A,B,C,D) "stp x"#A",x"#B",[x3,#"#I"]\nstp x"#C",x"#D",[x3,#"#I"+16]\n"
#define IN(I,A,B,C,D) "ldp x"#A",x"#B",[x3,#"#I"]\nldp x"#C",x"#D",[x3,#"#I"+16]\n"
#define NEXT(R,X) "ccmp x"#R ",x"#X",#0,eq\n"
#define ACC(I,A,B) "ldp q16,q17,[x28,#"#I"]\nuadalp v"#A".2d,v16.4s\nuadalp v"#B".2d,v17.4s\n"
#define TEST(T,B,X) "uabd v"#T".4s,v"#T".4s,v"#X".4s\nadd v"#X".4s,v"#X".4s,v23.4s\norr v"#B".16b,v"#B".16b,v"#T".16b\n"
#define VEC(I,A,B) "stp q"#A",q"#B",[x3,#"#I"]\nldp q16,q17,[x3,#"#I"]\n" TEST(16,20,A) TEST(17,21,B)
#define PAIRS OUT(0,7,8,9,10) OUT(32,11,12,13,14) IN(0,20,21,22,23) IN(32,24,25,26,27) "cmp x20,x7\n" NEXT(21,8) NEXT(22,9) NEXT(23,10) NEXT(24,11) NEXT(25,12) NEXT(26,13) NEXT(27,14) ".irp i,7,8,9,10,11,12,13,14\nadd x\\i,x\\i,x5\n.endr\n" OUT(64,15,16,17,19) IN(64,20,21,22,23) NEXT(20,15) NEXT(21,16) NEXT(22,17) NEXT(23,19) "cinc x6,x6,ne\n.irp i,15,16,17,19\nadd x\\i,x\\i,x5\n.endr\n"
#define VECTORS VEC(96,0,1) VEC(128,2,3) VEC(160,4,5) VEC(192,6,7) VEC(224,8,9)
#define ACCUM ACC(0,24,25) ACC(32,26,27) ACC(64,28,29) ACC(96,30,31) ACC(128,24,25) ACC(160,26,27) ACC(192,28,29) ACC(224,30,31)
    Sum pair=first*0x100000001ULL+(1ULL<<32),sum,bad; uint32x4_t init=first+24+(uint32x4_t){0,1,2,3};
    __asm__ volatile("mov x24,%[pair]\nmov x5,#2\nmovk x5,#2,lsl #32\nmov x6,#0\nmov x3,%[p]\nmov w4,%w[n]\n"
        ".irp i,7,8,9,10,11,12,13,14,15,16,17,19\nmov x\\i,x24\nadd x24,x24,x5\n.endr\nlsl x5,x5,#5\n"
        "mov v16.16b,%[init].16b\nmovi v23.4s,#4\n.irp i,0,1,2,3,4,5,6,7,8,9\nmov v\\i\\().16b,v16.16b\nadd v16.4s,v16.4s,v23.4s\n.endr\n"
        "movi v23.4s,#64\n.irp i,20,21,24,25,26,27,28,29,30,31\nmovi v\\i\\().2d,#0\n.endr\nmov x28,x3\n" PAIRS VECTORS
        "add x3,x3,#256\nsub w4,w4,#64\n.p2align 6\n1:\n" PAIRS VECTORS ACCUM
        "eor x3,x3,#256\neor x28,x28,#256\nsubs w4,w4,#64\nb.ne 1b\n" ACCUM
        ".irp i,25,26,27,28,29,30,31\nadd v24.2d,v24.2d,v\\i\\().2d\n.endr\n"
        "orr v20.16b,v20.16b,v21.16b\numaxv s20,v20.4s\nfmov w5,s20\naddp d24,v24.2d\nfmov %[sum],d24\norr %[bad],x6,x5\n"
        : [bad]"=r"(bad),[sum]"=r"(sum) : [n]"r"(n),[p]"r"(p),[pair]"r"(pair),[init]"w"(init)
        : "x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17","x19","x20","x21","x22","x23","x24","x25","x26","x27","x28",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v16","v17","v20","v21","v23","v24","v25","v26","v27","v28","v29","v30","v31","cc","memory");
    CHECK(!bad); return sum; }
static int setting(const char *key) { int v; size_t n=sizeof v; CHECK(!sysctlbyname(key,&v,&n,NULL,0)); return v; }
static Sum now(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW); }
static Sum expected(Sum first,Sum n) { return (n/2)*(2*first+n-1); }
static _Alignas(128) atomic_uint next; static _Alignas(128) Sum part[Jobs],small; static atomic_int warned;
static void check_pressure(void) { int level=setting("kern.memorystatus_vm_pressure_level");
    if(level==DISPATCH_MEMORYPRESSURE_WARN) atomic_store_explicit(&warned,1,memory_order_relaxed);
    else if(level!=DISPATCH_MEMORYPRESSURE_NORMAL) { fprintf(stderr,"Aborting under memory pressure level %d\n",level); exit(1); } }
static void work(void *buf,size_t w) { Word *p=(Word*)buf+w*Window; unsigned id; enum { Step=32, Tail=512, Cut=(Jobs-Tail)/Step }; unsigned t,stop;
    while ((t=atomic_fetch_add_explicit(&next,1,memory_order_relaxed))<Cut+Tail)
        for(id=t<Cut?t*Step:Jobs-Tail+t-Cut,stop=id+(t<Cut?Step:1);id<stop;id++) {
        if(id%256==0) check_pressure();
        Sum sum=0; size_t cpu; CHECK(!pthread_cpu_number_np(&cpu) && cpu<32); unsigned tile=(Wide>>cpu)&1 ? 32*K : cpu<4?16*K:32*K;
        for(unsigned off=0;off<Job;off+=tile) {
            Word first=id*Job+off; Sum s=kernel(p,first,tile,(unsigned)cpu); CHECK(s==expected(first,tile)); sum+=s; if(!id && off+tile==320*K) small=sum; }
        part[id]=sum; } }
__attribute__((target("arch=armv8.6-a+sme2+sme-i16i64"))) int main(int argc,char **argv) { CHECK(argc==1 || (argc==2 && !strcmp(argv[1],"--jobs")));
    CHECK(setting("hw.optional.arm.FEAT_SME2") && setting("hw.optional.arm.FEAT_SME_I16I64"));
    unsigned long vl; __asm__ volatile("rdsvl %0,#1":"=r"(vl)); CHECK(vl==64); CHECK(vm_page_size==16*K); check_pressure();
    vm_statistics64_data_t vm; mach_port_t host=mach_host_self(); mach_msg_type_number_t len=HOST_VM_INFO64_COUNT;
    CHECK(host_statistics64(host,HOST_VM_INFO64,(host_info64_t)&vm,&len)==KERN_SUCCESS); CHECK(mach_port_deallocate(mach_task_self(),host)==KERN_SUCCESS);
    Sum reclaim=vm.inactive_count<vm.external_page_count?vm.inactive_count:vm.external_page_count; CHECK((vm.free_count+reclaim)*vm_page_size/4>=64*Job);
    void *buf; Sum start=now(),total=0,middle=0; CHECK(!posix_memalign(&buf,16*K,Workers*Window*sizeof(Word)));
    dispatch_apply_f(Workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),buf,work);
    for(unsigned j=0;j<Jobs;j++) { CHECK(part[j]==expected((Sum)j*Job,Job)); total+=part[j]; if(j==8) middle=total; }
    CHECK(small==53686927360ULL && middle==44530216206336ULL && total==9223372034707292160ULL); Sum ns=now()-start;
    if(warned) fprintf(stderr,"Warning: elevated macOS memory pressure (level 2) may affect timing.\n");
    printf("prefixes %llu %llu  sum %llu  ns %llu  words/s %.0f  B/s %.0f  |  %.3f ms  %.2f GB/s\n",small,middle,total,ns,0x1p32*1e9/ns,0x1p34*1e9/ns,ns/1e6,0x1p34/ns);
    free(buf); if(argc==2) for(int j=0;j<Jobs;j++) printf("%d,%llu\n",j,part[j]); }
