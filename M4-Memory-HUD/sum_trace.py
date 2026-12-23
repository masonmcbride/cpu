"""Temporary diagnostic build of the repo kernel. No changes to the benchmark file."""
import json
import re
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "bench" / "sum_u32_m4.c"
JOBS, WORDS, TOTAL = 4096, 1 << 20, 9223372034707292160

# Each call overwrites three vector samples. The job retains its final batch.
# A second pointer won't fit in the packed assembly's GPR constraints. That
# path only uses bytes 0..511 of its own 8 KiB, so spill its three Q registers
# to bytes 512..559 relative to the batch pointer, then copy them out.
RECORDS = r"""
#include <unistd.h>
typedef struct { Word v[4][16]; } Sample;
typedef struct {
    Sum start, stop, tileSum;
    unsigned worker, cpu, tile;
    Sample sample;
} JobTrace;
static JobTrace trace[Jobs];
static Sum allocated;
static uintptr_t base;
static unsigned cache_size(const char *key) {
    uint64_t v=0; size_t size=sizeof v;
    return sysctlbyname(key,&v,&size,NULL,0) ? 0 : (unsigned)v;
}
"""

OUTPUT = r"""
    free(buf);
    Sum released=now()-start;
    printf("H %d %llu %llu %llu %llu 0x%llx 0x%llx %llu\n",
        getpid(),allocated,joined,ns,released,(Sum)base,(Sum)(uintptr_t)part,total);
    printf("C %llu %u %u %u %u %u %d\n",origin,cache_size("hw.cachelinesize"),
        cache_size("hw.perflevel1.l1dcachesize"),cache_size("hw.perflevel1.l2cachesize"),
        cache_size("hw.perflevel0.l1dcachesize"),cache_size("hw.perflevel0.l2cachesize"),(int)warned);
    for (unsigned j=0;j<Jobs;j++) {
        JobTrace *r=trace+j;
        printf("J %u %u %u %u %llu %llu %llu %llu",j,r->worker,r->cpu,r->tile,
               r->start,r->stop,r->tileSum,part[j]);
        for (int k=0;k<4;k++) for (int l=0;l<4;l++) printf(" %u",r->sample.v[k][l]);
        putchar('\n');
    }
}
"""

def instrument(src):
    def edit(before, after):
        nonlocal src
        if src.count(before) != 1:
            raise ValueError("Sum kernel changed. Check the trace hook at "+before[:56])
        src=src.replace(before,after)

    edit('#define STORE(V,I)', RECORDS+'#define STORE(V,I)')
    edit('Word first, unsigned n, unsigned cpu)', 'Word first, unsigned n, unsigned cpu, Sample *tap)')
    # SME2. Z28 is the first 16 words of the last 64-word quarter.
    edit('STORE("z28.s-z31.s",12)',r'STORE("z28.s-z31.s",12) "str z28,[%[tap]]\n"')
    edit(r'"eor z4.d,z4.d,z28.d',r'"str z4,[%[tap],#1,mul vl]\neor z4.d,z4.d,z28.d')
    edit('LOAD(12,I,J) "umlal',r'LOAD(12,I,J) "str z4,[%[tap],#2,mul vl]\numlal')
    edit('[first]"r"(first)', '[tap]"r"(tap),[first]"r"(first)')
    # Packed + NEON. Sample words 24..27, the first vector after the packed pairs.
    edit('VEC(96,0,1)',r'''"stp q0,q1,[x3,#96]\nstr q0,[x3,#512]\nldp q16,q17,[x3,#96]\nstr q16,[x3,#528]\n" TEST(16,20,0) TEST(17,21,1)''')
    edit('ACC(96,30,31)',r'''"ldp q16,q17,[x28,#96]\nstr q16,[x28,#544]\nuadalp v30.2d,v16.4s\nuadalp v31.2d,v17.4s\n"''')
    edit('CHECK(!bad); return sum;', '''CHECK(!bad);
        for(int i=0;i<3;i++) memcpy(tap->v[i],p+64+128+4*i,16);
        return sum;''')
    # E core. Preserve the two independent reads across the compiler barrier.
    edit('vst1q_u32(line+4*j,x[j]);','vst1q_u32(line+4*j,x[j]); if(!j) vst1q_u32(tap->v[0],x[j]);')
    edit('bad[j%2]|=vabdq_u32(x[j],vld1q_u32(line+4*j));',
         'uint32x4_t y=vld1q_u32(line+4*j); if(!j) vst1q_u32(tap->v[1],y); bad[j%2]|=vabdq_u32(x[j],y);')
    edit('acc[j%4]=vpadalq_u32(acc[j%4],vld1q_u32(line+4*j));',
         '{ uint32x4_t y=vld1q_u32(line+4*j); if(!j) vst1q_u32(tap->v[2],y); acc[j%4]=vpadalq_u32(acc[j%4],y); }')
    edit('Sum sum=0; size_t cpu;', 'JobTrace *r=trace+id; r->start=now(); Sum sum=0; size_t cpu;')
    edit('kernel(p,first,tile,(unsigned)cpu);',
         'kernel(p,first,tile,(unsigned)cpu,&r->sample); r->tileSum=s;')
    edit('part[id]=sum;', '''part[id]=sum;
        r->worker=(unsigned)w; r->cpu=(unsigned)cpu; r->tile=tile;
        unsigned index=((Wide>>cpu)&1)?1984:cpu<4?2016:88;
        memcpy(r->sample.v[3],p+index,16);
        // Verify every final scratch word before this worker takes another job.
        // The packed loop only addresses two 256-byte slots, excluding the taps.
        unsigned span=cpu>=4 && !((Wide>>cpu)&1) ? 128 : Window;
        Word mismatch=0;
        for (unsigned k=0;k<span;k++) mismatch|=p[k]^((id+1)*Job-span+k);
        CHECK(!mismatch);
        r->stop=now();''')
    edit('    void *buf; Sum start=now()', '''    if(getenv("M4_HUD_PROFILE") && getchar()==EOF) return 2;
    struct timespec wall; clock_gettime(CLOCK_REALTIME,&wall);
    Sum origin=(Sum)wall.tv_sec*1000000+wall.tv_nsec/1000;
    void *buf; Sum start=now()''')
    edit('    dispatch_apply_f(', '''    base=(uintptr_t)buf; allocated=now()-start;
    dispatch_apply_f(''')
    edit('    for(unsigned j=0;j<Jobs;j++) { CHECK(part[j]', '''    Sum joined=now()-start;
    for(unsigned j=0;j<Jobs;j++) { trace[j].start-=start; trace[j].stop-=start; CHECK(part[j]''')
    if src.count('    printf("prefixes') != 1:
        raise ValueError('Unexpected benchmark output')
    return src[:src.index('    printf("prefixes')]+OUTPUT

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def decode(log, timings):
    """Validate every interval, total and operand before making the trace visible."""
    head, config, *lines = log.splitlines()
    tag, pid, alloc, join, stop, freed, base, totals, result = head.split()
    alloc, join, stop, freed = map(int, (alloc, join, stop, freed))
    require(tag == "H" and 0 <= alloc <= join <= stop <= freed, "Invalid run boundaries")
    require(int(result) == TOTAL and len(lines) == JOBS, "Incomplete checked sum")
    require(int(base,16)%16384 == 0 and int(totals,16)%128 == 0, "Unexpected pointer alignment")
    key, _, line_size, e1, e2, p1, p2, pressure = config.split()
    require(key=="C" and int(line_size)==128, "Sum viewer requires 128-byte cache lines")
    rows = []
    for i, line in enumerate(lines):
        tag, *fields = line.split()
        j, w, cpu, tile, start, end, tail, subtotal, *data = map(int, fields)
        wide = cpu in (1,5,10)
        require(tag=="J" and j==i and 0<=w<12 and 0<=cpu<32, f"Bad job {i}")
        require(alloc<=start<=end<=join and tile==(16384 if cpu<4 and not wide else 32768), f"Bad tile {i}")
        limit=(i+1)*WORDS
        first=limit-(64 if wide else 32 if cpu<4 else 40)
        require(data==list(range(first,first+4))*4, f"Store, check, reduction or memory disagreed in job {i}")
        require(tail==tile*(2*limit-tile-1)//2 and subtotal==WORDS*(2*limit-WORDS-1)//2,
                f"Wrong tile or job sum {i}")
        rows.append([i,w,cpu,tile,start,end,tail,subtotal,*data])
    last = [0]*12
    for i,w,_,_,start,end,*_ in sorted(rows,key=lambda row:row[4]):
        require(start>=last[w], f"Overlapping uses of slice {w}")
        last[w]=end
    samples=[]
    for timing in timings:
        match=re.search(r"prefixes 53686927360 44530216206336\s+sum (\d+)\s+ns (\d+)",timing)
        require(match and int(match[1])==TOTAL and int(match[2])>0,"Independent benchmark check failed")
        samples.append(int(match[2]))
    require(len(samples)==8,"Expected a warm-up and seven timings")
    return dict(version=2,pid=int(pid),base=base,parts=totals,alloc=alloc,join=join,
                cache=dict(line=int(line_size),e1=int(e1),e2=int(e2),p1=int(p1),p2=int(p2)),
                elevated=bool(int(pressure)),
                stop=stop,freed=freed,total=result,benchmark=sorted(samples[1:])[3],timings=samples,jobs=rows)

def record(cc, folder, invoke, profile=None):
    """Run the original and the diagnostic as independent, single-use processes."""
    bench, probe, src = (Path(folder)/k for k in ('bench','probe','probe.c'))
    src.write_text(instrument(SOURCE.read_text()))
    for code, exe in ((SOURCE,bench),(src,probe)):
        invoke([cc,'-std=c17','-O3',str(code),'-o',str(exe)])
    timings=[invoke([str(bench)]) for _ in range(8)]
    if profile:
        return profile(probe,Path(folder),timings)
    return decode(invoke([str(probe)]),timings)

def snapshot(data):
    # Keep private process information out of portable replays.
    portable = dict(data, base=None, parts=None, pid=None)
    return "window.sumSnapshot="+json.dumps(portable,separators=(',',':'))+";\n"

