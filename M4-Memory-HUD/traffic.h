/* M4 Pro. Read-only, system-wide bandwidth histograms from macOS IOReport.
   There is no address, process ID or cache-line identity in these events. */
#ifndef HUD_TRAFFIC_H
#define HUD_TRAFFIC_H
#include "hud.h"
#include <sys/sysctl.h>
#include <pthread.h>
#include <mach/mach.h>
#include <CoreFoundation/CoreFoundation.h>

typedef CFDictionaryRef Report;
typedef CFStringRef Label;
extern Report IOReportCopyChannelsInGroup(Label,Label,uint64_t,uint64_t,uint64_t);
extern CFTypeRef IOReportCreateSubscription(void *,Report,Report *,uint64_t,CFTypeRef);
extern Report IOReportCreateSamples(CFTypeRef,Report,CFTypeRef);
extern Report IOReportCreateSamplesDelta(Report,Report,CFTypeRef);
extern Label IOReportChannelGetChannelName(Report);
extern Label IOReportChannelGetSubGroup(Report);
extern Label IOReportChannelGetUnitLabel(Report);
extern int IOReportStateGetCount(Report);
extern Label IOReportStateGetNameForIndex(Report,int);
extern int64_t IOReportStateGetResidency(Report,int);

enum { CORES=12, BINS=32, CHANNELS=12 };
static Report channels,subscribed,baseline;
static CFTypeRef subscription;
static uint64_t previous_tick;
static processor_cpu_load_info_data_t previous_load[CORES];
static int had_load;

static int core_load(int *busy){
    natural_t n=0;
    mach_msg_type_number_t count=0;
    processor_info_array_t info=NULL;
    host_t host=mach_host_self();
    kern_return_t result=host_processor_info(host,PROCESSOR_CPU_LOAD_INFO,&n,&info,&count);
    mach_port_deallocate(mach_task_self(),host);
    if(result!=KERN_SUCCESS)return 0;
    int valid=n==CORES&&count==PROCESSOR_CPU_LOAD_INFO_COUNT*n;
    if(valid){
        processor_cpu_load_info_t load=(processor_cpu_load_info_t)info;
        for(int i=0;i<CORES;i++){
            unsigned sum=0,idle=0;
            for(int j=0;j<CPU_STATE_MAX;j++){
                unsigned delta=load[i].cpu_ticks[j]-previous_load[i].cpu_ticks[j];
                sum+=delta;if(j==CPU_STATE_IDLE)idle=delta;
            }
            busy[i]=had_load&&sum?(int)((sum-idle)*100/sum):-1;
        }
        memcpy(previous_load,load,sizeof previous_load);
    }
    vm_deallocate(mach_task_self(),(vm_address_t)info,count*sizeof(integer_t));
    return valid;
}

static int value(const char *name){
    uint64_t x=0;
    size_t len=sizeof x;
    return sysctlbyname(name,&x,&len,NULL,0)?0:(int)x;
}
static void traffic_begin(int paced){
    if(hud_fd<0)return;
    char brand[128]={0};
    size_t len=sizeof brand;
    if(sysctlbyname("machdep.cpu.brand_string",brand,&len,NULL,0)||strcmp(brand,"Apple M4 Pro")||
       value("hw.perflevel0.physicalcpu")!=8||value("hw.perflevel1.physicalcpu")!=4||
       value("hw.perflevel0.cpusperl2")!=4||value("hw.perflevel1.cpusperl2")!=4)return;
    channels=IOReportCopyChannelsInGroup(CFSTR("PMP"),NULL,0,0,0);
    if(channels)subscription=IOReportCreateSubscription(NULL,channels,&subscribed,0,NULL);
    if(subscription)baseline=IOReportCreateSamples(subscription,channels,NULL);
    int ignored[CORES];
    had_load=core_load(ignored);
    previous_tick=hud_now()-hud_epoch;
    HUD_EMIT("C %" PRIu64 " %d %d %d %d %d %d %d\n",previous_tick,
             value("hw.perflevel1.l1dcachesize"),value("hw.perflevel1.l2cachesize"),
             value("hw.perflevel0.l1dcachesize"),value("hw.perflevel0.l2cachesize"),
             value("hw.cachelinesize"),baseline!=NULL,!!paced);
}
static int stream_id(Report c){
    Label group=IOReportChannelGetSubGroup(c),name=IOReportChannelGetChannelName(c),unit=IOReportChannelGetUnitLabel(c);
    if(!group||!name||!unit||!CFEqual(unit,CFSTR("events")))return -1;
    int side=CFEqual(group,CFSTR("DCS BW"))?0:CFEqual(group,CFSTR("AF BW"))?2:-1;
    if(side<0||IOReportStateGetCount(c)!=BINS)return -1;
    const Label keys[]={CFSTR("EACC0 RD"),CFSTR("EACC0 WR"),CFSTR("PACC0 RD"),
                        CFSTR("PACC0 WR"),CFSTR("PACC1 RD"),CFSTR("PACC1 WR")};
    for(int i=0;i<6;i++)if(CFEqual(name,keys[i]))return 4*(i/2)+side+i%2;
    return -1;
}
static int histogram(Report c,char *out,size_t capacity){
    static int verified[CHANNELS];
    int slot=stream_id(c);
    if(slot<0)return -1;
    size_t used=0;
    for(int j=0;j<BINS;j++){
        if(!verified[slot]){
            char s[48],tail;
            int label=0;
            Label band=IOReportStateGetNameForIndex(c,j);
            if(!band||!CFStringGetCString(band,s,sizeof s,kCFStringEncodingUTF8)||
               sscanf(s,"%dGB/s%c",&label,&tail)!=1||label!=j+1)return -1;
        }
        int64_t hits=IOReportStateGetResidency(c,j);
        if(hits<0)return -1;
        int n=snprintf(out+used,capacity-used,"%s%" PRId64,j?",":"",hits);
        if(n<0||(size_t)n>=capacity-used)return -1;
        used+=n;
    }
    verified[slot]=1;
    return slot;
}
static void traffic_sample(int force){
    if(hud_fd<0||!previous_tick)return;
    uint64_t t=hud_now()-hud_epoch;
    if(t-previous_tick<(force?15000:120000))return;
    Report next=subscription?IOReportCreateSamples(subscription,channels,NULL):NULL;
    int load[CORES];
    had_load=core_load(load);
    uint64_t end=hud_now()-hud_epoch;
    Report delta=baseline&&next?IOReportCreateSamplesDelta(baseline,next,NULL):NULL;
    if(baseline)CFRelease(baseline);
    baseline=next;
    CFArrayRef list=delta?CFDictionaryGetValue(delta,CFSTR("IOReportChannels")):NULL;
    char bins[CHANNELS][700]={{0}};
    if(list)for(CFIndex i=0;i<CFArrayGetCount(list);i++){
        char tmp[700];
        int index=histogram(CFArrayGetValueAtIndex(list,i),tmp,sizeof tmp);
        if(index>=0)strcpy(bins[index],tmp);
    }
    if(delta)CFRelease(delta);
    HUD_EMIT("I %" PRIu64 " %" PRIu64,end,previous_tick);
    for(int i=0;i<CORES;i++)HUD_EMIT("%c%d",i?',':' ',had_load?load[i]:-1);
    for(int i=0;i<CHANNELS;i++)HUD_EMIT(" %s",bins[i][0]?bins[i]:"-");
    hud_send("\n",1);
    previous_tick=end;
}
static void traffic_close(void){
    if(baseline)CFRelease(baseline);
    if(subscription)CFRelease(subscription);
    if(subscribed)CFRelease(subscribed);
    if(channels)CFRelease(channels);
}
#endif
