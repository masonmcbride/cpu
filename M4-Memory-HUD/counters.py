"""Optional Xcode 16 CPU Counters recording of the HUD's own child only."""
import bisect
import ctypes
from datetime import datetime
import json
from pathlib import Path
import plistlib
import secrets
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

EVENTS = ("L1D_CACHE_MISS_LD_NONSPEC", "L1D_CACHE_MISS_ST_NONSPEC", "L1D_CACHE_WRITEBACK")

def setup(folder):
    """Configure the installed template in a temporary directory. Leave Xcode unchanged."""
    developer = subprocess.check_output(["xcode-select", "-p"], text=True).strip()
    templates = Path(developer).parent / "Applications/Instruments.app/Contents/Packages"
    template = templates / "CPU Counters.instrdst/Contents/Templates/CPU Counters.tracetemplate"
    data = plistlib.loads(template.read_bytes())
    objects = data["$objects"]
    def lookup(mapping,key):
        return objects[next(v.data for k,v in zip(mapping['NS.keys'],mapping['NS.objects'])
                            if objects[k.data]==key)]
    config = next(x for x in objects if isinstance(x,dict) and 'NS.keys' in x
                  and any(objects[k.data]=='recordingControlState' for k in x['NS.keys']))
    state = objects[lookup(config,'recordingControlState')['state'].data]
    if state['NS.keys']:
        raise ValueError("Unsupported Instruments settings")
    def put(key,value):
        state['NS.keys'].append(plistlib.UID(len(objects)))
        objects.append(key)
        state['NS.objects'].append(plistlib.UID(len(objects)))
        objects.append(value)
    put('samplingType','time')
    put('samplingRate',1000)
    cls = next(i for i,x in enumerate(objects) if isinstance(x,dict) and x.get('$classname')=='NSArray')
    seq=[]
    put('pmcEvents',{'$class':plistlib.UID(cls),'NS.objects':seq})
    for name in EVENTS:
        seq.append(plistlib.UID(len(objects)))
        objects.append(name)
    path=folder/'L1.tracetemplate'
    path.write_bytes(plistlib.dumps(data,fmt=plistlib.FMT_BINARY))
    return path

def start(child,folder):
    template=setup(folder)
    key='local.memoryhud.start.'+secrets.token_hex(10)
    lib=ctypes.CDLL(None)
    token=ctypes.c_int32()
    ready=ctypes.c_int32()
    if lib.notify_register_check(key.encode(),ctypes.byref(token)):
        raise RuntimeError("Cannot watch recording")
    rec=None
    try:
        lib.notify_check(token,ctypes.byref(ready))
        rec=subprocess.Popen(['xcrun','xctrace','record','--no-prompt','--notify-tracing-started',key,
            '--template',str(template),'--output',str(folder/'l1.trace'),'--attach',str(child.pid)],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        limit=time.monotonic()+12
        while time.monotonic()<limit and rec.poll() is None and child.poll() is None:
            lib.notify_check(token,ctypes.byref(ready))
            if ready.value:return rec
            time.sleep(.025)
        raise RuntimeError("CPU Counters unavailable")
    except Exception:
        stop(rec)
        raise
    finally:
        lib.notify_cancel(token)

def stop(rec):
    if rec and rec.poll() is None:
        rec.send_signal(signal.SIGINT)
        try:rec.wait(timeout=12)
        except subprocess.TimeoutExpired:
            rec.terminate()
            rec.wait(timeout=5)

def decode(folder,pid,origin,trace):
    """Align samples by wall time to completed I/O windows. Keep only event sums."""
    end=next(int(x.split()[1]) for x in trace.splitlines() if x.startswith(b'T ') and x.split()[2]==b'check')
    intervals=[int(x.split()[1]) for x in trace.splitlines() if x.startswith(b'I ')]
    report=samples(folder,pid,origin,end,intervals)
    return b'J 0 '+json.dumps(report,separators=(',',':')).encode()+b'\n'

def samples(folder,pid,origin,end,intervals):
    """Read the child process's L1D events between origin and origin + end (µs)."""
    def export(*args):
        return ET.fromstring(subprocess.check_output(
            ['xcrun','xctrace','export','--input',str(folder/'l1.trace'),*args],
            stderr=subprocess.DEVNULL,timeout=30))
    toc=export('--toc')
    target=toc.find('.//target/process')
    profile=toc.find('.//table[@schema="counters-profile"]')
    if target is None or target.get('pid')!=str(pid) or profile is None:
        raise ValueError('Unexpected recording target')
    names=profile.get('pmc-events','').replace('"','').split()
    if sorted(names)!=sorted(EVENTS):raise ValueError('Unexpected counters')
    order=[names.index(name) for name in EVENTS]
    start=datetime.fromisoformat(toc.findtext('.//summary/start-date'))
    offset=round(start.timestamp()*1_000_000)-origin
    # The export clock has millisecond resolution. Attribute only to broad
    # sampling intervals, never to individual addresses or BLAS calls.
    samples=export('--xpath','/trace-toc/run[1]/data/table[@schema="counters-profile"]')
    refs={x.get('id'):x.text for x in samples.iter() if x.tag in ('pmc-events','sample-time','core') and x.get('id')}
    def field(row,name):
        x=row.find(name)
        return None if x is None else refs.get(x.get('ref'),x.text)
    def empty():return [[0,0,0,0] for _ in range(12)]
    total,windows=empty(),{}
    for row in samples.iter('row'):
        raw=field(row,'pmc-events')
        core=field(row,'core')
        if raw is None or core is None:continue
        t=offset+int(field(row,'sample-time'))//1000
        if not 0<=t<=end:continue
        cpu=int(core)
        values=list(map(int,raw.split()))
        if not 0<=cpu<12 or len(values)!=3 or min(values)<0:continue
        idx=bisect.bisect_left(intervals,t)
        if idx>=len(intervals):continue
        interval=intervals[idx]
        if interval not in windows: windows[interval]=empty()
        for target_row in [windows[interval][cpu],total[cpu]]:
            target_row[0]+=1
            for j,k in enumerate(order):target_row[j+1]+=values[k]
    if not sum(x[0] for x in total):raise ValueError('No L1 samples during this run')
    return dict(total=total,windows=windows)

