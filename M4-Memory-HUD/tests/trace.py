"""Exercise the actual HUD on an M4 and optionally refresh the two offline captures."""
import math, struct
import argparse, base64, gzip, json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path
from urllib.request import Request,urlopen

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sum_trace import snapshot

def capture(url,kind,**params):
    headers={'Origin':url.rsplit('/',2)[0],'X-Hud':'1','Content-Type':'application/json'}
    request=Request(url+'run',json.dumps(dict(kernel=kind,**params)).encode(),headers)
    with urlopen(request,timeout=10) as reply:
        assert reply.read()==b'ok'
    stream=bytearray()
    run=-1
    held=0
    limit=time.monotonic()+45
    while time.monotonic()<limit:
        with urlopen(url+f'events?s={run}&off={len(stream)}',timeout=10) as reply:
            header,chunk=reply.read().split(b'\n',1)
        meta=json.loads(header)
        if run!=meta['id']:
            stream.clear()
            run=meta['id']
        assert meta['offset']==len(stream)
        stream.extend(chunk)
        if params.get('hold'):
            held+=sum(row.startswith(b'H ') for row in chunk.splitlines())
            if held>=2:
                assert meta['active'] and meta['busy'] and b'\nF ' not in stream
                with urlopen(Request(url+'release',b'{}',headers),timeout=10) as reply:
                    assert reply.read()==b'ok'
                params['hold']=False
        if not(meta['busy'] or meta['active'] or meta['more']):
            return stream.decode(),meta['message']
    raise RuntimeError('capture timed out')

def transformer(raw,n,b,d):
    lines=raw.splitlines()
    assert lines[0].split()[2]=='transformer' and any(line.startswith('E ') for line in lines[-2:])
    stamp=0
    arrays={}
    samples=0
    regions=[]
    intervals=set()
    resident={}
    scans={}
    live=set()
    phases=set()
    seen={}
    portable=[]
    scores={}
    vectors={}
    for row in lines:
        if row.startswith("J 0 "):
            report=json.loads(row[4:])
            assert len(report["total"])==12 and sum(r[0] for r in report["total"])>0
            assert set(map(int,report["windows"])).issubset(intervals)
            for i,core in enumerate(report['total']):
                assert core==[sum(w[i][j] for w in report['windows'].values()) for j in range(4)]
            print("L1 sample counts", [sum(column) for column in zip(*report["total"])])
            portable.append(row)
            continue
        op,t,*args=row.split()
        assert stamp<=int(t)
        stamp=int(t)
        if op=='B':row='B 0 transformer 0'
        if op=='C':
            assert list(map(int,args[:5]))==[65536,4194304,131072,16777216,128]
        if op=='I':
            begin,cpu,*hist=args
            assert int(begin)<stamp and len(cpu.split(','))==12 and len(hist)==12
            assert all(-1<=int(z)<=100 for z in cpu.split(','))
            for h in hist:
                if h!='-':assert len(h.split(','))==32 and min(map(int,h.split(',')))>=0
            intervals.add(stamp)
        if op=='G':
            page,ram=map(int,args)
            assert page>=4096 and ram>=1024**3
        if op=='M':
            name,ptr,h,w,ld,size=args
            start=int(ptr,16)
            assert start%page==0
            limit=start+((int(h)*int(ld)*int(size)+page-1)//page)*page
            assert all(start>=e or limit<=s for s,e in regions)
            regions.append((start,limit))
            live.add(name)
            row=row.replace(ptr,'0x0')
            arrays[name]=(int(h),int(w))
        if op=='P':
            name,begin,encoding=args
            assert name in live and int(begin)<=stamp
            if encoding!='=':
                h,w=arrays[name]
                count=(h*w*4+page-1)//page
                assert len(encoding)==(count+3)//4
                resident[name]=[bool(int(encoding[j//4],16)&(1<<(j%4))) for j in range(count)]
            scans.setdefault(name,[]).append(sum(resident[name]))
        if op=='F':live.remove(args[0])
        if op=='T':
            stage=args[0]
            phases.add(stage)
            for rectangle in args[1:]:
                name,access,*shape=rectangle.split(',')
                y,x,h,w=map(int,shape)
                assert 0<=x<x+w<=arrays[name][1] and 0<=y<y+h<=arrays[name][0]
                if name in ('K','V') and stage.startswith('dec.'):
                    if access=='W':assert y==n and h==1
                    if access=='R':
                        for head in range(x,x+w,128):
                            key=(name,head)
                            assert seen.get(key,0)==y
                            seen[key]=y+h
                    if stage=='dec.score' and name=='K':score_key=(y,x)
        if op=='V':
            assert portable[-1].startswith('T ') and abs(float(args[0]))<1e15
            samples+=1
            if stage=='dec.score':scores[score_key]=float(args[0])
        if op=='D':
            name,y,x,bits=args
            vectors[name,int(y),int(x)]=struct.unpack('>128f',bytes.fromhex(bits))
        portable.append(row)
    assert not live and set(scans)==set(arrays)
    assert all(v[0]==0 and max(v)>0 and len(v)>=8 for v in scans.values())
    print('Page size',page,'installed RAM',ram,'peak per matrix',{k:max(v) for k,v in scans.items()})
    print('Last sample',sum(sum(v) for v in resident.values()),'resident of',sum(map(len,resident.values())))
    assert len(arrays)==8 and len(seen)==2*d//128 and set(seen.values())=={n+1}
    assert arrays['S']==(b,b) and arrays['W']==(4*d,d)
    assert phases=={'init','check'}|{p+'.'+f for p in ('pre','dec')for f in ('Q','K','V','score','softmax','mix','norm','out','residual')}
    blocks=n//b
    assert samples==((d//128)*(blocks+1)*(3*blocks//2+4)+(blocks+1)*(4*d//512+1))
    assert len(scores)==(n//b+1)*d//128
    for (y,x),value in scores.items():
        q,k=vectors['Q',n,x],vectors['K',y,x]
        assert abs(math.fsum(a*z for a,z in zip(q,k))/math.sqrt(128)-value)<1e-5
    print(len(scores),'decode scores reconstructed from vector bits')
    print(samples,'tile samples,',len(seen),'cache scans,',stamp,'µs')
    return '\n'.join(portable)+'\n'

def test(save):
    with tempfile.TemporaryDirectory() as td:
        server=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'hud.py'),'--no-open'],
             stdout=subprocess.PIPE,text=True,env=dict(os.environ,HOME=td))
        try:
            url=server.stdout.readline().strip()
            assert url.startswith('http://127.0.0.1:')
            for n,b,d in [(512,64,512),(4096,128,2048)]:
                detail=save and n==4096
                raw,message=capture(url,'transformer',n=n,b=b,width=d,profile=detail,pace=detail)
                if detail:assert 'J 0 ' in raw,message
                print(message)
                assert message.startswith('Checked '),message
                clean=transformer(raw,n,b,d)
            if save:
                packed=base64.b64encode(gzip.compress(clean.encode(),mtime=0)).decode()
                content=json.dumps(dict(message=message,packed=packed))
                (ROOT/'web/qkv-data.js').write_text('window.qkvSnapshot='+content+';\n')
            held,_=capture(url,'transformer',n=512,b=128,width=512,hold=True)
            assert held.count('\nH ')>=2 and held.count('\nF ')==8
            transformer(held,512,128,512)
            print('Live monitoring and explicit release OK')
            raw,msg=capture(url,'sum',profile=save)
            assert raw.startswith('S 0 '),msg
            data=json.loads(raw[4:])
            assert data['total']=='9223372034707292160' and len(data['jobs'])==4096
            assert data['benchmark']==sorted(data['timings'][1:])[3]
            assert data['version']==2 and data['cache']['line']==128
            assert all(data['cache'][k]>0 for k in ('e1','e2','p1','p2'))
            for j in data['jobs']:
                wide=j[2] in (1,5,10)
                span,index=(2048,1984) if wide else (2048,2016) if j[2]<4 else (128,88)
                first=(j[0]+1)*2**20-span+index
                assert j[8:]==list(range(first,first+4))*4
            if save:
                assert len(data['l1'])==12 and sum(row[0] for row in data['l1'])>0
                assert all(len(row)==4 and min(row)>=0 for row in data['l1'])
                print('Sum L1 sample counts', [sum(column) for column in zip(*data['l1'])])
            else:
                assert 'l1' not in data
            print('Checked all 4096 job samples and numerical totals')
            if save:(ROOT/'web/snapshot.js').write_text(snapshot(data))
        finally:
            server.send_signal(signal.SIGINT)
            server.wait(timeout=10)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--record',action='store_true',help='replace web snapshots with the captures from this test')
    test(p.parse_args().record)

