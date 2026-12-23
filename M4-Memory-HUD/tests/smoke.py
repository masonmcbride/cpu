"""Standard library integration checks. Invoking this file needs a C compiler."""
import os, pathlib, shutil, signal, subprocess, sys, tempfile, time
import urllib.request, json
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hud_trace import Trace
import ctypes

def test():
    with tempfile.TemporaryDirectory() as folder:
        home=pathlib.Path(folder)
        os.environ['HOME']=folder
        server=subprocess.Popen([sys.executable,'-u',str(ROOT/'hud.py'),'--no-open'],
                              stdout=subprocess.PIPE,text=True)
        try:
            url=server.stdout.readline().strip()
            assert url.startswith('http://127.0.0.1:')
            def events():
                offset=0
                serial=-1
                content=b''
                while True:
                    with urllib.request.urlopen(url+f'events?s={serial}&off={offset}',timeout=5) as f:
                        header,chunk=f.read().split(b'\n',1)
                    meta=json.loads(header)
                    assert meta['offset']==offset
                    content+=chunk
                    offset=meta['end']
                    serial=meta['id']
                    if not meta['more']:return meta,content.decode().splitlines()
            assert events()[1]==[]
            for source in ['kernels','custom']:
                subprocess.run([os.getenv('CC','cc'),'-O3','-std=c11','-Wall','-Wextra',
                                str(ROOT/(source+'.c')),'-lm','-o',str(home/source)],check=True)
            for kernel,n,b,phase,num in [('gemm',257,64,'multiply',125),('attention',523,64,'attention',81)]:
                subprocess.run([str(home/'kernels'),kernel,str(n),str(b),'0'],check=True)
                time.sleep(.05)
                meta,lines=events()
                assert not meta['active'] and lines[-1].startswith('E ')
                assert sum(line.split()[0]=='T' and line.split()[2]==phase for line in lines)==num
                times=[int(x.split()[1]) for x in lines]
                assert times==sorted(times)
            proc=subprocess.Popen([str(home/'custom')])
            time.sleep(.3)
            meta,lines=events()
            assert meta['active'] and proc.poll() is None
            assert ' 1024 768 784 4' in lines[1]
            assert ' features,R,' in lines[-1]
            assert proc.wait(timeout=12)==0
            time.sleep(.1)
            meta,lines=events()
            assert sum(' add ' in x for x in lines)==192
            assert lines[-1].startswith('E ')
            class Matrix:
                shape=(4,8)
                data=(ctypes.c_float*40)()
                strides=(40,4)
                itemsize=4
                __array_interface__=dict(data=(ctypes.addressof(data),False))
            m=Matrix()
            with Trace('python') as t:
                t.matrix('hidden',m)
                t.step('write',('hidden','W',2,3,1,1))
                m.data[23]=2
                t.release('hidden')
            time.sleep(.1)
            meta,lines=events()
            assert len(lines)==5 and hex(ctypes.addressof(m.data)) in lines[1]
            assert lines[2].endswith('write hidden,W,2,3,1,1')
            print('PASS: GEMM, attention, live padded C kernel, Python trace.')
        finally:
            server.send_signal(signal.SIGINT)
            server.wait(timeout=5)

if __name__=='__main__':test()
