#!/usr/bin/env python3
"""Local CPU trace collector and browser HUD. Python 3.9+, standard library."""
import argparse, fcntl, json, os, secrets, shutil, socket, subprocess, sys
import tempfile, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import sum_trace
import counters

ROOT = Path(__file__).resolve().parent
PRIVATE = Path.home()/".m4-hud"
ENDPOINT = PRIVATE/"endpoint"
KEY=secrets.token_hex(24)
ROOT_PATH = "/" + secrets.token_urlsafe(24) + "/"
LIMIT = 64 * 1024 * 1024
cv = threading.Condition()
capture = bytearray()
serial = 0
active = busy = False
process = None
message = ""
cancel = False
holder = None

def collect(listener):
    global active, serial, message
    while True:
        try:
            client, _ = listener.accept()
        except OSError:
            return
        try:
            client.settimeout(1)
            auth=b""
            while len(auth)<49:
                data=client.recv(49-len(auth))
                if not data: break
                auth+=data
            if auth != (KEY+"\n").encode():
                client.close()
                continue
            client.settimeout(None)
        except OSError:
            client.close()
            continue
        with cv:
            if active or recording_sum:
                client.close()
                continue
            active = True
            serial += 1
            capture.clear()
            message = ""
            cv.notify_all()
        threading.Thread(target=receive, args=(client,), daemon=True).start()

def receive(client):
    global active, message, holder
    tail = b""
    try:
        with client:
            client.sendall(b"+")
            while True:
                chunk = client.recv(65536)
                if not chunk:
                    break
                data = tail + chunk
                k = data.rfind(b"\n")+1
                tail = data[k:]
                with cv:
                    if len(capture)+k > LIMIT or len(tail)>32768:
                        message="Trace limit reached. Captured a prefix only."
                        break
                    if data.startswith(b"H ") or b"\nH " in data[:k]:
                        holder=client
                    capture.extend(data[:k])
                    cv.notify_all()
    except OSError:
        pass
    finally:
        with cv:
            holder=None
            active = False
            if b"\nE " not in capture[-128:] and not message:
                message="Stopped early. Only the recorded interval is available."
            cv.notify_all()

recording_sum = False

def invoke(args):
    global process
    with cv:
        if cancel:
            raise RuntimeError('Cancelled.')
        process=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    stdout,stderr=process.communicate()
    if cancel:
        raise RuntimeError('Cancelled.')
    if process.returncode:
        raise RuntimeError(stderr[:450] or 'Kernel failed')
    return stdout

def profiled_sum(probe,folder,timings):
    """Attach only to the diagnostic copy. A missing recorder leaves the word trace usable."""
    global process,message
    with cv:
        if cancel:raise RuntimeError('Cancelled.')
        message="Starting Instruments for the sum…"
        process=child=subprocess.Popen([str(probe)],env=dict(os.environ,M4_HUD_PROFILE="1"),
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    recorder=None
    try:
        try:recorder=counters.start(child,folder)
        except Exception as e:
            print('Sum L1 recording unavailable:',str(e)[:100],flush=True)
        out,err=child.communicate('g')
        if cancel:raise RuntimeError('Cancelled.')
        if child.returncode:raise RuntimeError(err[:450] or 'Diagnostic sum failed')
        data=sum_trace.decode(out,timings)
        if recorder:
            with cv:message="Exporting L1 samples…"
            try:
                counters.stop(recorder)
                origin=int(out.split('\n',2)[1].split()[1])
                end=data['stop']//1000
                data['l1']=counters.samples(folder,child.pid,origin,end,[end])['total']
            except Exception as e:
                print('Sum L1 export unavailable:',str(e)[:100],flush=True)
        return data
    finally:
        if child.poll() is None:child.terminate();child.wait()
        counters.stop(recorder)

def profiled(args,folder):
    global process,message
    with cv:
        if cancel:raise RuntimeError("Cancelled.")
        message="Starting Instruments…"
        process=child=subprocess.Popen(args,env=dict(os.environ,M4_HUD_PROFILE="1"),
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    recorder=None
    problem=''
    try:
        try:recorder=counters.start(child,folder)
        except Exception as e:problem='L1 counters unavailable · '+str(e)[:90]
        child.stdin.write('g')
        child.stdin.flush()
        origin=int(child.stdout.readline())
        with cv:
            run_id=serial
            message=problem or "Recording L1 counters…"
            while not cancel and holder is None and child.poll() is None:
                cv.wait(.12)
            if recorder and not cancel:message="Exporting L1 counters…"
        if recorder and not cancel:
            try:
                counters.stop(recorder)
                with cv:
                    cv.wait_for(lambda:holder is not None or not active,timeout=2)
                    data=bytes(capture)
                result=counters.decode(folder,child.pid,origin,data)
                with cv:
                    if serial==run_id and data.startswith(f"B 0 transformer {child.pid}\n".encode()) and len(capture)+len(result)<=LIMIT:
                        capture.extend(result)
                        message="L1 samples ready · available on replay"
                        cv.notify_all()
                    else:problem="L1 samples dropped · trace changed"
            except Exception as e:
                problem='L1 counters unavailable · '+str(e)[:100]
                with cv:message=problem
        out,err=child.communicate()
        if child.returncode:raise RuntimeError(err[:400] or 'Kernel failed')
        return out.strip()+(' · '+problem if problem else '')
    finally:
        if child.poll() is None:child.terminate();child.wait()
        counters.stop(recorder)

def launch(kernel,n,b,pause,width,hold,profile):
    global busy, process, message, serial, recording_sum
    try:
        with tempfile.TemporaryDirectory(prefix="memory-hud-") as td:
            compiler = shutil.which(os.environ.get("CC","cc"))
            if not compiler:
                raise RuntimeError("Install a C compiler. On macOS run xcode-select --install.")
            if kernel=="sum":
                data=sum_trace.record(compiler,td,invoke,profiled_sum if profile else None)
                payload=b'S 0 '+json.dumps(data,separators=(',',':')).encode()+b'\n'
                if len(payload)>LIMIT:
                    raise RuntimeError('Trace exceeded the capture limit.')
                with cv:
                    if not cancel:
                        capture[:]=payload
                        serial+=1
                        message=""
                return
            exe = os.path.join(td,"kernels")
            if kernel=="transformer":
                src,link,params="transformer.c",["-framework","Accelerate","-framework","CoreFoundation","-lIOReport"],[n,b,width,int(bool(pause))]
                if hold:params.append("--hold")
            else:
                src,link,params="kernels.c",["-lm"],[kernel,n,b,pause]
            invoke([compiler,"-O3","-std=c11",str(ROOT/src),*link,"-o",exe])
            command=[exe,*map(str,params)]
            if profile and kernel=="transformer":
                out=profiled(command,Path(td))
                with cv:message=""
            else: out=invoke(command).strip()
            with cv:
                if cancel: message="Stopped. The trace ends at the last received tile."
                elif process.returncode: message=out[-240:] or "Kernel exited early"
                elif out and not message: message=out[-240:]
                print(message,flush=True)
    except Exception as e:
        with cv:
            message='Cancelled.' if cancel else str(e)
    finally:
        with cv:
            process=None
            busy=False
            recording_sum=False
            cv.notify_all()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass

    def path_for_request(self):
        path=urlsplit(self.path).path
        if self.headers.get("Host")!=self.server.address or not path.startswith(ROOT_PATH):
            return None
        return path[len(ROOT_PATH):]

    def send_body(self,data,kind="text/plain",code=200):
        self.send_response(code)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","private, max-age=3600" if kind=="image/png" else "no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        self.end_headers()
        try: self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError): pass

    def do_GET(self):
        p=self.path_for_request()
        if p in ("","hud.css","hud.js","sum.js","lines.js","transformer.js","pages.js","hardware.js","M4-Pro-DRAM.png"):
            kind={"":"text/html; charset=utf-8","hud.css":"text/css","M4-Pro-DRAM.png":"image/png"}.get(p,"text/javascript")
            return self.send_body((ROOT/"web"/(p or "index.html")).read_bytes(),kind)
        if p!="events": return self.send_error(404)
        try:
            q=parse_qs(urlsplit(self.path).query)
            s=int(q["s"][0])
            off=int(q["off"][0])
        except (KeyError,ValueError): return self.send_error(400)
        with cv:
            if s==serial and off==len(capture):
                cv.wait(.25)
            if s!=serial or off<0 or off>len(capture): off=0
            end=len(capture) if capture.startswith(b'S 0 ') else min(len(capture),off+1024*1024)
            if end<len(capture): end=capture.rfind(b"\n",off,end)+1
            meta=dict(id=serial,offset=off,end=end,more=end<len(capture),active=active,busy=busy,message=message)
            response=json.dumps(meta).encode()+b"\n"+capture[off:end]
        self.send_body(response,"text/plain; charset=utf-8")

    def do_POST(self):
        global cancel,busy,message,serial,recording_sum
        p=self.path_for_request()
        if self.headers.get("Origin")!="http://"+self.server.address or self.headers.get("X-Hud")!="1":
            return self.send_error(403)
        try:
            size=int(self.headers["Content-Length"])
            if size<0 or size>1024: raise ValueError()
            data=json.loads(self.rfile.read(size))
            with cv:
                if p=="run":
                    if busy or active: return self.send_body(b"A producer is already active.",code=409)
                    kernel,n,b,pace=data["kernel"],int(data.get("n",512)),int(data.get("b",64)),data.get("pace",False)
                    width=int(data.get("width",2048))
                    if kernel not in ("transformer","sum","gemm","attention") or n not in (512,1024,2048,4096) or b not in (32,64,128) or width not in (512,1024,2048,4096):
                        raise ValueError()
                    if kernel=="gemm" and n//b>64: raise ValueError()
                    count=(n//b)**(3 if kernel=="gemm" else 2)+((3 if kernel=="gemm" else 4)*n//64)
                    if kernel=="transformer":
                        blocks=n//b
                        count=(width//128)*(blocks+1)*(3*blocks//2+4)+(blocks+1)*(4*width//512+1)+(n+4*width)//128+1
                        if count>340000: raise ValueError()
                    delay=0 if not pace else min(100000,8000000//count)
                    busy=True
                    recording_sum=kernel=="sum"
                    cancel=False
                    message="Compiling…"
                    threading.Thread(target=launch,args=(kernel,n,b,delay,width,data.get("hold") is True,data.get("profile") is True),daemon=True).start()
                elif p=="release" and holder is not None:
                    try: holder.sendall(b"r")
                    except OSError: return self.send_error(409)
                elif p=="stop":
                    cancel=True
                    if process and process.poll() is None: process.terminate()
                elif p=="clear" and not active and not busy:
                    serial+=1
                    capture.clear()
                    message=""
                else: return self.send_error(409)
                cv.notify_all()
        except (TypeError,ValueError,KeyError): return self.send_error(400)
        self.send_body(b"ok")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-open",action="store_true",help="print the local URL without opening a browser")
    ap.add_argument("--sum",action="store_true",help="open directly on the UInt32 sum and capture its cache trace")
    args=ap.parse_args()
    PRIVATE.mkdir(mode=0o700,exist_ok=True)
    if PRIVATE.is_symlink() or PRIVATE.stat().st_uid!=os.getuid():
        sys.exit("Expected a private directory at "+str(PRIVATE))
    PRIVATE.chmod(0o700)
    with (PRIVATE/"lock").open("a") as lock, socket.socket(socket.AF_INET) as listener:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: sys.exit("The HUD is already open. Use its existing browser tab.")
        listener.bind(("127.0.0.1",0))
        listener.listen(4)
        ENDPOINT.write_text(f"{listener.getsockname()[1]} {KEY}\n")
        ENDPOINT.chmod(0o600)
        try:
            with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
                server.address="127.0.0.1:"+str(server.server_port)
                threading.Thread(target=collect,args=(listener,),daemon=True).start()
                url="http://"+server.address+ROOT_PATH
                print(url,flush=True)
                print("Keep this terminal open. Press Ctrl+C to exit.",flush=True)
                if not args.no_open: webbrowser.open(url+("#sum" if args.sum else "#transformer"))
                server.serve_forever()
        except KeyboardInterrupt: pass
        finally:
            if process and process.poll() is None: process.terminate()
            ENDPOINT.unlink(missing_ok=True)

if __name__=="__main__": main()
