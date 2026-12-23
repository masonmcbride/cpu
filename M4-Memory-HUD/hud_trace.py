"""Optional adapter for a CPU kernel using NumPy-compatible row-major arrays."""
from pathlib import Path
import os, socket, time

class Trace:
    def __init__(self,kernel):
        port,key=(Path.home()/".m4-hud/endpoint").read_text().split()
        self.sock=socket.create_connection(("127.0.0.1",int(port)),timeout=2)
        self.sock.sendall((key+"\n").encode("ascii"))
        if self.sock.recv(1)!=b"+": raise RuntimeError("The HUD is busy")
        self.sock.settimeout(None)
        self.t0=time.monotonic_ns()
        self.send("B",kernel,os.getpid())

    def send(self,op,*args):
        t=(time.monotonic_ns()-self.t0)//1000
        self.sock.sendall((" ".join(map(str,(op,t,*args)))+"\n").encode("ascii"))

    def matrix(self,name,array):
        r,c=array.shape
        sr,sc=array.strides
        size=array.itemsize
        if sc!=size or sr<c*size or sr%size: raise ValueError("Use a row-major CPU array with positive stride")
        self.send("M",name,hex(array.__array_interface__["data"][0]),r,c,sr//size,size)

    def step(self,phase,*regions):
        self.send("T",phase,*[",".join(map(str,x)) for x in regions])

    def release(self,name): self.send("F",name)
    def __enter__(self): return self
    def __exit__(self,typ,*_):
        try:
            if typ is None: self.send("E")
        finally: self.sock.close()
