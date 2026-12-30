import numpy as np
from types import SimpleNamespace
from pm7.integrated.r663.unit import orth
from pm7.integrated.r664.gate import Gate
from pm7.integrated.r666.system import Network as Base

class Network(Base):
    def __init__(self,k,w,i):
        super().__init__(k,w,0)
        r=np.random.default_rng([667,k,w,1])
        self.sender.w=orth(r,w,6)
        for l in self.fast:l.w=orth(r,6,2)
        self.r=np.random.default_rng([667,k,w,2])
        self.i=i;self.gate=Gate();self.cache=SimpleNamespace(history=[],P=np.eye(6))
    def adapt(self,x,v,t,target,y,q):
        z,f,a,p,h=v;b=t//128%2
        l=self.fast[b];s=slice(2*b,2*b+2)
        d=np.sign(target[:,s]-f[:,s]);e=l.send(d,False);l.update(z,d)
        C=self.cache
        if self.i==5:
            if t and t%128==0:
                u=np.linalg.qr(self.fast[1-b].w)[0];C.P=np.eye(6)-u@u.T
        elif self.i!=2:
            if self.gate.protect(C,e,0,False,False) and self.i==3:
                u=orth(self.r,6,2);C.P=np.eye(6)-u@u.T
            C.history=(C.history+[e.T@e/256])[-8:]
        slow=np.zeros_like(z)
        if t>=256:
            d=np.sign(y-p)
            if self.i!=4:
                g=self.slow.send(d,False)[:,:-1]
                slow.reshape(4,64,-1)[:,:32]=2*z.reshape(4,64,-1)[:,:32]*g[:,None]
            self.slow.update(a,d)
        if t>=512:self.probe.update(z,np.sign(q-h))
        self.sender.update(x,(e if self.i==1 else e@C.P)+slow@C.P)
