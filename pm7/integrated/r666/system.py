import numpy as np
from pm7.integrated.r663.unit import Layer,orth

class Network:
    def __init__(self,k,w,i):
        r=np.random.default_rng([666,k,w,1]);self.i=i;self.r=np.random.default_rng([666,k,w,2])
        self.sender=Layer(orth(r,w,6)) if i!=4 else None
        n=6 if self.sender else w
        self.fast=[Layer(orth(r,n,2) if self.sender else np.zeros((n,2))) for j in range(3 if i==3 else 2)]
        self.slow=Layer(np.zeros((n+1,1)));self.probe=Layer(np.zeros((n,1)))
    def predict(self,x):
        z=x@self.sender.w if self.sender else x
        f=np.column_stack([z@l.w for l in self.fast])
        a=np.c_[(z.reshape(4,64,-1)[:,:32]**2).mean(1),np.ones(4)]
        return z,f,a,a@self.slow.w,z@self.probe.w
    def adapt(self,x,v,t,target,y,q):
        z,f,a,p,h=v;b=t//128%2
        e=np.zeros_like(z)
        for j in [b]+([2] if self.i==3 and t>=256 else []):
            l=self.fast[j];s=slice(2*j,2*j+2)
            d=np.sign(target[:,s]-f[:,s]);e+=l.send(d,False);l.update(z,d)
        if t>=256:
            d=np.sign(y-p)
            if self.i in (0,2):
                g=self.slow.send(d,False)[:,:-1]
                if self.i==2:g*=self.r.choice([-1,1],(4,1))
                e.reshape(4,64,-1)[:,:32]+=2*z.reshape(4,64,-1)[:,:32]*g[:,None]
            self.slow.update(a,d)
        if t>=512:self.probe.update(z,np.sign(q-h))
        if self.sender:self.sender.update(x,e)
