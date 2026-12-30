import numpy as np,copy
from pm7.integrated.r783.unit import Unit
from pm7.integrated.r784.unit import clear

def reference(a,values,mode):
    if mode=='Raw':return np.zeros(16)
    if mode=='Scalar':return np.full(16,values.mean())
    if mode=='Last':
        out=np.zeros(16)
        for i,v in zip(a,values):out[i]=v
        return out
    v=np.bincount(a.ravel(),values.ravel(),16)/np.maximum(1,np.bincount(a.ravel(),minlength=16))
    return np.roll(v,5) if mode=='Shift' else v

class Observer(Unit):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.ref=np.zeros(16);self.prev=np.zeros(16)
    def forecasts(self,x,mask):
        x=(x-self.ref)*mask
        s=x;out=[]
        for j,l in enumerate(self.actor.sites):
            z=s.reshape(-1,32) if j else np.column_stack([np.vstack([self.actor.last,x[:-1]]),x])
            X=np.column_stack([z,np.ones(len(z))])
            s=(z[:,16:]-l.mu)@l.U@l.U.T+l.mu
            p=(X@l.B+self.ref).clip(0,1);d=2**j
            out.append(np.vstack([self.last[j],p])[np.arange(64)//d])
            self.last[j]=p[-1]
            a=np.vstack([l.pending,X[:-1]]);l.pending=X[-1]
            l.A+=a.T@(mask[d-1::d].T[:,:,None]*a)
            Y=x[d-1::d].copy();Y[0]+=(self.ref-self.prev)*mask[d-1]
            l.C+=a.T@Y
            l.B=np.linalg.solve(l.A+.5*np.eye(33),l.C.T[:,:,None])[:,:,0].T
            l.mu=l.C[-1]/np.maximum(1,l.A[:,-1,-1])
            l.G+=a.T@a
            H=l.G-np.outer(l.G[-1],l.G[-1])/max(1,l.G[-1,-1])
            S=l.B.T@H@l.B
            l.U=np.linalg.eigh((S+S.T)*.5)[1][:,-4:]
        self.actor.last=x[-1]
        self.v=np.stack(out,2)
        return self.v


    def learn(self,a,values):
        q=np.tile(np.arange(16),(64,1));self.act(q,'Random')
        self.infer(q,a,values)
        self.prev=self.ref;self.ref=reference(a,values,self.mode)

    def test(self,q,read,a0,val):
        u=copy.deepcopy(self);clear(u)
        u.ref=reference(a0,val,u.mode);u.prev=u.ref
        a=u.act(q,'Goal');p=u.infer(q,a,read(a))
        i=np.arange(3,60,4)
        future=np.take_along_axis(u.v[i+4,:,2],q[i,:4],1)
        return a[i],p[i],future,np.broadcast_to(u.ref,(len(i),16))
