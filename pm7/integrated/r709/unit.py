import numpy as np
from pm7.integrated.r706.unit import Memory
from pm7.integrated.r707.unit import state,message
from pm7.integrated.r708.unit import Level,features,Fit
class Reader:
    def __init__(self,n):
        self.base=Fit(9+n,16)
        self.a=np.eye(9+8*n);self.b=np.zeros((9+8*n,16))
    def issue(self,h,c,s):
        w=np.linalg.solve(self.a,self.b)
        b=features(h,c)@self.base.w
        return b,self.effects(w,c,s),w
    def effects(self,w,c,s):
        y=message(s)@w[:9]
        return y[None]+np.einsum('ij,kjl->ikl',c,w[9:].reshape(8,c.shape[1],16))
    def learn(self,h,c,s,b,j,seen,y):
        t=np.arange(8,27)
        j=j[:19]
        pair=np.eye(8)[j,:,None]*c[t,None,:]
        f=np.column_stack([message(s)[j],pair.reshape(19,-1)])*(seen[:19]-s[1][t,j])[:,None]
        self.a+=f.T@f;self.b+=f.T@(y[t]-b[t])
        self.base.update(features(h[t],c[t]),y[t])
def choose(e,g,sd):
    return abs(np.einsum('tji,tgi->tgj',e[:8,:,:8],g)*sd).argmax(2)
class Net:
    def __init__(self):
        self.top=Level('periodic',1)
        self.hist=np.zeros((16,8));self.hold=np.zeros((3,8));self.prev=np.empty((0,8))
        self.m=Memory();self.readers=[Reader(n) for n in (8,8,8,8,0)]
    def issue(self,h,g):
        a=np.vstack([self.prev,h])
        n=len(a)//4
        msg=a[:4*n].reshape(n,4,8).mean(1)
        ret=np.concatenate([self.hold[None],self.top.step(msg)])
        c=ret[(np.arange(1,len(h)+1)+len(self.prev))//4]
        self.prev=a[4*n:].copy();self.hold=ret[-1].copy()
        delay=np.vstack([self.hist,c[:,0]])[:-16];self.hist=c[-16:,0].copy()
        cs=[c[:,0],delay,c[:,2],c[:,1],h[:,:0]]
        s=state(self.m,h)
        maps=[r.issue(h,u,s) for r,u in zip(self.readers,cs)]
        indices=[choose(e,g,s[3]) for b,e,w in maps]
        alt=self.readers[0].effects(maps[0][2],delay,s)
        indices.extend([indices[0][:,::-1],choose(alt,g,s[3]),-np.ones((8,2),int)])
        return np.stack(indices,2),cs,s,maps
    def learn(self,h,j,seen,z,y,offer):
        _,cs,s,maps=offer
        for reader,c,(b,e,w) in zip(self.readers,cs,maps):
            reader.learn(h,c,s,b,j,seen,y)
        self.m.s*=15/16;self.m.all*=15/16
        self.m.learn(h[8:],j,seen,z[8:])
def predict(offer,seen):
    ix,_,s,maps=offer
    out=[]
    for u in range(8):
        b,e,_=maps[u if u<5 else 0]
        j=ix[:,:,u];t=np.arange(8)[:,None]
        value=np.broadcast_to(b[:8,None,:],(8,2,16))
        if u!=7:value=value+(seen[:,:,u]-s[1][t,j])[:,:,None]*e[t,j]
        out.append(value)
    return np.stack(out,2)
