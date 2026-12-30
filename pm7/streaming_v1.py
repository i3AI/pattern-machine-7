"""Delayed multi-horizon regression with a persistent outgoing coordinate system."""
import numpy as np

class Predictor:
    def __init__(self,d,m,k=4):
        self.n=0;self.k=k
        self.weight=np.sqrt(np.repeat([m,d,m,d],[m,d,m,d]))
        self.x=np.zeros(d);self.z=np.zeros(len(self.weight))
        self.xx=np.zeros((d,d));self.xz=np.zeros((d,len(self.z)))
        self.zz=np.zeros(len(self.z));self.prev=None

    def add(self,x,z):
        self.n+=len(x);self.x+=x.sum(0);self.z+=z.sum(0)
        self.xx+=x.T@x;self.xz+=x.T@z;self.zz+=(z*z).sum(0)

    def refresh(self):
        mx=self.x/self.n;mz=self.z/self.n
        cov=self.xx/self.n-np.outer(mx,mx)
        sx=np.sqrt(np.maximum(np.diag(cov),1e-12))
        sz=np.sqrt(np.maximum(self.zz/self.n-mz*mz,1e-12))*self.weight
        a=cov/np.outer(sx,sx)
        b=(self.xz/self.n-np.outer(mx,mz))/np.outer(sx,sz)
        w=np.linalg.solve(a+.001*np.eye(len(mx)),b)
        v=np.linalg.eigh(w.T@a@w)[1][:,::-1][:,:self.k]
        raw=(w@v)/sx[:,None]
        rot=np.eye(self.k)
        if self.prev is not None:
            u,_,vt=np.linalg.svd(raw.T@cov@self.prev)
            rot=u@vt
        aligned=raw@rot
        self.prev=aligned
        return mx,mz,sz,raw,aligned,v,v@rot

def training(g,y,idx):
    def avg(x,i,n):
        return np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[i-n+1].mean(-1)
    return avg(g,idx,8),np.column_stack([avg(a,idx+k,n) for n,k in [(8,8),(64,128)] for a in [y,g]])

def transmit(g,y,selection,records,step=512,k=4):
    cut=selection[-1]+129
    stride=selection[1]-selection[0]
    learner=Predictor(g.shape[1],y.shape[1],k)
    # Generate each mature block once, in chronological order.
    first=selection[0];out=np.zeros((len(g),2*k));history=[];examples={}
    for stop in range(cut,len(g),step):
        for end in range(first,stop-128,512*stride):
            ids=np.arange(end,min(stop-128,end+512*stride),stride)
            learner.add(*training(g,y,ids))
        first=stop-128+stride-1
        state=learner.refresh()
        mx,mz,sz,raw,aligned,v,u=state
        if stop==cut:initial=(mx,aligned,u,mz,sz)
        start=stop-64 if stop==cut else stop
        j=slice(start,stop+step)
        out[j]=(g[j]-mx)@np.column_stack([aligned,raw])
        history.append([int(stop),int(learner.n),np.linalg.norm(aligned-initial[1]),np.linalg.norm(raw-initial[1])])
        for t in records:
            if stop<=t<stop+step:
                z=training(g,y,np.array([t]))[1][0]
                obs=(z-mz)/sz
                examples[t]=dict(input=g[t-7:t+1].mean(0)-mx,maps=[aligned,raw],targets=[obs@u,obs@v],bases=[u,v],observed=obs,stop=int(stop))
    return out,initial,history,examples
