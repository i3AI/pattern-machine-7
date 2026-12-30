import numpy as np
from pm7.integrated.r596.wire import screen,subset,pairs,local,far,unit,emit,fit
from pm7.integrated.r560.project import solve
def archive(X,Y,P):
    size=len(X)//512
    G=np.empty((size,12,89,89));H=np.empty((size,12,89,24));T=np.empty((size,12,24))
    for j,f in enumerate(screen(X,P)):
        for l,d in enumerate([1,6]):
            i=2*j+l
            for b in range(size):
                a=subset(np.arange(b*512,(b+1)*512),d,len(X)-1,Y[:,0])
                w=f[a];z=Y[a+d].reshape(-1,24)
                G[b,i]=w.T@w;H[b,i]=w.T@z;T[b,i]=(z*z).sum(0)
    return G,H,T
def refresh(ids,X,Y,z,F,Q,memory,H,t):
    a=np.concatenate([np.arange(i*512,(i+1)*512) for i in ids])
    G,K,T=memory
    # Fit on older blocks only. Validate with currently matured outcomes.
    options=[]
    for i in range(12):
        W=solve(G[ids[:-1],i].sum(0),K[ids[:-1],i].sum(0))
        d=(1,6)[i%2];v=subset(a[-512:],d,t,Y[:,0]);p,q=pairs[i//2]
        x=X[v]
        u=x[:,p]@Q[3][p];w=x[:,q]@Q[3][q]
        f=np.c_[np.ones(len(v)),x[:,p],x[:,q],(u[:,:,None]*w[:,None,:]).reshape(len(v),64)]
        options.append(((f@W-Y[v+d].reshape(-1,24))**2).reshape(-1,2,12).mean((0,2)))
    opts=np.argmin(options,0);lo=[]
    for j,i in enumerate(opts):
        d=(1,6)[i%2];v=subset(a,d,t,Y[:,j]);p,q=pairs[i//2]
        lo.append(((p,q),unit(X[v][:,[p,q]],Y[v+d,j],Q[j])))
    costs=[far(F,H,z,Q[2],a,t,m,d,True) for m in (0,1) for d in (2,18)]
    best=int(np.argmin(costs));d=[2,18][best%2];v=subset(a,d,t,z)
    out=unit(H[v],z[v+d],Q[2]) if best>=2 else fit(F[v],z[v+d])
    return lo,best,d,out,opts
class Circuit:
    def __init__(self,Y):
        self.ids=[];self.h=np.zeros_like(Y);self.model=None;self.dirty=False
    def add(self,b):
        self.ids=(self.ids+[b])[-24:];self.dirty=True
    def issue(self,X,Y,z,F,Q,stats,t):
        if len(self.ids)<2:return np.zeros((512,2))
        if self.dirty:
            self.model=refresh(self.ids,X,Y,z,F,Q,stats,self.h,t)
            self.dirty=False
        lo,best,d,out,_=self.model;sl=slice(t,t+512)
        for j,((p,q),m) in enumerate(lo):self.h[sl,j]=emit(X[sl][:,[p,q]],m)[0]
        return emit(self.h[sl],out)[0] if best>=2 else F[sl]@out
def compete(X,Y,z,R,P,dom,known,matched=False):
    Q=list(R)+[P];F=np.c_[np.ones(len(X)),X.reshape(len(X),48)]
    stats=archive(X,Y,P)
    bank=[Circuit(Y),Circuit(Y)];pool=Circuit(Y);S=np.zeros_like(Y)
    active=1;earned=False;prev=0
    for t in range(0,len(X),512):
        b=t//512;sl=slice(t,t+512)
        issued=np.stack([c.issue(X,Y,z,F,Q,stats,t) for c in bank])
        po=pool.issue(X,Y,z,F,Q,stats,t)
        ready=[i for i in range(active) if bank[i].model is not None]
        same=np.flatnonzero(dom[:t]==dom[t])[-12288:]
        sp=np.zeros_like(po)
        if len(same)>=1024:
            S[sl]=local(X,Y,R,same,t,[2*i+int(matched or dom[t]) for i in known])
            sp=far(F,S,z,R[2],same,t,dom[t],18 if matched or dom[t] else 2)[0]
        inp=min(ready,key=lambda i:np.linalg.norm(np.abs(X[t])-np.abs(X.reshape(-1,512,4,12)[bank[i].ids]).mean((0,1)))) if ready else 0
        last=prev if prev in ready else 0
        def assess(n):
            a=np.arange(18,n);a=a[np.isfinite(z[t+a,0])]
            risk=[None,None]
            for i in ready:risk[i]=np.mean((issued[i,a-bank[i].model[2]]-z[t+a])**2)
            return risk,np.mean(z[t+a]**2)
        before,_=assess(128);risk,baseline=assess(512)
        winner=min(ready,key=lambda i:before[i]) if ready else 0
        def combine(i):return np.vstack([issued[i,:128],issued[winner,128:]])
        out=np.stack([combine(inp),issued[inp],combine(last),issued[last],po,sp,np.zeros_like(po)],1)
        assign=0
        if active==2:assign=1 if len(ready)<2 else min(ready,key=lambda i:risk[i])
        elif ready:
            if earned and risk[0]>baseline:active=2;assign=1
            earned|=bool(risk[0]<baseline)
        log=dict(inp=inp,last=last,winner=winner,assign=assign,before=before,risk=risk,baseline=baseline,paths=[c.model[1] if c.model else None for c in bank+[pool]],opts=[c.model[4] if c.model else None for c in bank+[pool]])
        yield t,out,log,issued,np.stack([c.h[sl] for c in bank+[pool]]+[S[sl]])
        bank[assign].add(b);pool.add(b);prev=assign
