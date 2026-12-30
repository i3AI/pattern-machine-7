from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r523.look import look
N=24576
def world(k,d):
    r=np.random.default_rng([523,k]);n=4
    v=np.cumprod(np.where(r.random((N+24,n))<1/96,-1,1),axis=0)
    sign=v[24:].copy()
    for lo in (0,16384):sign[lo:lo+8192,2:]=v[lo:lo+8192,:2]
    age=np.arange(N)
    y=r.normal(size=(len(age)+1,n,2))
    if d:y[0]=np.sign(y[0]);y[1:]=np.where(y[1:]<-1.0364333894937898,-1,1)
    else:y[1:]*=np.sqrt(1-.85**2)
    c=.85*np.cos(.9);s=.85*np.sin(.9)
    for i,a in enumerate(sign):
        u,v=y[i].T
        if d:
            y[i+1,:,0]*=-a*v;y[i+1,:,1]*=a*u
        else:
            y[i+1,:,0]+=c*u-s*a*v;y[i+1,:,1]+=c*v+s*a*u
    perm=r.permutation(2*n);obs=y.reshape(len(y),2*n)[:,perm]
    return obs,sign,perm
def data(k,d):
    y=world(k,d)[0]
    r=np.random.default_rng([523,k,1])
    obs=y*np.where(r.random(y.shape)<.12,-1,1) if d else y+r.normal(0,.55,y.shape)
    return obs,y[1:]
def run(k,d):
    obs,y=data(k,d)
    cost,A,scores,X,order,reserve,E=look(obs,y,k)
    f,b,c,h,sub,w,z,links=E
    t=np.arange(N);m=t%8192>=4096;ms=[m,*[m&(t//8192==i) for i in range(3)],t<512]
    means=np.stack([cost[a].mean(0) for a in ms])
    ex=[]
    for i in [int(np.flatnonzero(m&(A[:,0]!=A[:,1]))[0]) if np.any(m&(A[:,0]!=A[:,1])) else 4100,12500,21600,int(np.where(m,cost[:,0]-cost[:,7],-np.inf).argmax())]:
        l=i//8
        ex.append(dict(t=i,prev=obs[i],obs=obs[i+1],target=y[i],act=A[i],scores=scores[i],features=X[i],cost=cost[i],random=bool(reserve[i]),order=order[i],fast=f[i],ret=b[i],code=c[l],high=h[l],nextc=c[l+1] if l+1<len(c) else None,sub=sub[i],w=w[i],z=z[i],link=links[i]))
    return dict(seed=k,d=d,cost=means,diff=[(A[a]!=A[a,0:1]).mean(0) for a in ms],samples=ex,win=bool(means[0,0]<means[0,1]))
def estimate(rows):
    idx=np.random.default_rng([523,2]).integers(0,16,(50000,16))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    result=[]
    for i in (0,16):
        a=rows[i:i+16];c=np.array([r['cost'] for r in a]);e=np.empty((5,9,9,6))
        for l,j,b in np.ndindex(5,9,9):
            e[l,j,b]=stat(100*(1-c[:,l,j]/c[:,l,b]))
        result.append(dict(cost=c.mean(0),diff=np.mean([r['diff'] for r in a],0),effects=e))
    return result
if __name__=='__main__':
    rows=[run(k,d) for d in range(2) for k in range(16)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))


