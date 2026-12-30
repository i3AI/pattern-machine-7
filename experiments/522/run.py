from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r522.anticipate import run_net
N=24576
def world(k,d):
    r=np.random.default_rng([522,k]);n=4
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
def masks(sign,perm):
    t=np.arange(N);pair=perm//2
    flip=sign!=np.roll(sign,1,axis=0)
    result=[]
    for i in range(3):
        a=8192*i+4096;live=(t>=a)&(t<a+4096)
        onset=flip&(live&(t>=a+24))[:,None]
        e=np.logical_or.reduce([np.roll(onset,j,axis=0) for j in range(8)])
        full=np.broadcast_to(live[:,None],(N,8));followers=full&(pair>=2)
        result.append([e[:,pair]&followers,followers,full&~followers,full])
    return result+[[u|v for u,v in zip(result[0],result[2])]]
def run(k,d):
    y,sign,perm=world(k,d);p,links,c,raw,h,sub,w,z=run_net(y[:-1],y[1:])
    events=masks(sign,perm)
    err=((p-y[1:,None])**2).transpose(0,2,1)
    cost=np.array([[err[m].mean(0) for m in a] for a in events])
    weights=np.array([[w.transpose(0,2,1)[m].mean(0) for m in a] for a in events])
    ex=[]
    for i in range(4):
        m=events[i][0]
        t,j=np.argwhere(m)[0] if i<3 else np.unravel_index(np.where(m,err[:,:,0]-err[:,:,4],-np.inf).argmax(),m.shape)
        l=t//8
        ex.append(dict(t=int(t),sensor=int(j),x=y[t],target=y[t+1],out=p[t],link=links[t],c=c[l],raw=raw[l],high=h[l],nextc=c[l+1],nextraw=raw[l+1],sub=sub[t],weights=w[t],features=z[t]))
    return dict(seed=k,d=d,cost=cost,weights=weights,samples=ex,counts=[[int(m.sum()) for m in a] for a in events],win=bool(cost[3,0,0]<cost[3,0,4]))
def estimate(rows):
    idx=np.random.default_rng([522,2]).integers(0,16,(50000,16))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    result=[]
    for i in (0,16):
        a=rows[i:i+16];c=np.array([r['cost'] for r in a]);e=np.empty((4,4,6,6,6))
        for l,m,j,b in np.ndindex(4,4,6,6):
            e[l,m,j,b]=stat(100*(1-c[:,l,m,j]/c[:,l,m,b]))
        result.append(dict(cost=c.mean(0),weights=np.mean([r['weights'] for r in a],0),counts=np.sum([r['counts'] for r in a],0),effects=e))
    return result
if __name__=='__main__':
    rows=[run(k,d) for d in range(2) for k in range(16)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

