from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r521.parts import predict
def world(k,n,d):
    r=np.random.default_rng([521,k,n,d])
    def order(m):
        return np.concatenate([r.permutation(familiar) for _ in range(m)])[:m]
    familiar=np.r_[0,2**np.arange(n)]
    novel=r.choice(np.setdiff1d(np.arange(2**n),familiar),10,replace=False)
    settings=np.r_[order(36),order(12),novel,r.permutation(familiar)]
    lengths=r.integers(112,161,len(settings))
    shift=lengths[:36].sum()
    age=np.concatenate([np.arange(l) for l in lengths])
    visit=np.repeat(np.arange(len(settings)),lengths)
    sign=1-2*((settings[visit,None]>>np.arange(n))&1)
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
    def links(p):return np.argsort(p)[p^1]
    early=(age>=8)&(age<32);new=(visit>=48)&(visit<58);back=visit>=58
    return obs,links(perm),links(r.permutation(2*n)),shift,[new&(age<8),new&early,new,back&early,back],settings
def run(k,n,d):
    obs,known,rand,shift,masks,settings=world(k,n,d)
    sections=[]
    for off in (shift,0):
        x=obs[off:-1];y=obs[off+1:];ms=[m[off:] for m in masks]
        p,l,records,W=predict(x,y,rand,known)
        loss=np.square(p-y[:,None]).mean(2)
        cost=np.stack([loss[m].mean(0) for m in ms])
        samples=[]
        for i in [int(np.flatnonzero(ms[j])[0]) for j in [1,3]]+[int(np.where(ms[1],loss[:,0]-loss[:,2],-np.inf).argmax())]:
            t=i//8*8;idx,link,fast=records[t]
            samples.append(dict(i=i,t=t,x=x[i],target=y[i],out=p[i],slots=idx,link=link,history=obs[off+t-8:off+t+1]))
        sections.append(dict(cost=cost,samples=samples,hit=[float((l[m]==known).mean()) for m in ms]))
    return dict(seed=k,n=n,d=d,known=known,random=rand,sections=sections,win=bool(cost[1,0]<cost[1,2]))
def estimate(rows):
    idx=np.random.default_rng([521,2]).integers(0,16,(50000,16))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    results=[]
    for i in range(0,len(rows),16):
        for j in range(2):
            a=[r['sections'][j] for r in rows[i:i+16]]
            c=np.array([u['cost'] for u in a])
            results.append(dict(cost=c.mean(0),hit=np.mean([u['hit'] for u in a],0),effects=[[stat(v) for v in (100*(1-x[:,:1]/x)).T] for x in c.transpose(1,0,2)]))
    return results
if __name__=='__main__':
    rows=[run(k,n,d) for d in range(2) for n in (4,8) for k in range(16)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
