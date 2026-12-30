from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r586.pair import Pair,features
def world(k,n,c):
    r=np.random.default_rng([586,k,n]);z=r.normal(size=(2*n,4));W=r.normal(size=(24,4))
    if not c:W[8:]=0
    W/=np.sqrt(24 if c else 8)
    fixed=r.normal(size=z.shape)
    offsets=r.permutation(n)
    a=np.arange(n)
    allpairs=np.array([np.c_[a,n+(a+b)%n] for b in offsets]).reshape(-1,2)
    old=r.permutation(allpairs[:8*n])
    def menus(p):return np.array([p[r.choice(len(p),16,replace=False)] for _ in range(n)])
    first=menus(old);new=menus(allpairs[8*n:])
    g=r.normal(size=(2*n,4))
    return z,W,fixed,old,np.concatenate([first,new,first]),np.concatenate([g,g[:n]]),r.normal(0,.25,(11*n,2,4)),r.normal(0,.1,(11*n,4))
def run(k,n,c):
    z,W,fixed,old,menus,g,noise,eps=world(k,n,c)
    models=[Pair(n,i,fixed) for i in range(5)]
    actions=[];pending={};reg=[];samples={};match=[]
    for t in range(11*n):
        a=t-8*n
        for i,m in enumerate(models):
            if t:
                ij=actions[-1][i];m.local(ij,z[ij]+noise[t-1])
            if t>=6:m.delayed(*pending.pop((i,t-6)))
        if not a:
            test=menus[n:2*n].reshape(-1,2);truth=features(z[test])@W
            match=[np.mean((m.predict(test)[0]-truth)**2) for m in models]+[0.]
        p=old[t:t+1] if a<0 else menus[a];y=features(z[p])@W
        preds=[];codes=[];choices=[];d=4 if n<=a<2*n else 2
        for i,m in enumerate(models):
            out,x,h=m.predict(p)
            j=0 if a<0 else np.mean((out[:,:d]-g[a,:d])**2,1).argmin()
            pending[i,t]=(x[j],y[j]+eps[t])
            preds.append(out);codes.append(h);choices.append(j)
        if a>=0:
            dist=np.mean((y[:,:d]-g[a,:d])**2,1);choices.append(dist.argmin())
            regret=dist[choices]-dist.min();reg.append(regret)
            for b in [0,1]:
                key=(a//n,b)
                if key not in samples or (b and regret[0]>samples[key]['regret'][0]):
                    samples[key]=dict(t=t,menu=p,goal=g[a],dims=d,actual=y,preds=preds+[y],codes=codes,choices=choices,regret=regret)
        actions.append(p[choices])
    cost=np.vstack([np.array(reg).reshape(3,n,6).mean(1),match])
    return dict(seed=k,n=n,c=c,cost=cost,reg=reg,actions=actions[8*n:],samples=[samples[j,b] for j in range(3) for b in range(2)],win=[cost[1,0]<cost[1,j] for j in [1,3,4]])
def estimate(rows):
    draws=np.random.default_rng([586,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,n,c) for c in (0,1) for n in (32,128) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

