from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r506.timing import N,regress,schedules,apply

def world(k,f):
    r=np.random.default_rng([506,k]);patterns=.78*r.choice([-1,1],(4,8))
    visits=[];ids=[];rule=None;lengths=[]
    for half in range(2):
        n=8192;lo=96 if (half+k)%2==0 else 32
        while n:
            l=min(n,int(r.integers(lo,2*lo+1)))
            rule=int(r.integers(4)) if rule is None else (rule+int(r.integers(1,4)))%4
            visits.append((half+1)*8192-n);ids.append(rule);lengths.append(l);n-=l
    lengths[-1]+=40;coef=patterns[np.repeat(ids,lengths)]
    rng=np.random.default_rng([506,k,f+1])
    if f:
        initial=rng.choice([-1,1],8)
        x=np.vstack([initial,np.where(rng.random(coef.shape)<(1+coef)/2,1,-1)]).cumprod(0)
    else:
        x=rng.normal(size=(N+41,8));x[1:]*=np.sqrt(1-.78**2)
        for i,z in enumerate(coef):x[i+1]+=z*x[i]
    d=np.sign(x[1:]*x[:-1])
    random=np.zeros(N,bool);random[np.random.default_rng([506,k,3]).choice(N,1024,replace=False)]=True
    return x,d,np.array(visits),random

def features(d):
    c=np.vstack([np.zeros(8),d.cumsum(0)])
    i=np.arange(1,N+1)
    m=(c[i]-c[np.maximum(0,i-12)])/np.minimum(i,12)[:,None]
    return m,np.stack([(c[i+h]-c[i+h-8])/8 for h in [8,40]],1)

def run(k,f):
    x,d,v,random=world(k,f)
    m,y=features(d);W=regress(m[:,None],y)
    sends,scores,cut=schedules(m,d,W,v,random)
    held,out=apply(m,sends,y)
    cost=((out-y[:,None])**2).mean(3)
    heads=np.einsum('bti,bhij->bthj',m.reshape(-1,8,8),W[:,0,:,1:,:])+W[:,None,0,:,0,:]
    first=np.flatnonzero(sends[:,0]&(np.arange(N)>=2048))[0]
    samples=[]
    for i in [first,first+1,12288,(cost[:,0]-cost[:,4]).mean(1).argmax()]:
        samples.append(dict(t=int(i),x=x[i+1],prior=x[i],m=m[i],score=scores[i],cut=cut[i],
                    sent=sends[i].astype(int),sender=heads.reshape(N,2,8)[i],held=held[i],out=out[i],y=y[i],err=cost[i]))
    order=[k%2,1-k%2]
    late=cost.reshape(2,8192,8,2)[order,2048:].mean(1)
    return dict(seed=k,family=f,samples=samples,visits=v,sends=[np.flatnonzero(s).tolist() for s in sends.T if s.sum()!=N],
                count=sends.reshape(2,8192,8)[order].sum(1),late=late,early=cost.reshape(2,8192,8,2)[order,:2048].mean(1),
                all=cost.mean(0),win=bool(late[:,0].mean()<late[:,4].mean()),change=bool(late[:,1].mean()<late[:,4].mean()))

def estimate(rows):
    c=np.array([r['late'] for r in rows]).reshape(2,24,2,8,2)
    idx=np.random.default_rng([506,4]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    s=c.mean((2,4))
    gains=100*(1-s[:,:,:2,None]/s[:,:,None,:])
    return dict(mean=c.mean(1),early=np.array([r['early'] for r in rows]).reshape(c.shape).mean(1),
                count=np.array([r['count'] for r in rows]).reshape(2,24,2,8).mean(1),
                effects=[[[stat(d) for d in a.T] for a in b.transpose(1,0,2)] for b in [*gains,gains.mean(0)]])
if __name__=='__main__':
    rows=[run(k,f) for f in range(2) for k in range(24)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
