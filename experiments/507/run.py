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
    lengths[-1]+=44;coef=patterns[np.repeat(ids,lengths)]
    rng=np.random.default_rng([506,k,f+1])
    if f:
        initial=rng.choice([-1,1],8)
        x=np.vstack([initial,np.where(rng.random(coef.shape)<(1+coef)/2,1,-1)]).cumprod(0)
    else:
        x=rng.normal(size=(N+45,8));x[1:]*=np.sqrt(1-.78**2)
        for i,z in enumerate(coef):x[i+1]+=z*x[i]
    d=np.sign(x[1:]*x[:-1])
    random=np.zeros(N,bool);random[np.random.default_rng([506,k,3]).choice(N,1024,replace=False)]=True
    return x,d,np.array(visits),random

from pm7.integrated.r507.remote import remote,dense
def run(r):
    k=r['seed'];f=r['family']
    x,d,v,random=world(k,f)
    c=np.vstack([np.zeros(8),d.cumsum(0)])
    j=np.arange(1,N+45)
    m=(c[j]-c[np.maximum(0,j-12)])/np.minimum(12,j)[:,None]
    times=[np.array(r['sends'][i]) for i in (0,1,4,5)]
    out=[];select=[]
    for ix in times:
        estimates=[];diag=[]
        for h in [12,44]:
            a=remote(ix,m[ix],N,h)
            y=m[h:h+N]
            pred=np.concatenate([a,dense(a[:,1],y,h)[:,None]],1)
            loss=((pred[:,0]-y)**2).mean(1)
            diag.append([loss[:N-h].mean(),loss[ix[ix>=h]-h].mean(),int((ix>=h).sum())])
            estimates.append(pred)
        out.append(estimates);select.append(diag)
    out=np.array(out).transpose(2,0,1,3,4)
    targets=np.stack([m[12:N+12],m[44:]],1)
    err=((out-targets[:,None,:,None])**2).mean(-1)
    blocks=err.reshape(2,8192,4,2,4)[[k%2,1-k%2]]
    samples=[]
    first=times[0][times[0]>=2048][0]
    for i in [first,first+1,12288,int((err[:,0,:,0]-err[:,2,:,0]).mean(1).argmax())]:
        ids=[int(ix.searchsorted(i,side='right')) for ix in times]
        samples.append(dict(t=int(i),out=out[i],target=targets[i],err=err[i],
                            last=[int(ix[j-1]) if j else -1 for ix,j in zip(times,ids)],
                            sender=m[i],sign=d[i],x=x[i+1],prev=x[i]))
    late=blocks[:,2048:].mean(1)
    s=late.mean((0,2))
    return dict(seed=k,family=f,times=times,samples=samples,diag=select,late=late,early=blocks[:,:2048].mean(1),
                win=bool(s[0,0]<s[0,1]),fixed=bool(s[0,0]<s[2,0]))
def estimate(rows):
    idx=np.random.default_rng([507,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([r['late'] for r in rows]).reshape(2,24,2,4,2,4)
    s=c.mean((2,4))
    gain=100*(1-s[:,:,0,0,None,None]/s)
    return dict(cost=c.mean(1),early=np.array([r['early'] for r in rows]).reshape(c.shape).mean(1),
                effects=[[[stat(d) for d in v.T] for v in a.transpose(1,0,2)] for a in [*gain,gain.mean(0)]],
                diag=np.array([r['diag'] for r in rows]).reshape(2,24,4,2,3).mean(1))
if __name__=='__main__':
    rows=[run(r) for r in json.loads((here.parent/'506/results.json').read_text())]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
