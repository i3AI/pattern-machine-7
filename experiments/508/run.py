from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r506.timing import N,regress,schedules,apply

def world(k,f):
    r=np.random.default_rng([508,k]);patterns=.78*r.choice([-1,1],(4,8))
    visits=[];ids=[];rule=None;lengths=[]
    for half in range(2):
        n=8192;lo=96 if (half+k)%2==0 else 32
        while n:
            l=min(n,int(r.integers(lo,2*lo+1)))
            rule=int(r.integers(4)) if rule is None else (rule+int(r.integers(1,4)))%4
            visits.append((half+1)*8192-n);ids.append(rule);lengths.append(l);n-=l
    lengths[-1]+=48;coef=patterns[np.repeat(ids,lengths)]
    shifted=coef[np.maximum(0,np.arange(len(coef))-24),::-1]
    def observations(coef,digital,rng):
        if digital:
            initial=rng.choice([-1,1],8)
            x=np.vstack([initial,np.where(rng.random(coef.shape)<(1+coef)/2,1,-1)]).cumprod(0)
        else:
            x=rng.normal(size=(N+49,8));x[1:]*=np.sqrt(1-.78**2)
            for i,z in enumerate(coef):x[i+1]+=z*x[i]
        d=np.sign(x[1:]*x[:-1]);c=np.vstack([np.zeros(8),d.cumsum(0)])
        j=np.arange(1,len(c))
        return (c[j]-c[np.maximum(0,j-12)])/np.minimum(12,j)[:,None]
    return observations(coef,f,np.random.default_rng([508,k,f+1])),observations(shifted,1-f,np.random.default_rng([508,k,3+f]))
from pm7.integrated.r508.relay import links,read
def run(k,f,pair,broken):
    m,v=pair
    (first,second,direct),p,values=links(m[:N])
    remote=np.vstack([values,broken[None],np.zeros((1,N,8))])
    y=v[48:]
    out=read(v[:N],remote,y)
    cost=((out-y[:,None])**2).mean(2)
    halves=cost.reshape(2,8192,6)[[k%2,1-k%2]]
    samples=[]
    for i in [second[second>=2048][0],12288,int((cost[:,0]-cost[:,1]).argmax())]:
        h=first[first<=i];last=int(h[-1]) if len(h) else -1
        samples.append(dict(t=int(i),last=last,held=m[last] if last>=0 else np.zeros(8),middle=p[i],mTarget=m[last+12] if last>=0 else m[i+12],local=v[i],remote=remote[:,i],y=y[i],out=out[i],err=cost[i]))
    late=halves[:,2048:].mean(1)
    return dict(seed=k,family=f,first=first,second=second,direct=direct,late=late,early=halves[:,:2048].mean(1),samples=samples,
                win=bool(late[:,0].mean()<late[:,5].mean()),relay=bool(late[:,0].mean()<late[:,1].mean() ))
def estimate(rows):
    idx=np.random.default_rng([508,2]).integers(0,24,(50000,24))
    def stat(d):
        lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
        return [d.mean(),lo,hi,int((d>0).sum()),d.min(),int(d.argmin())]
    c=np.array([r['late'] for r in rows]).reshape(2,24,2,6)
    s=c.mean(2)
    gain=100*(1-s[:,:,[0]]/s)
    return dict(cost=c.mean(1),early=np.array([r['early'] for r in rows]).reshape(c.shape).mean(1),
                effects=[[stat(d) for d in a.T] for a in [*gain,gain.mean(0)]])
if __name__=='__main__':
    rows=[]
    for f in range(2):
        data=[world(k,f) for k in range(24)]
        remote=[links(m[:N])[2][0] for m,v in data]
        for k,pair in enumerate(data):rows.append(run(k,f,pair,remote[(k+2)%24]))
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
