from pathlib import Path
import json,sys,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r572.live import Live,choose
old=importlib.import_module('experiments.568.run')
def setup(k,n,j):
    x,y=old.setup(k,2*n,j)[:2]
    rng=np.random.default_rng([572,k,n])
    order=rng.permutation(3*n)
    eps=rng.normal(0,.2,(20*n,48))
    g=rng.normal(size=(20*n//12,2,8))
    goals=np.repeat(4*g/np.linalg.norm(g,axis=2,keepdims=True),12,0).reshape(-1,16)
    random=rng.integers(1,n+1,12*n)*rng.choice([-1,1],12*n)
    return x[order],y[order],eps,goals,random
from pm7.integrated.r573.memory import Memory
def play(data,n,h,mode,forced=None):
    x,y,eps,q,random=data
    u=Memory(n,mode)
    a=np.zeros(20*n+7,int);level=np.zeros(16);states=[level];probes=[];samples=[]
    panels=[np.arange(n),np.arange(n,3*n)]
    for t,g in enumerate(q if forced is None else q[:18*n+1]):
        if h<3:
            b=a[t+6]
            early=np.sign(b)*x[abs(b)-1]+eps[t-1,:32] if t else None
            late=None
            if t>=8:
                b=a[t-1]
                v=np.sign(b)*y[abs(b)-1]+eps[t-8,32:]
                late=(v[:8],v[8:] if abs(b)<=n else None)
            p=u.read(t,early,late)
        else:p=y if h==3 else np.zeros_like(y)
        if t in (12*n,12*n+8,18*n):
            probes.append(np.stack([((p[ix]-y[ix])**2).reshape(-1,2,8).mean((0,2)) for ix in panels]))
        if forced is not None and t==18*n:return np.array(probes)
        hist=a[t:t+7]
        menu=panels[int(12*n<=t<18*n)]
        action,base=choose(p,level,g,hist,menu)
        if forced is not None:action=forced[t]
        if h==4:action=0
        a[t+7]=action;i=abs(action)-1;s=np.sign(action)
        if h<3:u.issue(t,i,s)
        if t in (0,12*n-1,12*n,16*n,18*n):
            samples.append(dict(t=t,state=level,goal=g,pending=hist,action=action,early=s*u.A[i]/u.c[i] if h in (0,2) else [],earlyTarget=s*x[i],pulse=s*p[i],actual=s*y[i],out=base+s*p[i]))
        b=hist[0];level=.9*level+np.sign(b)*y[abs(b)-1];states.append(level)
    for b in a[-7:]:
        level=.9*level+np.sign(b)*y[abs(b)-1];states.append(level)
    truth=np.array(states[8:])
    for e in samples:e['truth']=truth[e['t']]
    loss=((truth-q)**2).reshape(-1,2,8).mean(2)
    spans=[(0,1),(10,12),(12,18),(16,18),(18,20),(0,20)]
    cost=[loss[n*l:n*r].mean() for l,r in spans]+[loss[12*n:18*n,1].mean(),probes[2][1,1],*np.array(probes)[:,0].ravel()]
    actions=a[7:]
    cover=[len(set(abs(actions[n*l:n*r]))-{0})/d for l,r,d in [(0,12,n),(12,18,2*n),(18,20,n)]]
    return dict(actions=actions,cost=cost,probes=probes,samples=samples,coverage=cover)
def run(k,n,j,ref):
    data=setup(k,n,j)
    paths=[play(data,n,0,h) for h in range(5)]
    np.testing.assert_array_equal(paths[1]['actions'],ref['paths'][0]['actions'])
    np.testing.assert_allclose(paths[1]['cost'],ref['paths'][0]['cost'])
    probes=np.array([play(data,n,0,h,paths[1]['actions']) for h in range(5)])
    c=np.array([p['cost'] for p in paths]).T
    c=np.vstack([c,probes[:,2,0].mean(1),probes[:,2,0].T,probes[:,2,1,1]])
    return dict(seed=k,n=n,family=j,paths=paths,common=probes,cost=c,win=[c[h,0]<c[h,1] for h in [14,2,4]])
def estimate(rows):
    draws=np.random.default_rng([573,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,2,3]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    refs=json.loads((here.parent/"572/results.json").read_text())
    rows=[run(k,n,j,refs[12*(2*j+int(n==192))+k]) for j in [0,1] for n in [48,192] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

