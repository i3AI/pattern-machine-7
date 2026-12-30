from pathlib import Path
import json,sys,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r574.compound import Unit,menus,combo
old=importlib.import_module('experiments.572.run')
def setup(k,n,j):
    x,y=old.setup(k,n,j)[:2]
    rng=np.random.default_rng([574,k,n])
    eps=rng.normal(0,.2,(22*n,48))
    g=rng.normal(size=(22*n//12,2,8))
    q=np.repeat(4*g/np.linalg.norm(g,axis=2,keepdims=True),12,0).reshape(-1,16)
    return x[:2*n],y[:2*n],eps,q
def play(n,h,data,menu):
    x,y,eps,q=data;p,s,groups=menu
    X=combo(x,p,s);Y=combo(y,p,s)
    a=np.zeros(len(q),int);w=np.zeros(16);states=[w];samples=[];checks=[]
    units=[Unit(n,l,p,s) for l in ([0,1] if h==0 else [h] if h!=4 else [])]
    predict=units[0].predict if units else lambda ids:Y[ids]
    for t,g in enumerate(q):
        first=a[t-1];last=a[t-8]
        v=Y[last]+eps[t-8,32:] if t>=8 else np.zeros(16)
        for u in units:
            u.read(t,first,X[first]+eps[t-1,:32] if t else None,last,(v[:8],v[8:] if p[last,1]<n else None))
        ix=groups[0 if t<12*n or t>=20*n else 1 if t<18*n else 2]
        if t in (18*n,20*n):
            checks.extend(((predict(ix)-Y[ix])**2).reshape(-1,2,8).mean((0,2)))
            if t==18*n and h==0:matched=((units[1].predict(ix)[:,8:]-Y[ix,8:])**2).mean()
        prev=a[max(0,t-7):t]
        base=.9**8*w+(.9**np.arange(len(prev),0,-1))@predict(prev)
        pred=predict(ix)
        b=np.square(pred+base-g).sum(1).argmin()
        z=ix[b];a[t]=z
        if t in (12*n-1,18*n,19*n,20*n):
            samples.append(dict(t=t,state=w,pending=prev.tolist(),goal=g,action=(p[z]+1)*s[z],early=combo(units[0].B,p[z],s[z]) if h in [0,3] else [],earlyTarget=X[z],pulse=pred[b],actual=Y[z],out=base+pred[b]))
        w=.9*w+(Y[a[t-7]] if t>=7 else 0);states.append(w)
    for z in a[-7:]:w=.9*w+Y[z];states.append(w)
    truth=np.array(states[8:])
    for e in samples:e['truth']=truth[e['t']]
    loss=((truth-q)**2).reshape(-1,2,8).mean(2)
    cost=[*checks,*[loss[n*l:n*r].mean() for l,r in [(10,12),(12,18),(18,20),(20,22),(0,22)]],loss[18*n:20*n,1].mean()]
    return dict(actions=a,cost=cost,samples=samples,matched=matched if h==0 else None)
def run(k,n,j):
    data=setup(k,n,j);menu=menus(n)
    paths=[play(n,h,data,menu) for h in range(5)]
    c=np.array([p['cost'] for p in paths]).T
    return dict(seed=k,n=n,family=j,paths=paths,cost=c,win=[c[6,0]<c[6,l] for l in [1,2,3]])

def estimate(rows):
    draws=np.random.default_rng([574,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,2,3,4]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        v=np.array([r["paths"][0]["matched"]-r["cost"][1][0] for r in group])
        matched=[v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
        out.append(dict(cost=a.mean(0),effects=effects,matched=matched))
    return out
if __name__=='__main__':
    rows=[run(k,n,j) for j in [0,1] for n in [12,48] for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

