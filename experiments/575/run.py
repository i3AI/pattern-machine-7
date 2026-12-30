from pathlib import Path
import sys,json,importlib,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r575.move import inverse,act
old=importlib.import_module('experiments.574.run')
def setup(ref):
    n=ref['n'];k=ref['seed'];j=ref['family']
    x,y,eps,_=old.setup(k,n,j)
    p,s,groups=old.menus(n)
    units=[old.Unit(n,h,p,s) for h in (0,1)]
    a=ref['paths'][0]['actions'][:18*n]
    X=old.combo(x,p,s);Y=old.combo(y,p,s)
    w=np.zeros(16)
    for t in range(18*n+1):
        last=a[t-8] if t>=8 else 0
        if t>=8:w=.9*w+Y[last]
        for u in units:
            v=Y[last]+eps[t-8,32:] if t>=8 else np.zeros(16)
            u.read(t,a[t-1] if t else 0,X[a[t-1]]+eps[t-1,:32] if t else None,last,(v[:8],v[8:] if p[last,1]<n else None))
    cross=groups[2]
    np.testing.assert_allclose(((units[0].predict(cross)-Y[cross])**2).reshape(-1,2,8).mean((0,2)),np.array(ref['cost'])[:2,0])
    np.testing.assert_allclose(((units[1].predict(cross)[:,8:]-Y[cross,8:])**2).mean(),ref['paths'][0]['matched'])
    m,d=[u.out for u in units]
    broken=m.copy();broken[:,8:]=m[units[0].shift,8:]
    queue=old.combo(np.eye(2*n),p[a[-7:]],s[a[-7:]])
    return [m,d,broken,y,m,m,np.zeros_like(m)],w,queue
def run(ref):
    n=ref['n'];k=ref['seed']
    maps,w,queue=setup(ref);y=maps[3]
    rng=np.random.default_rng([575,k,n])
    g=rng.normal(size=(4*n//12,2,8))
    q=np.repeat(4*g/np.linalg.norm(g,axis=2,keepdims=True),12,0).reshape(-1,16)
    bank=rng.normal(size=(len(q),256,2*n));bank/=np.linalg.norm(bank,axis=2,keepdims=True)
    paths=[]
    for h,m in enumerate(maps):
        W=inverse(m) if h<4 else None
        hist=list(queue);state=w;traj=[w];out=[]
        for t,r in enumerate(q):
            base=.9**8*state+(.9**np.arange(7,0,-1))@(np.array(hist[-7:])@m)
            u=act(h,r-base,m,W,bank[t])
            out.append(base+u@m);hist.append(u)
            state=.9*state+hist[-8]@y;traj.append(state)
        for u in hist[-7:]:state=.9*state+u@y;traj.append(state)
        a=np.array(hist[7:]);truth=np.array(traj[8:]);out=np.array(out)
        loss=((truth-q)**2).reshape(-1,2,8).mean(2);eff=(a*a).sum(1)
        size=eff**2/np.maximum((a**4).sum(1),1e-30)
        cost=[loss.mean(),*loss.mean(0),loss[2*n:].mean(),eff.mean(),size.mean(),((a@(m-y))**2).mean(),((truth-out)**2).mean()]
        samples=[dict(t=t,state=traj[t],goal=q[t],pending=hist[t:t+7],action=a[t],pulse=a[t]@m,actual=a[t]@y,out=out[t],truth=truth[t]) for t in [0,2*n,int(loss.mean(1).argmax())]]
        paths.append(dict(cost=cost,samples=samples,actions=a,loss=loss))
    c=np.array([p['cost'] for p in paths]).T
    return dict(seed=k,n=n,family=ref['family'],paths=paths,cost=c,win=[c[0,0]<c[0,h] for h in (1,4,5)])

def estimate(rows):
    draws=np.random.default_rng([575,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,2,3,4,5]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(ref) for ref in json.loads((here.parent/"574/results.json").read_text())]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

