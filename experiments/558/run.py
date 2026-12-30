from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r558.route import calibrate,route
from pm7.integrated.r556.bridge import small,pair
stable=importlib.import_module('experiments.556.run')
def world(k,d):
    Y,test,m=stable.world(k,d)
    r=np.random.default_rng([558,k,d])
    ports=np.stack([Y[2].copy() for _ in range(4)])
    ports[3]=stable.world(1000+k,d)[0][2]
    for t in range(0,1024,64):
        j=int(m[0,t])+1
        ports[j,t:t+64]=Y[2,t:t+64][:,r.permutation(16)]*r.choice([-1,1],16)
    roles=r.permutation(4)
    return Y,test,m,ports[roles],roles
def run(k,d,old):
    Y,test,m,ports,roles=world(k,d)
    ids=np.arange(1024);times=stable.times
    Z=np.stack([small(pair(y)) for y in ports])
    inv=np.argsort(roles);samples=[];values=[];scores=[];decisions=[];links=[]
    for j in (0,1):
        u=1-j
        a=m[u]&(ids%64>0)
        X=small(pair(Y[u]))
        T,ts=calibrate(np.tile(X[a],(4,1,1)),Z[:,a],ids[a]//64,1)
        for h in (1,3):
            b=m[j]&(ids%64>0)&(ids%64<64-h)
            R,rs=calibrate(Z[:,b],np.tile(Y[j,ids[b]+h],(4,1,1)),ids[b]//64,h)
            x=small(pair(test[u]))[times]
            z,p,c,s=route(x,T,R,ts,rs)
            out=np.stack([*p[c],p.mean(0),p[inv[3]],p[inv[0]],np.zeros_like(p[0]),p[inv[1:3]].mean(0)])
            target=test[j,times+h]
            v=((out-target)**2).mean(2).T
            np.testing.assert_allclose(v[:,4],np.array(old['stable'][len(values)])[:,2],atol=1e-10)
            values.append(v);scores.append([ts,rs,s]);decisions.append(c);links.append([T,R])
            for n in (0,int(np.argmax(v[:,0]-v[:,2]))):
                t=times[n]
                samples.append(dict(t=t,x=test[u,t-1:t+1],msg=z[:,n],paths=p[:,n],out=out[:,n],target=target[n]))
    cost=np.mean(values,1)
    return dict(seed=k,d=d,roles=roles,scores=scores,decisions=decisions,links=links,samples=samples,
        values=values,cost=cost,win=roles[np.array(decisions)[:,0]]==0)
def estimate(rows):
    draws=np.random.default_rng([558,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    groups=[[r for r in rows if r['d']==d] for d in (3,9)]
    c=[np.array([r['cost'][i] for r in g]) for g in groups for i in range(4)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],
        selection=[stat(np.mean([r['win'][i:i+2] for r in g],1)-.25) for g in groups for i in (0,2)])
if __name__=='__main__':
    old=json.loads((here.parent/'557/results.json').read_text())
    rows=[run(r['seed'],r['d'],r) for r in old]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

