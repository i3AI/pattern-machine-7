from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r550.stream import encode,probe
from pm7.integrated.r548.state import subspace,keys
old=importlib.import_module('experiments.548.run')
m=old.masks[0]
def inputs(k,d):
    args=old.prev.inputs(k,d)[1]
    events=list(old.control(*args))
    ids=np.array([e[1][1] for e in events])
    obs=np.stack([e[5][1] for e in events])-args[2][:,0]
    truth=np.stack([e[2][1] for e in events])
    r=np.random.default_rng([550,k])
    random=r.integers(16,size=384)
    bases=np.stack([subspace(r.normal(size=(4,784))),subspace(args[1])])
    points=r.integers(28,size=(384,1,1,2))
    box=(((old.prev.old.prev.parent.grid-points)%28)<7).all(-1).astype(float)
    q=(box-np.roll(box,14,2)).reshape(384,-1)/49
    return ids,obs,truth,random,bases,q
periods=[slice(0,128),slice(128,192),slice(192,None),slice(None)]
def run(k,d,original):
    ids,y,truth,r,bases,q=inputs(k,d)
    np.testing.assert_array_equal(ids,np.array(original['acts'])[:,1])
    means=np.zeros((16,784));counts=np.zeros(16)
    v=[];samples=[];worst=-1
    for t,(B,x) in enumerate(encode(ids,y,r)):
        if t>=64:
            H=np.concatenate([previous,[fixed],bases,[subspace(means)]])
        previous=B.copy()
        j=ids[t]%8+8*(t//192);counts[j]+=1
        means[j]+=((1 if ids[t]<8 else -1)*x[1]-means[j])/counts[j]
        if t==63:fixed=B[0].copy()
        if t:prior_signals=signals
        signals=x
        if t<64:continue
        out,c=probe(H,m,y[t,m])
        patch=y[t,m].reshape(14,14).repeat(2,0).repeat(2,1)
        p=np.vstack([out,patch.ravel(),np.zeros(784)])
        diff=(p-truth[t])*(~m)
        v.append(np.stack([(diff**2).sum(1)/sum(~m),(diff@q[t])**2]))
        score=v[-1][1,0]-v[-1][1,-1]
        if t in (64,192,320) or score>worst:
            e=dict(t=t,x=prior_signals.reshape(-1,28,28),obs=(y[t]*m).reshape(28,28),out=p.reshape(-1,28,28),q=q[t].reshape(28,28),target=truth[t].reshape(28,28),code=c)
            if t in (64,192,320):samples.append(e)
            if score>worst:worst=score;fail=e
    v=np.array(v);cost=[z for g in periods for z in v[g].mean(0)]
    return dict(seed=k,d=d,acts=ids,values=v,cost=cost,samples=samples+[fail],win=[cost[j][0]<cost[j][-1] for j in (6,7)])
def estimate(rows):
    draws=np.random.default_rng([550,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (2,6) for i in range(8)]
    s=dict(cost=[x.mean(0) for x in c])
    for j,name in [(0,'effects'),(1,'raw'),(6,'grouped')]:s[name]=[[stat(a-x[:,j]) for a in x.T] for x in c]
    return s
if __name__=='__main__':
    original=json.loads((here.parent/'546/results.json').read_text())
    rows=[run(r['seed'],r['d'],r) for r in original]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

