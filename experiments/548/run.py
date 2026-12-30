from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r548.state import *
from pm7.integrated.r546.unit import control
prev=importlib.import_module('experiments.541.run')
i,j=np.indices((28,28))
masks=[((i%2==0)&(j%2==0)).ravel(),(j<7).ravel()]
def world(k,d):
    _,args=prev.inputs(k,d)
    _,E,bg,q=args[:4]
    events=list(control(*args))
    ids=np.array([e[1][1] for e in events])
    y=np.stack([e[5][1] for e in events])-bg[:,0]
    hits=np.array([e[2][1]@g for e,g in zip(events,q)])
    r=np.random.default_rng([548,k])
    sh=r.integers(16,size=384)
    initial,B=discover(ids,y,sh)
    B=np.concatenate([B,[subspace(r.normal(size=(4,784))),subspace(E)]])
    change=r.permutation(8);signs=r.choice([-1,1],size=8)
    a=r.integers(16,size=192)
    points=r.integers(28,size=(192,1,1,2))
    box=(((prev.old.prev.parent.grid-points)%28)<7).all(-1).astype(float)
    goals=(box-np.roll(box,14,2)).reshape(192,-1)/49
    state=events[-1][2][1]
    truth=[]
    for delta in keys[a]@(E[change]*signs[:,None]):
        state=.8*state+delta;truth.append(state)
    truth=np.array(truth)
    obs=truth+bg[:192,1]-bg[:192,0]
    return B,initial,y[-1],a,obs,truth,goals,ids,hits
def run(k,d,old):
    B,initial,last,a,obs,truth,goals,ids,hits=world(k,d)
    np.testing.assert_array_equal(ids,np.array(old['acts'])[:,1])
    np.testing.assert_allclose(hits,np.array(old['hits'])[:,1],atol=1e-12)
    costs=[];samples=[];values=[]
    for mask in masks:
        events=list(track(B,initial,last,mask,a,obs[:,mask]))
        out=np.stack([e[0] for e in events])
        diff=(out-truth[:,None])*(~mask)
        v=np.stack([(diff**2).sum(2)/sum(~mask),((diff*goals[:,None]).sum(2))**2],1)
        values.append(v)
        for g in [v[:16],v[-96:]]:costs.extend(g.mean(0))
        for t in [0,160,int(np.argmax(v[:,0,0]))]:
            _,prior,post=events[t]
            samples.append(dict(t=t,x=(obs[t]*mask).reshape(28,28),out=out[t].reshape(-1,28,28),target=truth[t].reshape(28,28),
                q=goals[t].reshape(28,28),prior=prior,post=post))
    return dict(seed=k,d=d,acts=a,hits=hits,values=values,cost=costs,samples=samples,win=[costs[i][0]<costs[i][-1] for i in (2,6)])
def estimate(rows):
    draws=np.random.default_rng([548,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (2,6) for i in range(8)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],raw=[[stat(a-x[:,1]) for a in x.T] for x in c],oracle=[stat(x[:,-1]-x[:,4]) for x in c])
if __name__=='__main__':
    old=json.loads((here.parent/'546/results.json').read_text())
    rows=[run(r['seed'],r['d'],r) for r in old]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

