from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r541.control import play,streams
old=importlib.import_module('experiments.540.run')
def inputs(k,d):
    y,c,E,b,a,_=old.world(k,d)
    init=old.fit(*old.observe(y[:960],b,a),k)[0][0][0]
    r=np.random.default_rng([541,k])
    points=r.integers(28,size=(48,1,1,2))
    q=(((old.prev.parent.grid-points)%28)<7).all(-1).astype(float)
    goals=np.repeat((q-np.roll(q,14,2)).reshape(48,-1)/49,8,0)
    return y[:960],(init,E[2,2],c[384:].reshape(384,2,-1),goals,r.integers(16,size=384),r.random(384)<.2,np.where(np.arange(384)<192,1,-1))
def run(k,d):
    prefix,args=inputs(k,d);bg,goals=args[2:4]
    events=list(play(*args))
    acts=np.stack([e[1] for e in events])
    hits=np.array([e[2]@goals[e[0]] for e in events])
    loss=(hits-.04)**2
    times=[0,120,192,200,360,int(loss[:,0].argmax())]
    examples=[]
    for t in times:
        _,ids,state,prev,pred,display=events[t]
        examples.append(dict(t=t,goal=goals[t].reshape(28,28),reference=bg[t,0].reshape(28,28),previous=prev.reshape(-1,28,28),forecast=pred.reshape(-1,28,28),actual=state.reshape(-1,28,28),display=display.reshape(-1,28,28)))
    idx,x,out,target=streams(prefix,bg,np.stack([e[5][0] for e in events]),np.stack([e[4][0] for e in events]),k)
    err=((out-target[:,None])**2).mean((2,3))
    visual=[];vc=[]
    for i in range(2):
        sel=np.where((idx//96+k)%2==i)[0]
        vc.append(err[sel].mean(0))
        l=sel[np.argmax((err[sel,0]-err[sel,1]))]
        visual.append(dict(t=int(idx[l]),x=x[l],out=out[l],target=target[l],cost=err[l]))
    periods=[slice(0,16),slice(96,192),slice(192,208),slice(288,384),slice(0,192),slice(192,384)]
    cost=[loss[s].mean(0) for s in periods]+vc
    coverage=[[len(set(a[a!=16]%8)) for a in acts[s].T] for s in periods]
    return dict(seed=k,d=d,acts=acts,hits=hits,err=err,cost=cost,coverage=coverage,examples=examples,visual=visual,win=[cost[0][0]<cost[0][2],cost[3][0]<cost[3][1]])
def estimate(rows):
    idx=np.random.default_rng([541,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (2,6) for i in range(8)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c],coverage=[np.mean([r['coverage'] for r in rows if r['d']==d],0) for d in (2,6)])
if __name__=='__main__':
    rows=[run(k,d) for d in (2,6) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
