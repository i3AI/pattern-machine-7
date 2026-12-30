from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r542.reciprocal import runloop,unit
prev=importlib.import_module('experiments.541.run')
flags=[(True,True),(False,True),(True,False),(False,False)]
def run(k,d):
    pre,args=prev.inputs(k,d);bg,goals=args[2:4]
    runs=[list(runloop(k,pre,args,*f)) for f in flags]
    acts=np.array([[v[0] for v in r] for r in runs]).T
    prior,pred,state,display,est,x,future=np.array([[v[1:] for v in r] for r in runs]).transpose(2,1,0,3)
    hits=(state*goals[:,None]).sum(2);loss=(hits-.04)**2
    clean=np.array([f.ravel() for f,_,_ in unit(np.concatenate([pre,bg.reshape(-1,28,28)]),1,1,k,0)])[960:]
    idx=np.flatnonzero(np.arange(384)%12!=11)
    vis=np.column_stack([((future[idx]-bg[idx+1,0,None])**2).mean(2),((clean[2*idx+1]-bg[idx+1,0])**2).mean(1)])
    early=np.column_stack([((prior-bg[:,1,None])**2).mean(2),((clean[::2]-bg[:,1])**2).mean(1)])
    error=((est-state)**2).mean(2)
    ids=np.arange(384)
    cost=[loss[r].mean(0) for r in (slice(None),slice(16),slice(96,192),slice(192,208),slice(288,None),slice(192,None))]
    for values,t in [(vis,idx),(early,ids),(error,ids)]:
        cost.extend(values[(t//96+k)%2==i].mean(0) for i in (0,1))
    times=[0,120,192,200,360,int(idx[np.argmax(loss[idx,0])])]
    samples=[]
    for t in times:
        e={key:a[t].reshape(-1,28,28) for key,a in dict(prior=prior,pred=pred,actual=state,display=display,est=est,x=x,out=future).items()}
        samples.append(dict(t=t,goal=goals[t].reshape(28,28),ref=bg[t,0].reshape(28,28),movie=bg[t,1].reshape(28,28),target=bg[t+1,0].reshape(28,28),clean=clean[2*t:2*t+2].reshape(2,28,28),**e))
    return dict(seed=k,d=d,cost=cost,acts=acts,hits=hits,vis=vis,early=early,error=error,examples=samples,win=[cost[0][0]<cost[0][1],cost[0][0]<cost[0][2]])
def estimate(rows):
    idx=np.random.default_rng([542,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (2,6) for i in range(12)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c])
if __name__=='__main__':
    rows=[run(k,d) for d in (2,6) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
