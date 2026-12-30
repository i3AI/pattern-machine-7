from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r540.discovery import observe,fit,chain
from pm7.integrated.r539.relay import sensory
prev=importlib.import_module('experiments.539.run')
def world(k,d):
    y,c,E,b,a=prev.world(k,d)
    r=np.random.default_rng([540,k]);ids=r.permutation(16);order=r.permutation(192)
    b=b.copy();a=a.copy();a[:192]=a[order];b[:192]=ids[b[order]+8*(order//96)]
    for j in range(192):
        i,u=divmod(int(order[j]),96)
        for h in range(2):
            t=4*j+1+2*h
            y[t]=c[t]+a[j]*E[i,i+h,np.argsort(ids)[b[j]]%8].reshape(28,28)
    return y,c,E,b,a,np.argsort(ids)<8
def run(k,d):
    y,c,E,b,a,given=world(k,d)
    X,Y,Q=observe(y[:960],b[:240],a[:240]);routes,roles,dist=fit(X,Y,Q,k)
    routes.append(chain(X,Y,Q,given))
    maps,mid=map(np.array,zip(*routes))
    P=np.concatenate([maps,E[2,2:3]])
    q=np.concatenate([prev.parent.questions(k,j)[1] for j in (103,104)])
    acts,scores,loss=prev.old.evaluate(P,q)
    effect=((np.concatenate([maps,np.zeros_like(P[:1])])-P[-1])**2).mean((1,2))
    err=[];worst=-1
    for t,inputs,out in sensory(y,k,b,a,np.stack([P[0],P[1],0*P[0]])):
        v=((out-c[t+1])**2).mean((1,2));err.append(v)
        if v[0]-v[2]>worst:
            worst=v[0]-v[2];visual=dict(t=t,prev=y[t-1],inputs=inputs,out=out,target=c[t+1],cost=v)
    samples=[dict(l=int(l),goal=q[l],choices=acts[:,l],scores=scores[:,l]) for l in [0,128,loss[0].argmax()]]
    cost=[loss.mean(1),effect,np.mean(err,0),np.r_[(roles!=given).mean(1),.5]]
    return dict(seed=k,d=d,cost=cost,loss=loss,err=err,visual=visual,samples=samples,x=y[960],actual=c[963],maps=P.reshape(-1,8,28,28),
        pair=np.stack([X,Y]).reshape(2,16,28,28),query=Q.reshape(8,28,28),given=given,roles=roles,dist=dist,
        mid=np.concatenate([mid,E[2,1:2]]).reshape(-1,8,28,28),win=cost[0][0]<cost[0])
def estimate(rows):
    idx=np.random.default_rng([540,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (2,6) for i in range(4)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c])
if __name__=='__main__':
    rows=[run(k,d) for d in (2,6) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
