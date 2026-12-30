from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r539.relay import collect,relay,sensory
old=importlib.import_module('experiments.538.run');parent=old.parent
def world(k,d):
    r=np.random.default_rng([539,k]);_,clean,_,b,a,_=parent.world(k)
    U=r.normal(size=(3,8,6))[:,:,:d];U/=np.linalg.norm(U,axis=2,keepdims=True)
    def spot():
        delta=(parent.grid-r.integers(28,size=2)+14)%28-14
        return .06*np.exp(-(delta**2).sum(2)/18)
    patterns=np.array([[spot()-spot() for j in range(6)] for i in range(3)])[:,:d].reshape(3,d,784)
    E=U[:,None]@patterns[None]
    y=clean.copy()
    for j,u in enumerate(b):
        i=min(j//96,2)
        for h,g in enumerate([(0,1),(1,2),(0,2)][i]):
            if h and 192<=j<240:continue
            y[4*j+1+2*h]+=a[j]*E[i,g,u].reshape(28,28)
    return y,clean,E,b,a
def run(k,d):
    y,c,E,b,a=world(k,d);m=collect(y,b,a);p,mid=relay(m)
    truth=np.stack([E[0,0],E[0,1],E[1,1],E[1,2],E[2,0]])
    P=np.concatenate([p,relay(truth)[0][:1],E[2,2:3]])
    q=np.concatenate([parent.questions(k,j)[1] for j in (103,104)])
    acts,scores,loss=old.evaluate(P,q)
    effect=((np.concatenate([P[:-1],np.zeros_like(P[:1])])-P[-1])**2).mean((1,2))
    middle=((np.concatenate([mid,np.zeros_like(mid[:1])])-E[2,1])**2).mean((1,2))
    err=[];worst=-1
    for t,inputs,out in sensory(y,k,b,a,np.stack([P[0],P[2],0*P[0]])):
        v=((out-c[t+1])**2).mean((1,2));err.append(v)
        if v[0]-v[2]>worst:
            worst=v[0]-v[2];visual=dict(t=t,prev=y[t-1],inputs=inputs,out=out,target=c[t+1],cost=v)
    samples=[dict(l=int(l),goal=q[l],choices=acts[:,l],scores=scores[:,l]) for l in [0,128,loss[0].argmax()]]
    cost=[loss.mean(1),effect,np.mean(err,0),middle]
    return dict(seed=k,d=d,cost=cost,loss=loss,err=err,visual=visual,samples=samples,x=y[960],actual=c[963],maps=P.reshape(-1,8,28,28),inputs=m.reshape(-1,8,28,28),mid=np.concatenate([mid,E[2,1:2]]).reshape(3,8,28,28),win=cost[0][0]<cost[0])
def estimate(rows):
    idx=np.random.default_rng([539,2]).integers(0,12,(50000,12))
    def stat(v):return [v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),int(sum(v>0)),v.min(),int(v.argmin())]
    c=[np.array([r['cost'][i] for r in rows if r['d']==d]) for d in (2,6) for i in range(4)]
    return dict(cost=[x.mean(0) for x in c],effects=[[stat(a-x[:,0]) for a in x.T] for x in c])
if __name__=='__main__':
    rows=[run(k,d) for d in (2,6) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
