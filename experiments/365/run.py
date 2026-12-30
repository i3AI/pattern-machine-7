from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.lookahead_v1 import A,Reader

def advance(x,v,a):
    c,s=np.cos(.18),np.sin(.18)
    v=.91*v@np.array([[c,s],[-s,c]])+.3*a
    return x+v,v
def features(p,x,a):
    return np.concatenate([p,x,np.ones_like(x[...,:1]),a],axis=-1)
def run(seed):
    g=np.random.default_rng(seed);n=2048
    def start():
        x=g.normal(0,.35,(n,2));v=g.normal(0,.15,(n,2))
        return x,v,x-v+g.normal(0,.04,x.shape),x+g.normal(0,.04,x.shape)
    x,v,p,q=start()
    a=A[g.integers(9,size=n)]
    launch=features(p,q,a)
    one=Reader();far=Reader();roll=Reader()
    for t in range(8):
        x,v=advance(x,v,a)
        e=g.normal(0,.01,x.shape);x+=e;v+=e
        y=x+g.normal(0,.04,x.shape)
        roll.update(features(p,q,a),y)
        if t==0:one.update(launch,y)
        if t==7:far.update(launch,y)
        p,q=q,y;a=np.zeros_like(a)
    assert one.n==far.n==2048 and roll.n==16384
    x,v,p,q=start()
    angle=g.uniform(0,2*np.pi,n)
    goal=1.5*np.stack([np.cos(angle),np.sin(angle)],1)
    a=np.broadcast_to(A,(n,9,2))
    P,Q=[np.broadcast_to(t[:,None],a.shape) for t in (p,q)]
    ft=features(P,Q,a)
    forecasts=[far.predict(ft)]
    actual=x[:,None];vel=v[:,None]
    z=actual;w=vel
    for t in range(8):
        command=a if not t else np.zeros_like(a)
        P,Q=Q,roll.predict(features(P,Q,command))
        z,w=advance(z,w,command)
        if t==0:near=z
    forecasts.extend([Q,one.predict(ft),z])
    pred=np.stack(forecasts,1)
    choices=np.column_stack([((pred-goal[:,None,None])**2).sum(-1).argmin(2),np.zeros(n,int)])
    for t in range(8):
        actual,vel=advance(actual,vel,a if not t else 0)
        e=g.normal(0,.01,(n,1,2))
        actual+=e;vel+=e
    assert np.allclose(actual-z,(actual-z)[:,:1])
    cost=((actual-goal[:,None])**2).sum(-1)
    loss=cost[np.arange(n)[:,None],choices]
    regret=loss-cost.min(1,keepdims=True)
    metrics=np.stack([loss.mean(0),regret.mean(0),(loss<=.25).mean(0),((A[choices]**2).sum(2)).mean(0)],1)
    error=((pred-np.stack([z,z,near,z],1))**2).sum(-1).mean((0,2))
    examples=[]
    for i in [0,regret[:,0].argmax(),(loss[:,2]-loss[:,0]).argmax(),(loss[:,1]-loss[:,0]).argmax()]:
        examples.append(dict(i=i,x=x[i],v=v[i],history=[p[i],q[i]],goal=goal[i],pred=pred[i],choice=choices[i],near=near[i],land=actual[i],loss=loss[i],regret=regret[i]))
    d,r,i,k,b=metrics[:,0]
    gates=[[m<=.8*i,m<=.8*b,m<=1.5*k+.05] for m in (d,r)]
    return dict(seed=seed,score=metrics,error=error,examples=examples,gates=gates,passes=bool(all(gates[0])),roll=bool(all(gates[1])),advantage=bool(all(gates[0]) and d<=.9*r and metrics[0,1]<=.9*metrics[1,1]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(36500,36520)],default=lambda x:x.tolist(),allow_nan=False))
