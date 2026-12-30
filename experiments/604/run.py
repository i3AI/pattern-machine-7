from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r604.history import predict
src=importlib.import_module('experiments.603.run')
def bank(k):
    z,tag,_=src.world(k);models=[];starts=[]
    for t,(_,h,_,_) in enumerate(src.stream(z,tag)):
        starts.append(h[3])
        if t==47:break
    ids=np.repeat(starts,12,0);assert set(ids.ravel())=={0,1,2}
    for i in range(3):
        a=z[:576][ids==i];b=z[1:577][ids==i]
        models.append(np.linalg.solve(np.eye(8)+a.T@a,a.T@b))
    return np.array(models)
def data(k,m):
    r=np.random.default_rng([604,k,m]);g=np.random.default_rng([603,k])
    maps=np.stack([np.linalg.qr(g.normal(size=(8,8)))[0] for _ in range(3)])
    x=[r.normal(size=(8,8))];cur=r.integers(3,size=8);prev=(cur+r.integers(1,3,size=8))%3
    noise=r.normal(size=(2048,8,8));u,v=r.random((2,2048,8))
    q=r.normal(size=(2048,8,8,8));q/=np.linalg.norm(q,axis=-1,keepdims=True)
    tags=[];oracle=[];age=np.zeros(8,int)
    for t in range(2048):
        tags.append(cur)
        x.append(.98*np.einsum('ij,ijk->ik',x[-1],maps[cur])+np.sqrt(1-.98**2)*noise[t])
        prob=np.full(8,.125) if m else (age+1==np.where((cur-prev)%3==1,4,12)).astype(float)
        a=np.eye(3)[cur];oracle.append(a+prob[:,None]*(.5-1.5*a))
        switch=u[t]<prob
        prev=np.where(switch,cur,prev);cur=np.where(switch,(cur+1+(v[t]>.5))%3,cur)
        age=np.where(switch,0,age+1)
    return np.array(x),np.array(tags),np.array(oracle),q
def run(k):
    W=bank(k);loss=[];weights=[];cost=[];samples=[];counts=[]
    for m in range(2):
        z,tags,oracle,q=data(k,m);states=list(predict(z,W))[1020:]
        probs=np.stack([p for p,w,h in states])
        probs=np.concatenate((probs,oracle[1023:-1,None]),1)
        a=z[1024:-1];y=z[1025:];q=q[1024:]
        pred=np.einsum('tmik,tij,kjd->tmid',probs,a,W,optimize=True)
        pick=np.einsum('tisd,tmid->tmis',q,pred).argmax(-1)
        true=np.einsum('tisd,tid->tis',q,y)
        err=((pred-y[:,None])**2).mean(-1)
        regret=true.max(-1)[:,None]-np.take_along_axis(true[:,None],pick[...,None],axis=-1)[...,0]
        values=np.stack([err,regret],-1).transpose(0,2,3,1)
        change=tags[1024:]!=tags[1023:-1]
        weights.append(np.stack([w for p,w,h in states]));counts.append(change.sum())
        loss.append(values.mean(1))
        for mask in [np.ones_like(change),change,~change]:
            cost.append(values[mask].mean(0))
            for v in [-np.arange(change.size).reshape(change.shape),err[:,0]-err[:,7]]:
                t,i=np.unravel_index(np.where(mask,v,-np.inf).argmax(),change.shape)
                samples.append(dict(t=t+1024,site=i,x=a[t,i],target=y[t,i],prob=probs[t,:,i],pred=pred[t,:,i],pick=pick[t,:,i],true=true[t,i],context=np.array(states[t][2])[:,i],weights=weights[-1][t],actual=tags[1024+t,i],options=a[t,i]@W))
    cost=np.stack(cost)
    return dict(seed=k,cost=cost,loss=loss,weights=weights,counts=counts,samples=samples,win=[cost[i,0,0]<cost[i,0,j] for i in (0,1) for j in (1,2)])

def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([604,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,3,7]:
        v=a-a[...,[j]]
        def band(x):return np.quantile(x[d].mean(1),[.025,.975],axis=0)
        lo,hi=np.stack([band(u) for u in v.transpose(1,0,2,3)],1)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
