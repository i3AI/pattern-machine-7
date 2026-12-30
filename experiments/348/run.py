from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.phase_v1 import Phase
from pm7.conditional_v1 import Reader,bind,traces
from pm7.reconcile_v1 import Receiver

def circle(x):return np.stack([np.cos(x),np.sin(x)],-1)
def world(seed):
    g=np.random.default_rng(seed)
    rng=np.random.default_rng([seed,348])
    n=4096+32768
    flip=np.r_[np.zeros(4096,bool),rng.random(n-4096)<1/128]
    age=np.arange(n)-np.maximum.accumulate(np.where(flip,np.arange(n),0))
    d=(-1)**(seed%2+flip.cumsum())
    delta=g.normal(size=(n,4))
    delta[:,:2]+=d[:,None]*[.8,-1.1]
    delta[:,2:]=delta[:,2:]*.035+g.normal(0,.38,(n,1))+d[:,None]*[.245,.175]
    a,b,u,v=(g.uniform(0,2*np.pi,4)+delta.cumsum(0)).T
    x=circle(np.stack([a+u,a,b+v,b],1)).reshape(n,8)@np.linalg.qr(g.normal(size=(8,8)))[0]+g.normal(0,.025,(n,8))
    clean=d[:,None]*circle(u-v)
    y=clean+g.normal(0,.05,(n,2))
    q=rng.integers(2,size=n)
    sd=np.where(q,.55,.14)
    gauge=clean+rng.normal(size=(n,2))*sd[:,None]
    assert abs(np.corrcoef((y-clean).ravel(),((gauge-clean)/sd[:,None]).ravel())[0,1])<.025
    return x,y,q,sd,gauge,age

def predict(x,y,q,sd,gauge,stop):
    lo=Phase(x[:4096],4)
    hi=Phase(lo.read(x[:4096]),2)
    model=Reader();rec=Receiver()
    p=np.zeros((stop,6,2));w=np.zeros((stop,3));k=np.zeros(stop,int)
    z=np.empty((stop,87))
    last=4096
    for b in range(4096,stop,256):
        if b>4096:
            tr=slice(last,b-6)
            assert tr.stop-1+6<b
            model.update(z[tr],y[tr])
            if b-6>4352:
                i=slice(max(last,4352),b-6)
                rec.update(p[i,0],gauge[i],q[i],sd[i],y[i])
            last=b-6
        t=slice(b,b+256)
        a=traces(x[b-64:b+255])[0]
        h=hi.read(lo.read(x[b-1:b+255]))
        z[t]=bind(h,a)
        prior=model.predict(z[t]) if model.n else np.zeros((256,2))
        p[t],w[t],k[t]=rec.predict(prior,gauge[t],q[t],sd[t])
    assert model.n==stop-256-6-4096 and rec.sums[:,:,0].sum()==model.n-256
    return p,w,k,z

def run(seed):
    x,y,q,sd,gauge,age=world(seed)
    p,w,k,z=predict(x,y,q,sd,gauge,len(x))
    if seed==34800:
        t=21003
        a=x.copy();c=y.copy();g=gauge.copy()
        a[t:]*=-1;c[t-6:]*=-1;g[t+1:]*=-1
        other=predict(a,c,q,sd,g,21248)[0]
        assert np.array_equal(other[:t+1],p[:t+1])
    loss=((p-y[:,None])**2).sum(2)
    stage=np.searchsorted([16,64],age,side='right')
    valid=np.arange(len(x))>=len(x)-16384
    counts=np.zeros((3,2,4),int);err=np.zeros((3,2,4,6));weights=np.zeros((3,2,4,3))
    idx=(stage[valid],q[valid],k[valid])
    for dst,src in [(counts,1),(err,loss[valid]),(weights,w[valid])]:np.add.at(dst,idx,src)
    score=err.sum((1,2))/counts.sum((1,2))[:,None]
    total=loss[valid].mean(0)
    a,_,s=score
    gates=[[s[j]<=.85*s[1],a[j]<=1.1*a[1]+.005,a[j]<=.8*a[2],total[j]<=.9*total[2],total[j]<=1.05*total[5]+.005] for j in (3,4)]
    examples=[]
    for i in range(3):
        for j in range(2):
            ix=np.flatnonzero(valid&(stage==i)&(q==j))
            for t in [ix[0],ix[loss[ix,3].argmax()],ix[(loss[ix,2]-loss[ix,3]).argmax()]]:
                examples.append(dict(t=t,age=age[t],sd=sd[t],history=x[t-64:t],state=z[t].reshape(3,29)[:2,-1],pred=p[t],truth=y[t],loss=loss[t],weight=w[t],cell=k[t]))
    return dict(seed=seed,counts=counts,errorSum=err,weightSum=weights,total=total,score=score,gates=gates,passes=bool(all(gates[0])),blend=bool(all(gates[1])),wins=bool(total[4]<=.9*total[3]),examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(34800,34820)],default=lambda x:x.tolist(),allow_nan=False))
