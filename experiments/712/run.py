import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r712.unit import Bank,budget
def stream(k,n):
    r=np.random.default_rng([712,k,n])
    size,probes=budget(n)
    a,b=r.permutation(n)[:2]
    for target,local in zip([a,b,-1,a,b],[b,a,b,b,a]):
        for _ in range(96):
            raw=r.normal(size=(size,n,4))
            x=raw.sum(2)/2
            sign=r.choice([-1,1],(size,2))
            y=r.normal(size=(size,2))
            for l,j in enumerate([target,local]):
                if j>=0:y[:,l]=.8*x[:,j]*sign[:,l]+.6*y[:,l]
            yield raw,x,sign,y,target,local
def trial(k,n):
    size,probes=budget(n)
    net=Bank(n)
    loss=[];routes=[];cases=[];truth=[]
    for t,(raw,x,sign,y,target,local) in enumerate(stream(k,n)):
        w,j=net.issue()
        j=np.array(j+[target])
        probe=np.arange(probes*t,probes*t+probes)%n
        ids=np.tile(j,(size,1));ids[:probes]=probe[:,None]
        seen=np.where(ids>=0,x[np.arange(size)[:,None],ids],0)
        pred=seen[:,:,None]*sign[:,None,:]*w[ids]
        err=(pred-y[:,None,:])**2
        loss.append(err.mean(0).T);routes.append(j);truth.append(target)
        if t%96==0:cases.append([None,None]);worst=-1
        def example(u):
            return dict(t=t%96,u=int(u),raw=raw[u],sign=sign[u],y=y[u],ix=ids[u],w=np.where(ids[u,:,None]>=0,w[ids[u]],0),p=pred[u],target=target,local=local)
        if t%96==80:cases[-1][0]=example(probes+14)
        u=probes+err[probes:,0,0].argmax()
        if err[u,0,0]>worst:
            worst=err[u,0,0];cases[-1][1]=example(u)
        net.update(probe,x[np.arange(probes),probe],sign[:probes],y[:probes],w)
    z=np.array(loss).reshape(5,96,2,7)
    route=np.array(routes).reshape(5,96,7)
    y=np.array(truth).reshape(5,96)[:,0]
    ok=route==y[:,None,None]
    streak=np.lib.stride_tricks.sliding_window_view(ok,4,axis=1).all(-1)
    delay=np.where(streak.any(1),streak.argmax(1),96)
    return dict(data=cases,route=route,target=y,late=ok[:,64:].mean(1),delay=delay,paid=.25+.75*(route>=0).mean(1)),z
def run(k):
    data,scores=zip(*(trial(k,n) for n in [8,32]))
    def summary(z):
        m=z.mean(1)
        return np.concatenate([m[[0,1,3,4]].mean(0),m[:,0],m[:,1]])
    cost=np.concatenate([summary(z) for z in scores])
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),np.stack(scores)
def stats(a):
    idx=np.random.default_rng([712,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
