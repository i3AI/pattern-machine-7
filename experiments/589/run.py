from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r589.stack import unit,emit,forecast,lift,fit
def world(k):
    r=np.random.default_rng([589,k]);N=16384+2048
    def orth(d):return np.linalg.qr(r.normal(size=(12,d)))[0]
    z=r.normal(size=(N,4,12));z[:,:,4:]*=1.3
    x=np.stack([z[:,j]@orth(12) for j in range(4)],1)+r.normal(0,.25,z.shape)
    mid=np.stack([lift(z[:,j:j+2,:4])[:,8:]@r.normal(size=(16,12))/4 for j in [0,2]],1)
    truth=lift(np.stack([mid[:,j]@orth(4) for j in range(2)],1))[:,8:]@r.normal(size=(16,4))/4
    Y=mid[:16384]+r.normal(0,.1,(16384,2,12));y=truth[:16384]+r.normal(0,.1,(16384,4))
    R=np.array([[orth(8),orth(8)] for _ in range(3)])
    D=r.normal(size=(4,12,168));D/=np.linalg.norm(D,axis=1,keepdims=True)
    return x,mid,truth,Y,y,R,D,r.normal(size=(128,4))
def run(k):
    x,mid,truth,Y,y,R,D,g=world(k)
    pred=forecast(x,Y,R,16384)
    test=x[16384:];actual=truth[16384:].reshape(128,16,4)
    dist=np.mean((actual-g[:,None])**2,2)
    rows=[]
    for t in (4096,16384):
        a=t-5;b=t-17;v=slice(1024,b);recent=slice(b-512,b)
        low=[emit(test[:,j*2:j*2+2],unit(x[:a,j*2:j*2+2],Y[:a,j],R[j])) for j in (0,1)]
        now=np.stack([u[0] for u in low],1)
        out=[];codes=[]
        for mode in ['send','wide','shift','plain']:
            q,z=emit(now,unit(pred[v],y[v],R[2],mode));out.append(q);codes.append(z)
        for f in [lambda z:lift(z.reshape(-1,2,24)),lambda z:np.prod([z[:,j]@D[j] for j in range(4)],0)]:
            out.append(f(test)@fit(f(x[recent]),y[recent]))
        seen,sc=emit(mid[16384:],unit(mid[v],y[v],R[2]))
        out.extend([seen,truth[16384:]])
        out=np.stack(out,1).reshape(128,16,8,4).transpose(0,2,1,3)
        ids=((out-g[:,None,None])**2).mean(3).argmin(2)
        reg=dist[np.arange(128)[:,None],ids]-dist.min(1)[:,None]
        err=((out-actual[:,None])**2).mean((2,3))
        cost=np.stack([reg.mean(0),err.mean(0)])
        local=np.stack([np.mean((now-mid[16384:])**2,(0,2)),np.mean(mid[16384:]**2,(0,2))])
        samples=[]
        for i in (0,reg[:,0].argmax()):
            h=slice(i*16,i*16+16)
            samples.append(dict(t=i,menu=np.arange(64).reshape(16,4),goal=g[i],dims=4,actual=actual[i],preds=out[i],codes=[u[h] for u in codes+[sc]],inputs=test[h],choices=ids[i],regret=reg[i],early=now[h],target=mid[16384:][h],lower=[u[1][h] for u in low]))
        rows.append(dict(seed=k,n=t,cost=cost,reg=reg,error=err,local=local,samples=samples,choices=ids,win=[cost[0,0]<cost[0,j] for j in [1,2,5]]))
    return rows
def estimate(rows):
    draws=np.random.default_rng([589,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,6]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    lives=[run(k) for k in range(12)]
    rows=[r[j] for j in (0,1) for r in lives]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

