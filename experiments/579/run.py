from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r579.views import views,trace,answer
def world(k,d):
    rng=np.random.default_rng([579,k,d])
    start=rng.choice([-1,1],2*d-8)
    z=np.vstack([start,np.where(rng.random((4095,len(start)))<.3,-1,1)]).cumprod(0)
    U,V=[np.linalg.qr(rng.normal(size=(d,d)))[0] for _ in range(2)]
    A=z[:,:d]@U+rng.normal(0,.15,(4096,d))
    B=np.c_[z[:,:8],z[:,d:]]@V+rng.normal(0,.15,(4096,d))
    random=np.linalg.qr(rng.normal(size=(d,8)))[0]
    qs=[]
    for j in (0,1):
        Q=np.linalg.qr(rng.normal(size=(4,4)))[0]
        a=rng.choice([-1,1],192);noise=rng.normal(0,.15,192)
        qs.append((Q,a,noise))
    return A,B,U,V,z,random,qs
def run(k,d):
    A,B,U,V,z,random,qs=world(k,d)
    bases,ba,off,ab,selfmap=views(A[:2048],B[:2048],random)
    active=np.arange(3072,3584)
    codes=[]
    for j,P in enumerate(bases):
        x=A@P;x[active]=B[active]@(off if j==3 else ba)@P
        codes.append(x)
    x=A@U[:8].T;x[active]=B[active]@V[:8].T;codes.append(x)
    test=slice(2048,3072)
    viewscores=[((X[test]@M-Y[test])**2).mean() for X,Y,M in [(A,B,ab),(B,A,ba),(B,A,off)]]
    cost=[];tasks=[]
    for j,(Q,a,noise) in enumerate(qs):
        t=2048+j*512;r=[.6,.94][j]
        u=z[t:,4*j:4*j+4];y=((u@Q)*trace(u,r)).sum(1)/2
        observed=a*y[:192]+noise
        answers=[answer(x[t:],r,observed*a) for x in codes]
        preds=np.column_stack([s[0] for s in answers]+[np.zeros(len(y))])
        loss=np.stack([(preds-y[:,None])**2,abs(y[:,None])-y[:,None]*np.where(preds>=0,1,-1)],1)
        samples=[]
        for l,h in [(2816,3072),(3072,3584),(3584,4096)]:
            assert l>=t+191+[4,16][j]
            cost.extend(loss[l-t:h-t].mean(0))
            for b in (l,l+loss[l-t:h-t,0,0].argmax()):
                samples.append(dict(t=b,input=(B if b in active else A)[b],current=[x[b] for x in codes],past=[v[b-t] for _,v in answers],pred=preds[b-t],target=y[b-t]))
        tasks.append(dict(pred=preds[2816-t:],target=y[2816-t:],samples=samples,observed=observed))
    h=2112
    e=dict(A=A[h],B=B[h],ab=A[h]@ab,ba=B[h]@ba,off=B[h]@off,selfmap=A[h]@selfmap,nextA=A[h+1])
    cost=np.array(cost)
    return dict(seed=k,d=d,cost=cost,tasks=tasks,view=e,viewscores=viewscores,overlap=[((U[:8]@P)**2).sum()/8 for P in bases],win=[cost[i,0]<cost[i,1] for i in (2,8)])
def estimate(rows):
    draws=np.random.default_rng([579,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,1,4,5]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k,d) for d in (16,64) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

