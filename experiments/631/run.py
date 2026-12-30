from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r631.adapt import *
images,meta=importlib.import_module('experiments.525.source').load()
moves=[(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j]
def roll(x,d):return np.roll(x,d,axis=(0,1))
def patch(x):return np.stack([roll(x,(i,j)).ravel() for i in (-1,0,1) for j in (-1,0,1)],1)
def source(k):
    rng=np.random.default_rng([631,k])
    def qr(n,d):return np.linalg.qr(rng.normal(size=(n,d)))[0]
    A,B,P=qr(9,9),qr(9,4),qr(196,4)
    yield A,B,P
    for t in range(1280):
        pool=range(48) if t<768 else range(48,88) if t<1152 else range(88,112)
        i,j=rng.choice(pool,2,replace=False)
        a,b=[roll(images[k,l]/255,rng.integers(0,14,2)) for l in [i,j]]
        if 896<=t<1024:b=rng.integers(0,2,(14,14)).astype(float)
        u,v,w=rng.choice(8,3,replace=False)
        ds=[moves[u],moves[v]] if 1024<=t<1152 else [moves[u]]
        def change(x):return np.mean([roll(x,d) for d in ds],0)
        yield (i,j),a,b,change(a),change(b),roll(a,moves[w]),ds
def periods():
    return [np.arange(i,i+128) for i in range(640,1280,128)]+[np.arange(i,i+16) for i in range(768,1280,128)]
def run(k):
    stream=source(k);A,B,P=next(stream);u=Learner(B,P);cost=[];cases={}
    for t,(ids,a,b,y,target,wrong,ds) in enumerate(stream):
        X=patch(a)@A;Q=patch(b)@A
        out,z,ops=u.issue(X,y.ravel(),Q,wrong.ravel())
        d=min(moves,key=lambda d:np.square(roll(a,d)-y).mean())
        pred=np.vstack([out,b.ravel(),roll(b,d).ravel()])
        loss=((pred-target.ravel())**2).mean(1)
        cost.append(loss)
        if t>=640:
            g=(t-640)//128;diff=loss[0]-loss[7]
            if g not in cases or diff>cases[g][0]:
                item=dict(t=t,ids=ids,a=a,b=b,y=y,target=target,wrong=wrong,moves=ds,pred=pred.reshape(-1,14,14),code=z,filters=ops@A.T)
                cases[g]=(diff,item if g not in cases else cases[g][1],item)
        u.update(target.ravel())
    cost=np.stack(cost);avg=np.stack([cost[i].mean(0) for i in periods()])
    return dict(k=k,cost=avg,win=avg[:5,0]<avg[:5,3],samples=[s for g in range(5) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([631,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
