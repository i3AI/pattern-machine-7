from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r632.select import Receiver
old=importlib.import_module('experiments.631.run')
def source(k):
    rng=np.random.default_rng([632,k])
    yield [np.linalg.qr(rng.normal(size=(9,d)))[0] for d in (9,4)]
    for t in range(1152):
        ids=rng.choice(range(48) if t<768 else range(48,88) if t<1024 else range(88,112),4,replace=False)
        a=np.stack([old.roll(old.images[k,i]/255,rng.integers(0,14,2)) for i in ids])
        if 896<=t<1024:a[-1]=rng.integers(0,2,(14,14))
        ds=rng.choice(8,4,replace=False);j=int(rng.integers(4))
        y=np.stack([old.roll(x,old.moves[d]) for x,d in zip(a,[*ds[:3],ds[j]])])
        yield ids,a,y,j,rng.permutation(196)
def run(k):
    stream=source(k);A,B=next(stream);u=Receiver(B);cost=[];cases={};weights=[];keys=[]
    for t,(ids,a,y,j,order) in enumerate(stream):
        I,H=order[:8],order[8:]
        X=np.stack([old.patch(x)@A for x in a]);T=y.reshape(4,-1)
        out,F,p=u.issue(X[:3],T[:3],X[3],I,T[3,I])
        near=((a[:3]-a[3])**2).mean((1,2)).argmin()
        pred=np.stack([*out,F[near],F[j]])
        loss=((pred[:,H]-T[3,H])**2).mean(1)
        cost.append(loss);weights.append(p[:,j]);keys.append(j)
        if t>=640:
            g=(t-640)//128+4*(j==3);diff=loss[0]-loss[1]
            if g not in cases or diff>cases[g][0]:
                item=dict(t=t,ids=ids,a=a,y=y,j=j,I=I,pred=pred.reshape(-1,14,14),p=p)
                cases[g]=(diff,item if g not in cases else cases[g][1],item)
        u.update(H,T[3,H])
    cost=np.stack(cost);weights=np.stack(weights)
    periods=[np.array([i for i in range(t,t+128) if (keys[i]==3)==novel]) for novel in (False,True) for t in range(640,1152,128)]
    avg=np.stack([cost[i].mean(0) for i in periods])
    return dict(k=k,cost=avg,keys=keys,count=list(map(len,periods)),weight=[weights[i].mean(0) for i in periods],win=avg[:,0]<avg[:,1],samples=[s for g in range(8) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([632,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

