from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r636.link import Link
old=importlib.import_module('experiments.631.run')
def source(k):
    rng=np.random.default_rng([636,k]);A=np.linalg.qr(rng.normal(size=(9,9)))[0]
    # Random signs remove the QR diagonal convention.
    F=np.linalg.qr(rng.normal(size=(8,5,5)))[0]*rng.choice([-1,1],(8,1,5))
    order=np.stack([rng.permutation(8) for _ in range(4)]);holes=rng.permutation(8).reshape(4,2)
    yield A,F,order,holes
    r=0;age=99
    for t in range(4352):
        if rng.random()<.015:r=(r+rng.integers(1,4))%4;age=0
        else:age+=1
        hasB=2048<=t<3840
        c=rng.choice([v for v in range(8) if v not in holes[r]]) if hasB else rng.integers(8)
        d=order[r,c];a=b=None
        if t<2048 or 2560<=t<2816 or t>=3840:
            x=old.roll(old.images[k,rng.choice(range(48) if t<3840 else range(88,112))]/255,rng.integers(0,14,2))
            a=(old.patch(x)@A,old.roll(x,old.moves[d]).reshape(-1,1))
        if hasB:
            z=rng.normal(size=(24,5));b=(z,z@F[d])
        yield r,age,c,d,a,b
def groups(trace):
    age=trace[2816:3840,1]
    return [np.arange(1024),np.arange(128),np.where(age>=8)[0],np.where(age<8)[0]]
def run(k):
    stream=source(k);A,F,order,holes=next(stream);u=Link();cost=[];pictures=[];cases={};trace=[]
    goals=np.random.default_rng([636,1,k])
    for t,(r,age,c,d,a,b) in enumerate(stream):
        if 2816<=t<3840:
            z=b[0];h=holes[r];y=z@F[order[r,h]];goal=int(goals.integers(2))
            p=u.signal()[:,h]
            pred=(p@(z@u.b.W).reshape(12,-1)).reshape(-1,2,24,5)
            choice=np.square(pred-y[goal]).mean((2,3)).argmin(1)
            loss=np.square(pred-y).mean((1,2,3))
            cost.append([loss,(choice!=goal).astype(float)])
            diff=loss[0]-loss[5]
            if 0 not in cases or diff>cases[0][0]:
                item=dict(t=t,z=z,y=y,h=h,goal=goal,p=p,pred=pred,choice=choice)
                cases[0]=(diff,item if not cases else cases[0][1],item)
        if 1536<=t<2048 or t>=3840:
            p=u.picture()[:,c];pred=p@(a[0]@u.a.W)[:,:,0];y=a[1].ravel()
            loss=np.square(pred-y).mean(1);pictures.append(loss)
            if t>=3840:
                diff=loss[0]-loss[1]
                if 1 not in cases or diff>cases[1][0]:
                    item=dict(t=t,x=(a[0]@A.T)[:,4].reshape(14,14),y=y.reshape(14,14),p=p,pred=pred.reshape(4,14,14),c=c)
                    cases[1]=(diff,item if 1 not in cases else cases[1][1],item)
        i,j=u.update(c,d,a,b);trace.append([r,age,c,d,i,j])
    trace=np.array(trace);cost=np.stack(cost);pictures=np.stack(pictures)
    avg=[cost[ix,l].mean(0) for l in range(2) for ix in groups(trace)]
    pic=[pictures[ix].mean(0) for ix in [slice(512),slice(512,None),slice(512,576)]]
    avg=np.stack(avg+[np.pad(v,(0,3)) for v in pic])
    return dict(k=k,order=order,holes=holes,trace=trace,pairs=u.pairs,cost=avg,win=avg[:8,0]<avg[:8,1],samples=[s for g in range(2) for s in cases[g][1:]]),np.concatenate([cost.reshape(1024,14),pictures],1)
def stats(rows):
    idx=np.random.default_rng([636,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

