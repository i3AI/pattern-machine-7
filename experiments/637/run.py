from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r637.teach import Teach
old=importlib.import_module('experiments.631.run')
def source(k):
    rng=np.random.default_rng([637,k]);A=np.linalg.qr(rng.normal(size=(9,9)))[0]
    # Random signs remove the QR diagonal convention.
    F=np.linalg.qr(rng.normal(size=(8,5,5)))[0]*rng.choice([-1,1],(8,1,5))
    order=np.stack([rng.permutation(8) for _ in range(4)])
    yield A,F,order
    r=0;age=100
    for t in range(5376):
        if t==1792:r=2;age=0
        elif rng.random()<.015:r=(r^1) if t<3328 else (r+rng.integers(1,4))%4;age=0
        else:age+=1
        c=rng.integers(8 if t<3328 else 6)
        d=order[r,c];a=b=None
        if t<1792 or t>=3328:
            x=old.roll(old.images[k,rng.choice(range(48) if t<1792 else range(88,112))]/255,rng.integers(0,14,2))
            a=(old.patch(x)@A,old.roll(x,old.moves[d]).reshape(-1,1))
        if 1536<=t<3328:
            z=rng.normal(size=(24,5));b=(z,z@F[d])
        yield r,age,c,d,a,b
def groups(trace):
    tr=trace[3328:];r=tr[:,0];a=tr[:,1];seen=set();first=[]
    for i,x in enumerate(r):
        if i==0 or x!=r[i-1]:fresh=x not in seen;seen.add(x)
        if fresh:first.append(i)
    return [np.where(r>=2)[0],np.where(r<2)[0],np.where(a<8)[0],np.where(a>=8)[0],np.array(first)]
def run(k):
    stream=source(k);A,F,order=next(stream);u=Teach();cost=[];cases={};trace=[]
    goals=np.random.default_rng([637,1,k])
    for t,(r,age,c,d,a,b) in enumerate(stream):
        if t>=3328:
            x=(a[0]@A.T)[:,4].reshape(14,14)
            y=np.stack([old.roll(x,old.moves[l]) for l in order[r,6:]])
            goal=int(goals.integers(2));p=u.issue(r)[:,6:]
            pred=(p@(a[0]@u.u.a.W)[:,:,0]).reshape(7,2,14,14)
            choice=np.square(pred-y[goal]).mean((2,3)).argmin(1)
            loss=np.square(pred-y).mean((1,2,3))
            cost.append([loss,(choice!=goal).astype(float)])
            g=int(r<2);diff=loss[0]-loss[3]
            if g not in cases or diff>cases[g][0]:
                item=dict(t=t,x=x,y=y,goal=goal,p=p,pred=pred,choice=choice)
                cases[g]=(diff,item if g not in cases else cases[g][1],item)
        i,j=u.update(c,d,r,a,b)
        trace.append([r,age,c,d,i,j,u.ad.last,u.u.branches[0].bank.last])
    trace=np.array(trace);cost=np.stack(cost);bins=groups(trace)
    avg=np.stack([cost[ix,l].mean(0) for l in range(2) for ix in bins])
    return dict(k=k,order=order,trace=trace,pairs=u.u.pairs,cost=avg,count=list(map(len,bins)),win=avg[:,1]<avg[:,2],samples=[s for g in range(2) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([637,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for ref in [0,1,3]:
      for v in a.transpose(1,0,2):
        x=v-v[:,ref:ref+1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

