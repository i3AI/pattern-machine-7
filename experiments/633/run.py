from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r633.bank import Stack
old=importlib.import_module('experiments.631.run')
def source(k):
    rng=np.random.default_rng([633,k]);A=np.linalg.qr(rng.normal(size=(9,9)))[0]
    order=rng.permutation(8);i=0;sign=rng.choice([-1,1])
    yield A,order
    for t in range(1792):
        flip=rng.random()<.06
        if flip:sign=-sign
        i=(i+sign)%8;d=order[i]
        j=rng.choice(range(48) if t<1024 else range(48,88) if t<1536 else range(88,112))
        a=old.roll(old.images[k,j]/255,rng.integers(0,14,2))
        if 1280<=t<1536:a=rng.integers(0,2,(14,14)).astype(float)
        yield j,a,old.roll(a,old.moves[d]),d,sign,int(flip),rng.permutation(196)
def groups(trace):
    return [np.arange(t,t+256) for t in range(768,1792,256)]+[np.where(trace[768:,2])[0]+768]
def diagnostics(v):
    def purity(i,j):return sum(np.unique(v[v[:,i]==l,j],return_counts=True)[1].max() for l in np.unique(v[:,i]))/len(v)
    return [len(np.unique(v[:,3])),len(np.unique(v[:,4])),purity(3,0),purity(4,1),v[:,5].mean()]
def run(k):
    stream=source(k);A,order=next(stream);u=Stack();cost=[];cases={};trace=[]
    for t,(j,a,y,d,sign,flip,idx) in enumerate(stream):
        X=old.patch(a)@A;I,H=idx[:2],idx[2:];T=y.ravel()
        pred,p,q=u.issue(X,I,T[I])
        pred=np.concatenate([pred,np.tile(T,(2,1,1))],1)
        loss=((pred[:,:,H]-T[H])**2).mean(2)
        cost.append(loss)
        last=u.high.last
        if t>=768:
            g=(t-768)//256;diff=loss[1,0]-loss[1,1]
            if g not in cases or diff>cases[g][0]:
                item=dict(t=t,j=j,a=a,y=y,I=I,pred=pred.reshape(2,-1,14,14),p=p,q=q)
                cases[g]=(diff,item if g not in cases else cases[g][1],item)
        lo,hi=u.update(X,T);trace.append([d,sign,flip,lo,hi,int(hi!=last)])
    trace=np.array(trace);cost=np.stack(cost);bins=groups(trace)
    avg=np.stack([cost[i,h].mean(0) for h in range(2) for i in bins])
    return dict(k=k,order=order,trace=trace,cost=avg,diag=[diagnostics(trace[i]) for i in bins],win=avg[:,0]<avg[:,2],samples=[s for g in range(4) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([633,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

