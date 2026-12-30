from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r634.context import Context
old=importlib.import_module('experiments.631.run')
def source(k):
    rng=np.random.default_rng([634,k]);A=np.linalg.qr(rng.normal(size=(9,9)))[0]
    order=np.stack([rng.permutation(8) for _ in range(4)]);rule=0
    yield A,order
    for t in range(3584):
        flip=rng.random()<.015
        if flip:rule=(rule+rng.integers(1,4))%4
        c=rng.integers(8);d=order[rule,c]
        j=rng.choice(range(48) if t<2048 else range(48,88) if t<3072 else range(88,112))
        a=old.roll(old.images[k,j]/255,rng.integers(0,14,2))
        if 2560<=t<3072:a=rng.integers(0,2,(14,14)).astype(float)
        yield j,a,old.roll(a,old.moves[d]),d,rule,int(flip),rng.permutation(196),c
def groups(trace):
    ix=np.arange(1536,3584)
    fresh=np.array([i for i in ix if trace[i,5] not in trace[i-8:i,5] and not trace[i-7:i+1,2].any()])
    return [fresh[fresh//512==j] for j in range(3,7)]+[ix,np.array([i for i in ix if trace[i-7:i+1,2].any()])]
def diagnostics(v):
    def purity(i,j):return sum(np.unique(v[v[:,i]==l,j],return_counts=True)[1].max() for l in np.unique(v[:,i]))/len(v)
    return [len(v),purity(3,0),purity(4,1),v[:,6].mean()]
def run(k):
    stream=source(k);A,order=next(stream);u=Context();cost=[];cases={};trace=[]
    for t,(j,a,y,d,rule,flip,idx,c) in enumerate(stream):
        X=old.patch(a)@A;I,H=idx[:2],idx[2:];T=y.ravel()
        pred,p,q=u.issue(X,c,I,T[I],rule)
        pred=np.concatenate([pred,np.tile(T,(2,1,1))],1)
        loss=((pred[:,:,H]-T[H])**2).mean(2)
        cost.append(loss)
        last=u.high.last;covered=int(u.high.W[last,c].sum()>0)
        if t>=1536 and not flip and not any(v[2] for v in trace[-7:]) and c not in [v[5] for v in trace[-8:]]:
            g=(t-1536)//512;diff=loss[0,0]-loss[0,5]
            if g not in cases or diff>cases[g][0]:
                item=dict(t=t,j=j,a=a,y=y,I=I,pred=pred.reshape(2,-1,14,14),p=p,q=q)
                cases[g]=(diff,item if g not in cases else cases[g][1],item)
        lo,hi=u.update(X,T,c,rule);trace.append([d,rule,flip,lo,last,c,covered])
    trace=np.array(trace);cost=np.stack(cost);bins=groups(trace)
    avg=np.stack([cost[i,h].mean(0) for h in range(2) for i in bins])
    return dict(k=k,order=order,trace=trace,cost=avg,diag=[diagnostics(trace[i]) for i in bins],win=avg[:,0]<avg[:,5],samples=[s for g in range(4) for s in cases[g][1:]]),cost
def stats(rows):
    idx=np.random.default_rng([634,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

