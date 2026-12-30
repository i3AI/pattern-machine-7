from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r639.anchors import *
def source(k,s):
    rng=np.random.default_rng([639,k,s]);n=(128,512)[s];g=(4,8)[s]
    group=rng.permutation(n)%g;refs=rng.choice(n,32,replace=False)
    rank=rng.random((32,n));rank[np.arange(32),refs]=-1;rank=rank.argsort(1).argsort(1)
    W=rng.normal(size=(512,g,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    yield group,refs,rank
    for t in range(3):
        for c in rng.permutation(512):
            x=rng.choice([-1.,1.],(n,4)) if t==1 else rng.normal(size=(n,4))
            y=(x*W[c,group]).sum(1)+.1*rng.normal(size=n)
            yield c,x,y
def world(k,s):
    stream=source(k,s);group,refs,rank=next(stream);n=len(group);g=group.max()+1
    fixed=[(np.ones((1,n)),np.zeros(n,int),True),(np.eye(g)[group].T,group,True)]
    ties=Ties(n,refs);dense=Ties(n,np.arange(n)) if not s else None
    banks=[Memory(j) for j in ([32,32,1,g,n] if not s else [32,32,1,g])]
    history=[[] for _ in range(512)];cost=[];cases={}
    for t,(c,x,y) in enumerate(stream):
        route=ties.routing();mask,i,ok=route
        random=random_ties(rank,mask.sum(1));routes=[route,random,*fixed]
        if not s:routes.append(dense.routing())
        pred=[m.read(c,x,r) for m,r in zip(banks,routes)]
        hist=history[c]
        pred=np.stack([*pred[:4],past(hist,x),past(hist,x,route),*(pred[4:] if not s else [np.zeros(n)])])
        loss=((pred-y)**2).mean(1)
        cost.append(np.r_[loss,ok.mean(),np.mean(group[refs[i[ok]]]==group[ok])])
        j=t//512;diff=loss[0]-loss[5]
        if j not in cases or diff>cases[j][0]:
            h=int(np.argmax(np.square(pred[0]-y)-np.square(pred[5]-y)))
            item=dict(t=t,c=c,x=x,y=y,pred=pred[:7-s],h=h,ok=ok,idx=i,links=mask[i[h]],history=hist.copy())
            cases[j]=(diff,item if j not in cases else cases[j][1],item)
        v=sufficient(x,y)
        for m,r in zip(banks,routes):m.write(c,v,r)
        ties.update(x,y)
        if not s:dense.update(x,y)
        hist.append((x,y))
    cost=np.stack(cost)
    return dict(group=group,refs=refs,samples=[a for j in range(3) for a in cases[j][1:]]),cost
def run(k):
    data,scores=zip(*[world(k,s) for s in range(2)])
    scores=np.stack(scores);avg=scores.reshape(6,512,9).mean(1)
    return dict(k=k,worlds=data,cost=avg[:,:7],diag=avg[:,7:],win=avg[:,0]<avg[:,4]),scores
def stats(rows):
    idx=np.random.default_rng([639,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

