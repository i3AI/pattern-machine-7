from pathlib import Path
import sys,importlib,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r601.look import infer
src=importlib.import_module('experiments.594.run')
def run(k):
    f=src.old.world(k).reshape(-1,3,28,28)
    first,last,y=[src.tile(f[:,i]) for i in range(3)]
    move=abs(first-last).mean(-1)
    rng=np.random.default_rng([601,k])
    order=np.stack([rng.permutation(196) for i in range(384)])
    R=np.stack([np.linalg.qr(rng.normal(size=(12,8)))[0] for i in range(4)])
    Q=rng.normal(size=(384,8,196));Q/=np.linalg.norm(Q,axis=2,keepdims=True)
    samples={};loss=[];masks=[]
    for t,p,b,scores in infer(f,y,last,move,R,order,k):
        if t<128:continue
        for j in range(8):
            i=t+j;ids=order[i,8:]
            take=np.array([ids[np.argsort(-s[j,ids],kind='stable')[:16]] for s in scores])
            masks.append(take)
            before=np.stack([p[j]]*6+[last[i],b[j],p[j]])
            out=before.copy();out[:,order[i,:8]]=y[i,order[i,:8]]
            out[np.arange(9)[:,None],take]=y[i,take]
            true=Q[i]@(y[i].mean(1)-.5)
            action=((out.mean(2)-.5)@Q[i].T).argmax(1)
            v=np.stack([np.mean((out-y[i])**2,(1,2)),true.max()-true[action],np.mean((before-y[i])**2,(1,2))])
            loss.append(v)
            for h,val in enumerate([-i,v[0,0]-v[0,4]]):
                key=(i//64,h)
                if key not in samples or samples[key]['val']<val:
                    samples[key]=dict(t=i,val=val,input=f[i,:2],target=f[i,2],before=src.image(before[[0,7]]),scores=np.array(scores)[:,j],audit=order[i,:8],take=take,out=src.image(out),action=action,true=true)
    loss=np.array(loss);g=src.groups(k)
    groups=[np.r_[a[:limit],b[:limit]] for limit in [64,8] for a,b in zip(g[:2],g[2:])]
    cost=np.stack([loss[a].mean(0) for a in groups])
    return dict(seed=k,cost=cost,loss=loss,masks=masks,samples=[samples[(a[0]+128)//64,h] for a in g for h in (0,1)],win=[cost[i,0,0]<cost[i,0,j] for j in (4,5) for i in (0,1)])
def estimate(rows):
    a=np.array([r['cost'] for r in rows]);d=np.random.default_rng([601,2]).integers(0,12,(50000,12));effects=[]
    for j in [0,7,8]:
        v=a-a[...,[j]]
        lo,hi=np.quantile(v[d].mean(1),[.025,.975],axis=0)
        effects.append(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1))
    return [dict(cost=a.mean(0),effects=effects)]
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
