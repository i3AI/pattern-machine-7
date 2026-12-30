from pathlib import Path
import sys,json,numpy as np,importlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r600.frame import models,quad
src=importlib.import_module('experiments.599.run')
def run(k):
    X,B,Y,L,R,probe,target,g=src.world(k)
    Q=np.linalg.qr(np.random.default_rng([600,k]).normal(size=(2,2)))[0]
    code,W,state,bank,meta=models(X,B,Y@Q,L,R,probe,Q)
    pair=target@Q;true=src.effect(target)
    code=np.concatenate([code,pair[:,None],pair[:,None]],1)
    pred=quad(code)@W;pred[:,-1]=true
    p=pred.reshape(-1,16,8).transpose(0,2,1);y=true.reshape(-1,16)
    pick=np.abs(p-g[:,None,None]).argmin(2);dist=(y-g[:,None])**2
    reg=dist[np.arange(len(g))[:,None],pick]-dist.min(1)[:,None]
    hidden=((code-pair[:,None])**2).mean(2).reshape(-1,16,8).mean(1)
    loss=np.stack([np.mean((p-y[:,None])**2,2),reg,hidden],1);cost=loss.mean(0)
    samples=[]
    for i in (0,reg[:,0].argmax()):
        sl=slice(16*i,16*i+16);a=slice(110+16*i,126+16*i)
        samples.append(dict(t=16512+i,x=probe[a],early=state[a],bank=bank[a],goal=g[i],preds=p[i],actual=y[i],pair=pair[sl],code=code[sl],choices=pick[i],regret=reg[i]))
    return dict(seed=k,cost=cost,loss=loss,meta=meta,Q=Q,alignment=[np.max((Q@U)**2,1).mean() for U in [meta['frame'],np.eye(2)]],decoder=W,choices=pick,samples=samples,win=[cost[1,0]<cost[1,j] for j in [1,2,3,4]])
def estimate(rows):
    draws=np.random.default_rng([600,2]).integers(0,12,(50000,12))
    out=[]
    for i in range(0,len(rows),12):
        group=rows[i:i+12];a=np.array([r['cost'] for r in group])
        effects=[]
        for j in [0,5,4]:
            d=a-a[:,:,[j]]
            lo,hi=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
            effects.append(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1))
        out.append(dict(cost=a.mean(0),effects=effects))
    return out
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for name,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

