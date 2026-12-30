from pathlib import Path
import sys,numpy as np,json,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r624.attention import observe,predict
data=importlib.import_module('experiments.620.run').data
def run(k):
    z,p,m,g=data(k,True)
    r=np.random.default_rng([624,k]);n=len(m)//8
    goal=np.array([r.permutation(8) for _ in range(n)])
    gain=np.empty((n,8,8));prior=np.empty((n,8));rank=np.empty_like(gain)
    base=np.empty(len(m));fore=np.empty((n,8,8,8));private=np.empty((n,8,8))
    for t,(d,b,h,c,q,l) in enumerate(observe(z,m,p)):
        i=t//8
        if t%8==0:rank[i]=h;gain[i]=0;prior[i]=0;fore[i]=q;private[i]=l
        gain[i]+=d/8;prior[i]+=b/8;base[t]=c
    raw=z[1:].reshape(n,8,8,8).mean(1)
    score=np.zeros((n,9));samples=[];preds=[]
    for i,(a,b,o) in enumerate(predict(gain,raw,rank),1):
        target=goal[i,:3];allowed=np.sort(goal[i,3:])
        v=a[:,target].mean(1)[:,allowed]
        pick=allowed[v.argmax(1)]
        cost=prior[i,target].mean()-gain[i,target].mean(0)
        score[i]=np.r_[cost[pick],cost[allowed].mean(),prior[i,target].mean(),cost[allowed].min()]
        preds.append((a,b,o,pick,cost[allowed]))
    ids=[np.where(np.isin(np.arange(n*8),h).reshape(-1,8).all(1)&(np.arange(n)>=2))[0] for h in [*g[:5],*g[6:]]]
    for group in ids:
        for i in [group[0],group[(score[group,0]-score[group,6]).argmax()]]:
            a,b,o,pick,cost=preds[i-1];targets=goal[i,:3];j=targets[0];allowed=np.sort(goal[i,3:])
            samples.append(dict(i=i,targets=targets,allowed=allowed,prev=gain[i-1,targets],raw=raw[i-1,targets],target=gain[i,targets],pred=a[:,targets],weights=b[j],opts=o[j],pick=pick,cost=cost,loss=score[i],x=z[i*8],y=z[i*8+1],fore=fore[i,j,allowed],prior=private[i,j]))
    avg=np.array([score[h].mean(0) for h in ids])
    return dict(k=k,cost=avg,count=list(map(len,ids)),samples=samples,win=avg[:,0]<avg[:,6]),(gain,prior,rank,base,score)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        out=[]
        for r in pool.map(run,range(12)):
            print(r[0]['k'],flush=True);out.append(r)
    rows,scores=zip(*out)
    for key,values in zip(['gain','prior','rank','base','scores'],zip(*scores)):np.save(here/(key+'.npy'),np.stack(values))
    (here/'results.json').write_text(json.dumps(rows,default=lambda v:v.tolist(),allow_nan=False))
