from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r525.preserve import stream
from source import load
images,meta=load()
def world(k):
    r=np.random.default_rng([525,k])
    speeds=np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j])
    from itertools import combinations,product
    a,b=r.permutation(8).reshape(2,4)
    old=list(combinations(a,2))+list(combinations(b,2))
    scenes=[*r.permutation(old),*r.permutation(old),*r.permutation(list(product(a,b))),*r.permutation(8)[:,None],*r.permutation(old)]
    frames=np.zeros((60,24,28,28),np.uint8)
    records=[];idx=0
    for j,chosen in enumerate(scenes):
        visit=[]
        for i in chosen:
            pos=r.integers(0,28,2);v=speeds[i]
            tile=np.pad(images[k,idx],((0,14),(0,14)))
            for t in range(24):
                frames[j,t]=np.maximum(frames[j,t],np.roll(tile,pos+t*v,axis=(0,1)))
            visit.append([idx,*pos,*v]);idx+=1
        records.append(visit)
    return frames.reshape(-1,28,28)/255,records
def run(k):
    frames,visits=world(k);samples=[];cost=[[],[],[]];dist=[[],[],[]];worst=-1
    for t,p,maps,current in stream(frames,k):
        i=int(t>=960)+int(t>=1152)
        loss=((p-frames[t+1].flatten())**2).mean(2)
        cost[i].append(loss)
        dist[i].append(np.linalg.norm(maps[:,:,None]-np.delete(np.eye(9),4,axis=0)[:,None],axis=-1).min(-1).mean(-1))
        v=loss[1,0]-loss[1,5]
        if t in (577,961,1153) or (i==0 and v>worst):
            e=dict(t=t,prev=frames[t-1],x=frames[t],target=frames[t+1],out=p,cost=loss,maps=maps,current=current)
            if t in (577,961,1153):samples.append(e)
            if i==0 and v>worst:worst=v;fail=e
    c=np.stack([np.mean(a,0) for a in cost]).reshape(9,6)
    return dict(seed=k,visits=visits,cost=c,samples=samples+[fail],distance=np.stack([np.mean(a,0) for a in dist]).reshape(9,3),win=bool(c[1,0]<c[1,1]),solo=bool(c[4,0]<c[4,1]))
def estimate(rows):
    idx=np.random.default_rng([525,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(distance=np.mean([r["distance"] for r in rows],0),cost=c.mean(0),absolute=[[stat(v) for v in (x-x[:,:1]).T] for x in c.transpose(1,0,2)],effects=[[None if (v==0).any() else stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

