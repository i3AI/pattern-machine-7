from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r529.scale import network
sys.path.insert(0,str(here.parent/'525'))
from source import load
images,meta=load()
def world(k):
    r=np.random.default_rng([529,k])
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
    y,visits=world(k);values=[];samples=[];worst=-1
    for t,levels in network(y,k):
        loss=np.array([((p-target)**2).mean((1,2)) for p,target,*_ in levels])
        values.append(loss)
        v=loss[2,0]-loss[2,4]
        if t in (436,584,968,1160) or (576<=t<960 and v>worst):
            e=dict(t=t,levels=[dict(out=p,target=target,x=x,prev=prev,bank=arms[0][2],choice=arms[0][1]) for p,target,x,prev,arms in levels],cost=loss)
            if t in (436,584,968,1160):samples.append(e)
            if 576<=t<960 and v>worst:worst=v;fail=e
    a=np.array(values)
    cost=np.stack([u.mean(0) for u in [a,a[:96],a[96:160],a[160:192],a[192:],a[96:]]]).reshape(18,5)
    return dict(seed=k,cost=cost,values=a,samples=samples+[fail],win=[bool(cost[i,0]<cost[i,1]) for i in (16,17)])
def estimate(rows):
    idx=np.random.default_rng([529,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),absolute=[[stat(v) for v in (x-x[:,:1]).T] for x in c.transpose(1,0,2)],effects=[[None if (v==0).any() else stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))


