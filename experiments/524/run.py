from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r524.spatial import predict
from source import load
images,meta=load()
def world(k):
    r=np.random.default_rng([524,k])
    speeds=np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j])
    single=r.permutation(8)
    frames=np.zeros((32,24,28,28),np.uint8)
    records=[];idx=0
    for j in range(32):
        chosen=[single[j]] if j<8 else r.choice(8,2,replace=False)
        visit=[]
        for i in chosen:
            pos=r.integers(0,28,2);v=speeds[i]
            tile=np.pad(images[k,idx],((0,14),(0,14)))
            for t in range(24):
                frames[j,t]=np.maximum(frames[j,t],np.roll(tile,pos+t*v,axis=(0,1)))
            visit.append([idx,*pos,*v]);idx+=1
        records.append(visit)
    return frames.reshape(-1,28,28)/255,records
def masks():
    t=np.arange(767);early=(t%24>=1)&(t%24<=7);live=(t%24>=1)&(t%24<=22)
    return [early&(t//24==8)]+[a&(t//192==j) for j in range(4) for a in (early,live)]+[t>=0,t%24==23]
def run(k):
    frames,visits=world(k)
    p,W,idx=predict(frames)
    cost=((p-frames[1:].reshape(-1,1,784))**2).mean(2)
    ms=masks();avg=np.stack([cost[m].mean(0) for m in ms])
    examples=[]
    for i in [121,193,197,401,609,int(np.where(ms[4],cost[:,0]-cost[:,4],-np.inf).argmax())]:
        examples.append(dict(t=i,prev=frames[i-1],x=frames[i],target=frames[i+1],out=p[i],cost=cost[i],slots=idx[i],current=W[i-1],maps=W[max(0,i-33):i-1]))
    return dict(seed=k,visits=visits,cost=avg,samples=examples,win=bool(avg[0,0]<avg[0,1]),keep=bool(avg[0,0]<avg[0,5]))
def estimate(rows):
    idx=np.random.default_rng([524,2]).integers(0,12,(50000,12))
    def stat(v):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        return [v.mean(),lo,hi,int(sum(v>0)),v.min(),int(v.argmin())]
    c=np.array([r['cost'] for r in rows])
    return dict(cost=c.mean(0),absolute=[[stat(v) for v in (x-x[:,:1]).T] for x in c.transpose(1,0,2)],effects=[[None if (v==0).any() else stat(100*(1-x[:,0]/v)) for v in x.T] for x in c.transpose(1,0,2)])
if __name__=='__main__':
    rows=[run(k) for k in range(12)]
    for key,obj in [('results',rows),('estimates',estimate(rows))]:
        (here/(key+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
