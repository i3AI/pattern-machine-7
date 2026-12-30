import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r867.unit import *
from itertools import combinations
def world(k,count):
    rng=np.random.default_rng([867,k])
    p=np.linalg.qr(rng.normal(size=(12,12)))[0];q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    base=np.ones(4)
    singles=base-2*np.eye(4)
    law=[base]
    for _ in range(count):
        for i in rng.permutation(4):law.extend([singles[i],base])
    def gen(l,b,n):
        a=rng.choice([-1.,1.],size=(n,4))
        y=np.vstack([np.zeros(4),a[:-1]])@q*l
        return .5+(np.clip(.5+np.c_[.18*a,.18*y+rng.normal(0,.03,y.shape),b*.25*np.array([1,-1,-1,1])+rng.normal(0,.03,y.shape)],0,1)-.5)@p
    train=np.vstack([gen(l,rng.choice([-1,1]),512) for l in law])
    signs=np.vstack([[np.where(np.isin(np.arange(4),c),-1,1) for c in combinations(range(4),2)],singles]).repeat(2,0)
    z=np.stack([gen(l,(-1)**i,64) for i,l in enumerate(signs)])
    return train,z,p[4:8],np.linalg.qr(rng.normal(size=(12,4)))[0].T,signs
def run(k):
    data=[];cost=[];align=[]
    for count in [1,4]:
        train,z,b,r,s=world(k,count)
        d=runnet(train,z,b,r)
        np.savez(here/f'raw{k}_{count}.npz',**d)
        align.append(np.abs(d['basis']@b.T).max(1).mean(1))
        for st,end in [(0,12),(12,20)]:
            for l,h in [(16,48),(0,16)]:
                for sel in [b,np.eye(12)]:
                    err=d['pred'][st:end,l:h]-z[st:end,l:h,None]
                    e=((err@sel.T)**2).mean(-1)
                    cost.append(e.mean((0,1)))
                    def ex(u,v):
                        i=st+u;t=l+v
                        return dict(i=i,t=t,x=z[i,t-1] if t else train[-1],truth=z[i,t],pred=d['pred'][i,t],which=d['choices'][i,t],whole=d['whole'][i,t],s=s[i],overlap=np.abs(d['basis']@b.T))
                    data.append([ex(0,0),ex(*np.unravel_index(e[:,:,0].argmax(),e.shape[:2]))])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,align=align,win=cost[:,0]<cost[:,6]),cost
def stats(a):
    idx=np.random.default_rng([867,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
