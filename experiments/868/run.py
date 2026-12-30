import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r868.unit import *
from itertools import combinations
def world(k,count):
    rng=np.random.default_rng([868,k])
    p=np.linalg.qr(rng.normal(size=(12,12)))[0];q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    from itertools import product
    odd=np.array([v for v in product([-1,1],repeat=4) if np.prod(v)==-1])
    even=np.array([v for v in product([-1,1],repeat=4) if np.prod(v)==1])
    order=[]
    for _ in range(10):
        a=rng.permutation(8)
        if order and a[0]==order[-1]:a[:2]=a[1::-1].copy()
        order.extend(a)
    duration=rng.integers(384,897,len(order))
    laws=np.repeat(odd[order],duration,0)[:96*256]
    bg=np.repeat(rng.choice([-1,1],len(order)),duration)[:96*256,None]
    def gen(l,b,n,prior):
        a=rng.choice([-1.,1.],size=(n,4))
        y=np.vstack([prior,a[:-1]])@q*l
        return .5+(np.clip(.5+np.c_[.18*a,.18*y+rng.normal(0,.03,y.shape),b*.25*np.array([1,-1,-1,1])+rng.normal(0,.03,y.shape)],0,1)-.5)@p,a
    a,u=gen(laws,bg,len(laws),np.zeros(4))
    train=a[:count*256]
    signs=np.vstack([even[1:-1],even[[0,-1]]]).repeat(2,0)
    z=np.stack([gen(l,(-1)**i,64,u[len(train)-1])[0] for i,l in enumerate(signs)])
    return train,z,p,signs,laws[:len(train)]
def run(k):
    data=[];cost=[];align=[]
    for count in [32,96]:
        train,z,p,s,laws=world(k,count);b=p[4:8]
        d=runnet(train,z,p)
        np.savez(here/f'raw{k}_{count}.npz',**d)
        align.append(np.abs(d['basis']@b.T).max(1).mean(1))
        for st,end in [(0,12),(12,16)]:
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
    return dict(k=k,cost=cost,data=data,align=align,win=cost[:,0]<cost[:,5]),cost
def stats(a):
    idx=np.random.default_rng([868,1]).integers(0,12,(50000,12))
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
