import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r866.unit import *
from itertools import combinations
def world(k,count):
    rng=np.random.default_rng([866,k])
    p=rng.permutation(12);q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    first=(-1)**k
    law=first*(-1)**np.arange(count)
    bg=law*np.where(np.arange(count)//2%4==3,-1,1)
    def gen(l,b,n):
        a=rng.choice([-1.,1.],size=(n,4))
        y=np.vstack([np.zeros(4),a[:-1]])@q*l
        return np.clip(.5+np.c_[.18*a,.18*y+rng.normal(0,.03,y.shape),b*.25*np.array([1,-1,-1,1])+rng.normal(0,.03,y.shape)],0,1)[:,p]
    train=np.vstack([gen(l,b,512) for l,b in zip(law,bg)])
    cases=[(np.full(4,l),b,0 if l!=b else 2) for l in [-1,1] for b in [-1,1]]
    cases+=[(np.where(np.isin(np.arange(4),c),-1,1),b,1) for c in combinations(range(4),2) for b in [-1,1]]
    order=rng.permutation(16)
    signs,back,group=map(np.array,zip(*(cases[i] for i in order)))
    z=np.stack([gen(l,b,128) for l,b in zip(signs,back)])
    wt=np.ones((16,count*4,12))
    wt[:,:,4:8]=law.repeat(4)[None,:,None]==signs[:,None]
    return train,z,wt[:,:,p]/wt[:,:,p].sum(1,keepdims=True),group,(p>=4)&(p<8),signs,back
def run(k):
    data=[];cost=[]
    for count in [8,32]:
        train,z,wt,g,mask,s,b=world(k,count)
        d=test(train,z,wt)
        np.savez(here/f'raw{k}_{count}.npz',**d)
        for group in [1,0,2]:
            for l,r in [(16,48),(0,16)]:
                for sel in [mask,np.ones(12,bool)]:
                    inds=np.where(g==group)[0]
                    e=((d['pred'][inds,l:r]-z[inds,l:r,None])[:,:,:,sel]**2).mean(-1)
                    cost.append(e.mean((0,1)))
                    def ex(u,v):
                        i=inds[u];t=l+v
                        return dict(i=i,t=t,x=z[i,t-1] if t else train[-1],truth=z[i,t],pred=d['pred'][i,t],mask=mask,which=d['which'][i,t],s=s[i],b=b[i])
                    data.append([ex(0,0),ex(*np.unravel_index(e[:,:,0].argmax(),e.shape[:2]))])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([866,1]).integers(0,12,(50000,12))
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
