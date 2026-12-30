import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r869.unit import *
from itertools import combinations
def world(k):
    rng=np.random.default_rng([868,k])
    p=np.linalg.qr(rng.normal(size=(12,12)))[0];q=np.linalg.qr(rng.normal(size=(4,4)))[0]
    rng=np.random.default_rng([869,k])
    from itertools import product
    signs=np.array(list(product([-1,1],repeat=4)))
    laws=np.vstack([rng.permutation(signs[np.prod(signs,1)==j]) for j in [-1,1] for _ in range(16)])
    nxt=np.roll(laws,rng.choice([1,3]),axis=1)*rng.permutation([1,1,-1,-1])
    a=rng.choice([-1.,1.],(256,65,4))
    y=(a[:,:64]@q)*np.stack([laws,nxt],1).repeat(32,1)
    bg=rng.choice([-1.,1.],(256,1,1))*.25*np.array([1,-1,-1,1])
    z=np.concatenate([a[:,1:]*.18,y*.18+rng.normal(0,.03,y.shape),bg+rng.normal(0,.03,y.shape)],2)
    z=.5+np.clip(z,-.5,.5)@p
    with np.load(here.parent/f'868/raw{k}_96.npz') as old:
        assert np.array_equal(p,old['basis'][4])
        return z[:,:32],z[:,32:],old['weights'],old['basis'][[0,1,4]],laws,nxt
def run(k):
    x,y,w,f,l,t=world(k)
    cost=[];data=[]
    for n in [16,128]:
        d=forecast(x,y,w,f,n,np.random.default_rng([869,k,n]).permutation(n))
        np.savez(here/f'raw{k}_{n}.npz',**d)
        for h in [1,8]:
            for sel in [f[2,4:8],np.eye(12)]:
                err=d['pred'][:,:,:h]-y[128:,None,:h]
                e=((err@sel.T)**2).mean((2,3))
                cost.append(e.mean(0))
                def ex(i):
                    return dict(i=i,x=x[i+128,-1],truth=y[i+128,0],pred=d['pred'][i,:,0],codes=d['codes'][i],before=l[i+128],after=t[i+128])
                data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([869,1]).integers(0,12,(50000,12))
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
