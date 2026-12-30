import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r871.unit import *
from itertools import combinations
def source(k):
    r=np.random.default_rng([870,k])
    p=np.linalg.qr(r.normal(size=(12,12)))[0];q=np.linalg.qr(r.normal(size=(4,4)))[0]
    from itertools import product
    signs=np.array(list(product([-1,1],repeat=4)))
    for j in [-1,1,-1]:
        for _ in range(16):r.permutation(signs[np.prod(signs,1)==j])
    shift=r.choice([1,3]);flip=r.permutation([1,1,-1,-1])
    r=np.random.default_rng([871,k])
    def gen(n,h,modifier):
        l=np.vstack([r.permutation(signs[np.prod(signs,1)==h]) for _ in range(n//8)])
        t=np.roll(l,shift,axis=1)*flip*modifier
        a=r.choice([-1.,1.],(n*64+1,4))
        y=(a[:-1].reshape(n,64,4)@q)*np.stack([l,t],1).repeat(32,1)
        bg=r.choice([-1.,1.],(n,1,1))*.25*np.array([1,-1,-1,1])
        z=np.concatenate([a[1:].reshape(n,64,4)*.18,y*.18+r.normal(0,.03,y.shape),bg+r.normal(0,.03,y.shape)],2)
        z=.5+np.clip(z,-.5,.5)@p
        return measure(z[:,:32],z[:,32:]),z[:,31],z[:,32]
    mods=np.array([np.ones(4),-np.ones(4)]+[np.where(np.isin(np.arange(4),i),-1,1) for i in combinations(range(4),2)])
    second=gen(128,-1,-1)[0]
    raw,x,y=map(np.stack,zip(*(gen(32,1,u) for u in mods)))
    return second,raw,x,y,p[4:8],mods
def run(k):
    second,raw,x,y,p,mods=source(k)
    cost=[];data=[]
    for n in [32,96]:
        with np.load(here.parent/f'870/raw{k}_{n}.npz') as old:
            train=np.concatenate([old['raw'][-128:],second])
            d=study(train,raw,x,old['aligned'][-1],old['centers'][-1])
        np.savez(here/f'raw{k}_{n}.npz',**d)
        for lo,hi in [(2,8),(0,1),(1,2)]:
            for start,end in [(8,32),(0,8)]:
                for basis in [p,np.eye(12)]:
                    err=d['pred'][lo:hi,start:end]-y[lo:hi,start:end,None]
                    e=((err@basis.T)**2).mean(-1)
                    cost.append(e.mean((0,1)))
                    def ex(i,j):
                        i+=lo;j+=start
                        return dict(i=i,t=j,x=x[i,j],truth=y[i,j],pred=d['pred'][i,j],chosen=d['choice'][i,j],code=d['code'][i,j,0],out=d['codes'][i,j],mod=mods[i])
                    data.append([ex(0,0),ex(*np.unravel_index(e[:,:,0].argmax(),e.shape[:2]))])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([871,1]).integers(0,12,(50000,12))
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
