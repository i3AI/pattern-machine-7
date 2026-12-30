import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r849.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source848",here.parent/'848/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def stream(k,w):
    x,m,maps,g,_,_,rule,wire=prev.stream(k,w)
    r=np.random.default_rng([849,k,w])
    new=r.permutation(w)%2
    h=np.repeat(np.stack([g,new,g]),[1920,768,768],axis=0)
    pair=r.integers(2,size=(1536,2))
    op=wire[np.take_along_axis(pair,h[1920:],1),np.arange(w)]
    a=[r.integers(2,size=op.shape)]
    for j in range(7):a.append(np.take_along_axis(a[-1],op,1)^(r.random(op.shape)<.08))
    return np.vstack([x[:1920],np.stack(a,1)]),np.vstack([m[:1920],r.random((1536,5,w)).argsort(2)<w//2]),maps,h,pair
def splits(pair):
    mix=pair[:,0]!=pair[:,1];i=np.arange(len(pair))
    return [np.arange(384)]+[384+i[mix&(i>=s)&(i<s+192)] for s in [0,576,768,1344]]+[384+i[~mix]]
def run(k):
    cost=[];data=[]
    for w in [12,48]:
        x,m,maps,g,pair=stream(k,w)
        D=learn(np.where(m,2.*x[:,:5]-1,0),maps,g)
        np.savez(here/f'raw{k}_{w}.npz',**D)
        for ix in splits(pair):
            for j,h in enumerate([5,7]):
                def ex(i):
                    return dict(i=i+1536,x=np.where(m[i+1536],x[i+1536,:5],-1),truth=x[i+1536,h],pred=D['P'][i,j],e=D['e'][i+1536],groups=g[i+1536],s=D['s'][i])
                e=((D['P'][ix,j]-x[ix+1536,None,h])**2).mean(2)
                cost.append(e.mean(0));data.append([ex(ix[0]),ex(ix[e[:,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([849,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
