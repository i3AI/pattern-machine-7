import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r850.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source849",here.parent/'849/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def stream(k,w):
    r=np.random.default_rng([850,k,w])
    _,_,maps,g,_=prev.stream(k,w)
    wire=prev.prev.prev.stream(k,w)[3].argmax(2)
    with np.load(here.parent/f'849/raw{k}_{w}.npz') as old:
        bank=old['W'][[0,35],0]
        assert np.array_equal(old['g'],g)
    switch=np.r_[False,r.random(3071)<.04]
    context=switch.cumsum()%2
    h=g[context*1920]
    pair=r.integers(2,size=(len(h),2))
    op=wire[np.take_along_axis(pair,h,1),np.arange(w)]
    a=[r.integers(2,size=op.shape)]
    for j in range(7):a.append(np.take_along_axis(a[-1],op,1)^(r.random(op.shape)<.08))
    return np.stack(a,1),r.random((len(h),5,w)).argsort(2)<w//2,maps,bank,context,pair,switch
def splits(pair,switch):
    mix=pair[:,0]!=pair[:,1];i=np.arange(len(pair))
    early=np.convolve(switch,np.ones(8))[:len(i)]>0
    return [i[(i>=1536)&u] for u in [mix,~mix,mix&early]]
def run(k):
    cost=[];data=[];acc=[];counts=[]
    for w in [12,48]:
        x,m,maps,bank,context,pair,switch=stream(k,w)
        D=learn(np.where(m,2.*x[:,:5]-1,0),maps,bank,context)
        np.savez(here/f'raw{k}_{w}.npz',**D)
        counts.append(switch[1536:].sum())
        for ix in splits(pair,switch):
            acc.append(((D['choice'][ix]>0)==context[ix,None]).mean(0))
            for j,h in enumerate([5,7]):
                def ex(i):
                    return dict(i=i,x=np.where(m[i],x[i,:5],-1),truth=x[i,h],pred=D['P'][i,j],e=D['e'][i],groups=context[i],s=D['s'][i],choice=D['choice'][i],hist=D['e'][i-8:i],recent=D['err'][i-8:i])
                e=((D['P'][ix,j]-x[ix,None,h])**2).mean(2)
                cost.append(e.mean(0));data.append([ex(ix[0]),ex(ix[e[:,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,acc=acc,counts=counts,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([850,1]).integers(0,12,(50000,12))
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
