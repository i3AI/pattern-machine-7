import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r860.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source845",here.parent/'845/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[:18432]
    code=bits('434/code.txt',36864*k,18432)
    prose=bits('618/corpus.txt',36864*k,18432)
    pool=np.stack([ink,code,prose]).reshape(3,12,192,8,12)
    r=np.random.default_rng([860,k])
    age=np.arange(576)[:,None]+r.integers(64,size=12)
    source=(age//64+r.integers(3,size=12))%3
    idx=np.zeros_like(source)
    for j in range(3):idx+=((source==j).cumsum(0)-1)*(source==j)
    x=pool[source,np.arange(12),idx]
    return x,r.random(x.shape).argsort(3)<6,source,age%64,idx
def run(k):
    x,m,src,age,idx=stream(k)
    cost=[];data=[];diag=[]
    for n in (3,12):
        with np.load(here.parent/f'859/raw{k}.npz') as old:D=population(old,x[:,:n],m[:,:n],src[:,:n])
        np.savez(here/f'raw{k}_{n}.npz',**D)
        same=src[:,:n,None]==src[:,None,:n]
        correct=(D['links']*same[:,None]).sum(3).transpose(0,2,1)
        for early in [True,False]:
            mask=((age[:,:n]<4)==early)&(np.arange(576)[:,None]>=192)
            b,a=np.where(mask)
            avail=same.sum(2)>1
            for slow in [False,True]:
                def ex(i,j,t):
                    return dict(i=i,j=j,t=t,truth=x[i,j].mean(0) if slow else x[i,j,t],pred=D['S'][i,:,j] if slow else D['P'][i,:,j,t],sources=src[i,:n],links=D['links'][i,:,j],inputs=D['u' if slow else 'q'][i,:,j],view=np.where(m[i,j],x[i,j],-1))
                if slow:e=((D['S'][b,:,a]-x[b,a].mean(1)[:,None])**2).mean(2)[:,None]
                else:e=((D['P'][b,:,a].transpose(0,2,1,3)-x[b,a,:,None])**2).mean(3)
                l,t=np.unravel_index(e[:,:,0].argmax(),e.shape[:2])
                data.append([ex(b[0],a[0],0),ex(b[l],a[l],t)])
                cost.append(e.mean((0,1)))
                diag.append(dict(available=avail[mask].mean(),match=correct[mask].mean(0),conditional=correct[mask&avail].mean(0) if (mask&avail).any() else None,source=[e[src[b,a]==j].mean((0,1)) for j in range(3)]))
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,diag=diag,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([860,1]).integers(0,12,(50000,12))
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
