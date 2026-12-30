import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r853.unit import *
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
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[8192:14336]
    code=bits('434/code.txt',36864*k+12288,6144)
    prose=bits('618/corpus.txt',122880+9216*k,6144)
    r=np.random.default_rng([853,k])
    lengths=np.stack([r.permutation([768,896,1024,1024,1152,1280]) for _ in range(3)])
    x=np.vstack([z for triple in zip(*[np.split(t,a.cumsum()[:-1]) for t,a in zip([ink,code,prose],lengths)]) for z in triple])
    m=r.random(x.shape).argsort(1)<6
    visit=np.repeat(np.arange(18),lengths.T.ravel()//8)
    return x.reshape(-1,8,12),m.reshape(-1,8,12),visit
def run(k):
    x,m,v=stream(k)
    with np.load(here.parent/f'852/raw{k}.npz') as old:D=learn(old,x,m,v%3,k)
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[];routing=[]
    for j in range(3):
        visits=[np.flatnonzero(v==l) for l in (9+j,12+j,15+j)]
        routing.append(D['sel'][np.concatenate(visits),:4].mean(0))
        for ix in [np.concatenate([b[:8] for b in visits]),np.concatenate(visits)]:
            for slow in [False,True]:
                def ex(i,t):
                    return dict(i=i,t=t,x=np.where(m[i],x[i],-1),past=D['past'][i],features=D['features'][i],truth=x[i].mean(0) if slow else x[i,t],pred=D['S'][i] if slow else D['P'][i,t],sel=D['sel'][i])
                if slow:e=((D['S'][ix]-x[ix].mean(1)[:,None])**2).mean(2)[:,None]
                else:e=((D['P'][ix]-x[ix,:,None])**2).mean(3)
                l,t=np.unravel_index(e[:,:,0].argmax(),e.shape[:2])
                cost.append(e.mean((0,1)));data.append([ex(ix[0],0),ex(ix[l],t)])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,routing=routing,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([853,1]).integers(0,12,(50000,12))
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
