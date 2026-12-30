import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r861.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source860",here.parent/'860/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def sample(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    x=np.stack([digits(k)[:,1:13,1:13].reshape(-1,12)[18432:19968],bits('434/code.txt',36864*k+27648,1536),bits('618/corpus.txt',36864*k+27648,1536)]).reshape(3,192,8,12).transpose(1,0,2,3)
    r=np.random.default_rng([861,k])
    p=[]
    while len(p)<3:
        q=r.permutation(12)
        if (q!=np.arange(12)).all():p.append(q)
    return x,r.random(x.shape).argsort(3)<6,np.stack(p),r.random((12,12)).argsort(1)
def run(k):
    x,m,p,perm=sample(k)
    a,b,*_=prev.stream(k)
    with np.load(here.parent/f'859/raw{k}.npz') as old,np.load(here.parent/f'860/raw{k}_12.npz') as donors:
        w,u=inherit(old,donors,a,b,k,perm)
    d,data=trial(x,m,w,u,p)
    np.savez(here/f'raw{k}.npz',**d,init=w,slow=u)
    cost=d['scores'].mean(1)
    return dict(k=k,cost=cost,data=data,source=d['scores'],win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([861,1]).integers(0,12,(50000,12))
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
