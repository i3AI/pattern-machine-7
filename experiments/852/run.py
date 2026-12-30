import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r852.unit import *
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
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[4096:8192]
    code=bits('434/code.txt',36864*k+6144,4096)
    prose=bits('618/corpus.txt',6144*(k+1),4096)
    x=np.vstack([z[j:j+1024] for j in (0,1024,2048,3072) for z in [ink,code,prose]])
    r=np.random.default_rng([852,k])
    m=r.random(x.shape).argsort(1)<6
    shift=np.zeros((12,12));shift[3:9]=r.choice([-.22,.22],(6,12))
    x=.5+.5*(x-.5)+shift.repeat(1024,0)
    return x.reshape(-1,8,12),m.reshape(-1,8,12),prev.stream(k)[-2],shift.repeat(128,0)
def run(k):
    x,m,ref,shift=stream(k)
    with np.load(here.parent/f'851/raw{k}.npz') as old:D=learn(old,x,m,ref,shift)
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[]
    for j in range(3):
        b=np.arange(len(x))
        for a in [((b>=384)&(b<1152)),b>=1152]:
            ix=b[a&(b//128%3==j)]
            for h in [np.array([0]),np.arange(1,8)]:
                def ex(i,t):
                    return dict(i=i,t=t,x=np.where(m[i],x[i],-1),past=D['initial'][i],hist=D['hist'][i],truth=x[i,t],pred=D['P'][i,t],r=D['R'][i],alpha=D['weights'][i,t])
                e=((D['P'][ix][:,h]-x[ix][:,h,None])**2).mean(3)
                l,t=np.unravel_index(e[:,:,0].argmax(),e.shape[:2])
                cost.append(e.mean((0,1)));data.append([ex(ix[0],h[0]),ex(ix[l],h[t])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,probes=D['probes'],win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([852,1]).integers(0,12,(50000,12))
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
