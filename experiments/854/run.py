import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r854.unit import *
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
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[14336:18432]
    code=bits('434/code.txt',36864*k+21504,4096)
    prose=bits('618/corpus.txt',233472+6144*k,4096)
    x=np.vstack([z[j:j+1024] for j in (0,1024,2048,3072) for z in [ink,code,prose]])
    m=np.random.default_rng([854,k]).random(x.shape).argsort(1)<6
    return x.reshape(-1,8,12),m.reshape(-1,8,12)
def run(k):
    x,m=stream(k)
    with np.load(here.parent/f'853/raw{k}.npz') as old:D=learn(old,x,m)
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[]
    for j in range(3):
        ix=np.arange(768,1536)
        ix=ix[(ix//128%3==j)&(ix%128!=127)]
        for h in [0,1,2]:
            def ex(i):
                return dict(i=i,x=np.where(m[i],x[i],-1),past=D['past'][i],hist=D['hist'][i],truth=x[i] if h==2 else x[i+1,3*h],pred=D['Z'][i] if h==2 else D['P'][i,h],prior=D['prior'][i]+.5,revised=D['Z'][i])
            if h==2:e=(((D['Z'][ix]-x[ix,None])**2)*(~m[ix,None])).mean((2,3))*2
            else:e=((D['P'][ix,h]-x[ix+1,None,3*h])**2).mean(2)
            cost.append(e.mean(0));data.append([ex(ix[0]),ex(ix[e[:,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([854,1]).integers(0,12,(50000,12))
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
