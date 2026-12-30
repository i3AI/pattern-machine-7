import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r858.unit import *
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
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[0:5120]
    code=bits('434/code.txt',36864*k+16384,5120)
    prose=bits('618/corpus.txt',98304+7680*k,5120)
    x=np.vstack([z[j:j+1024] for j in range(0,5120,1024) for z in [ink,code,prose]])
    x=x.reshape(-1,8,12)
    return x,np.random.default_rng([858,k]).random(x.shape).argsort(2)
def run(k):
    x,order=stream(k)
    with np.load(here.parent/f'857/raw{k}.npz') as old:D=live(old,x,order)
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[];coverage=[]
    for j in range(3):
        b=np.arange(len(x))
        for a in [(b>=768)&(b<1536),b>=1536]:
            ix=b[a&(b//128%3==j)]
            if ix[0]<1536:coverage.append(D['mask'][ix].mean((0,1)))
            err=(D['P'][ix]-x[ix,:,None])**2
            for l,e in enumerate([err,err*(~D['mask'][ix]),(D['S'][ix,None]-x[ix].mean(1)[:,None,None,:])**2]):
                def ex(i,t):
                    return dict(i=i,t=t,truth=x[i].mean(0) if l==2 else x[i,t],pred=D['S'][i] if l==2 else D['P'][i,t],risk=D['risk'][i,t],mask=D['mask'][i,t],cal=D['cal'][i,t],order=order[i,t])
                y,t=np.unravel_index(e.mean(3)[:,:,0].argmax(),e.shape[:2])
                cost.append(e.mean((0,1,3)));data.append([ex(ix[0],0),ex(ix[y],t)])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,coverage=coverage,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([858,1]).integers(0,12,(50000,12))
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
