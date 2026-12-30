import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r855.unit import *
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
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[18432:22528]
    code=bits('434/code.txt',36864*k+27648,4096)
    prose=bits('618/corpus.txt',307200+6144*k,4096)
    x=np.vstack([z[j:j+1024] for j in (0,1024,2048,3072) for z in [ink,code,prose]])
    m=np.random.default_rng([855,k]).random(x.shape).argsort(1)<6
    return x.reshape(-1,8,12),m.reshape(-1,8,12),prev.stream(k)[-2]
def run(k):
    x,m,ref=stream(k)
    with np.load(here.parent/f'854/raw{k}.npz') as old:D=learn(old,x,m,ref)
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[]
    for j in range(3):
        ix=np.arange(768,1536)
        ix=ix[ix//128%3==j]
        for slow in [False,True]:
            def ex(i,t):
                q=D['q'][i].copy()
                for l in range(t):
                    q[:,:12]=q[:,12:24];q[:,12:24]=np.where(m[i,l],x[i,l]-.5,0.)
                    q[:7,25:37]=D['P'][i,l,:7]-.5
                return dict(i=i,t=t,features=D['u'][i] if slow else q,truth=x[i].mean(0) if slow else x[i,t],pred=D['S'][i] if slow else D['P'][i,t],off=D['noslow'][i] if slow else D['nocross'][i,t])
            if slow:e=((D['S'][ix]-x[ix].mean(1)[:,None])**2).mean(2)[:,None]
            else:e=((D['P'][ix]-x[ix,:,None])**2).mean(3)
            l,t=np.unravel_index(e[:,:,0].argmax(),e.shape[:2])
            cost.append(e.mean((0,1)));data.append([ex(ix[0],0),ex(ix[l],t)])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,probes=D['probes'],win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([855,1]).integers(0,12,(50000,12))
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
