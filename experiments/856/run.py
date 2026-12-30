import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r856.unit import *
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
    ink=digits(k)[:,1:13,1:13].reshape(-1,12)[22528:28672]
    code=bits('434/code.txt',36864*k,6144)
    prose=bits('618/corpus.txt',18432*k+6144,6144)
    x=np.vstack([z[j:j+1024] for j in range(0,6144,1024) for z in [ink,code,prose]])
    x=x.reshape(-1,8,12)
    r=np.random.default_rng([856,k])
    m=r.random(x.shape).argsort(2)<6
    m[1536:]=((np.arange(12)-r.integers(12,size=(768,1,1)))%12<6)
    return x,m
def run(k):
    x,m=stream(k)
    with np.load(here.parent/f'855/raw{k}.npz') as old:D=live(old,x,m)
    D.update(ask(D['state'],x,m,k))
    np.savez(here/f'raw{k}.npz',**D)
    cost=[];data=[];base=[]
    truth=np.roll(x.mean(1),-1,axis=0)-x.mean(1)
    for j in range(3):
        for a in (768,1536):
            b=valid(a,a+768);b=b[b//128%3==j]
            base.append([((D['P'][b]-x[b])**2).mean(),((D['S'][b]-x[b].mean(1))**2).mean()])
        ix=b
        p=D['pred'][ix];y=truth[ix];pair=D['pair'][ix]
        act=np.take_along_axis(p,pair[:,None],2).argmax(2)
        val=np.take_along_axis(y,pair,1)
        reg=val.max(1)[:,None]-np.take_along_axis(val,act,1)
        for e in [reg,((p-y[:,None])**2).mean(2)]:
            def ex(i):
                return dict(i=i,pred=D['pred'][i],truth=truth[i],state=D['state'][i],pair=D['pair'][i],channels=D['channels'][i],sel=D['selected'])
            cost.append(e.mean(0));data.append([ex(ix[0]),ex(ix[e[:,0].argmax()])])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,base=base,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([856,1]).integers(0,12,(50000,12))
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
