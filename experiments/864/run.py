import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r864.unit import *
import importlib.util
spec=importlib.util.spec_from_file_location("source861",here.parent/'861/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def sample864(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    z=np.stack([digits(k)[:,1:13,1:13].reshape(-1,12)[:8192],bits('434/code.txt',36864*k,8192),bits('618/corpus.txt',36864*k,8192)]).reshape(3,1024,8,12)
    p=prev.sample(k)[2]
    r=np.random.default_rng([864,k])
    m=r.random((3,1024,2,8,12)).argsort(4)<6
    return np.stack([z,np.take_along_axis(z,p[:,None,None],3)],2),m,p
def newcomer(k,j,x):
    r=np.random.default_rng([864,k,j])
    p=r.permutation(12)
    return np.where(r.random((8192,12)).argsort(1)<6,x[:,0].reshape(-1,12)[:,p]-.5,0)
def run(k):
    x,m,p=sample864(k);cost=[];data=[]
    for j in range(3):
        c=newcomer(k,j,x[j])
        with np.load(here.parent/f'862/raw{k}_{j}.npz') as w,np.load(here.parent/f'863/raw{k}_{j}_0.npz') as old:
            d=runnet(x[j],m[j],c,w['fast'],w['upper'],dict(old))
        np.savez(here/f'raw{k}_{j}.npz',**d)
        for l,y in enumerate([x[j,833:,0,0],x[j,833:,0].mean(1)]):
            pred=d['pred'][l];e=((pred-y[:,None])**2).mean(2)
            def ex(i):
                return dict(i=i+832,c=c.reshape(-1,8,12)[832+i],reps=d['reps'][i],inputs=d['inputs'][i],pred=pred[i],truth=y[i])
            cost.append(e.mean(0));data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,3]),cost
def stats(a):
    idx=np.random.default_rng([864,1]).integers(0,12,(50000,12))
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
