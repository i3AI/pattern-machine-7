import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r873.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def sample872(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    from itertools import permutations
    order=np.array(list(permutations(range(3)))[k%6])
    z=np.stack([digits(k)[:,1:13,1:13].reshape(-1,12)[:24576],bits('434/code.txt',36864*k,24576),bits('618/corpus.txt',36864*k,24576)])
    return z[order].reshape(3,3,256,32,12).transpose(1,0,2,3,4).reshape(-1,32,12),order
def source(k):
    a,order=sample872(k)
    with np.load(here.parent/f'872/raw{k}.npz') as old:
        x,u,m=[old['pred'][:,i].reshape(-1,12) for i in (6,0,8)]
    return x,u,m,a[768:].reshape(-1,12),order
def split(j,order):
    i=order.argsort()[j]
    train=np.where(np.arange(24576)//8192!=i)[0]
    test=np.arange(8192)+24576+8192*i
    return train,test
def run(k):
    x,u,m,y,order=source(k)
    data=[];cost=[]
    for j in range(3):
        train,test=split(j,order)
        d=predict(x,u,m,y,train,test)
        np.savez(here/f'raw{k}_{j}.npz',**d)
        for n in [512,8192]:
            e=((d['pred'][:n]-y[test[:n],None])**2).mean(2)
            cost.append(e.mean(0))
            def ex(t):
                i=test[t]
                return dict(i=i,x=x[i],u=u[i],m=m[i],truth=y[i],pred=d['pred'][t],weight=d['h'][t])
            data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,3]),cost
def stats(a):
    idx=np.random.default_rng([873,1]).integers(0,12,(50000,12))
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
