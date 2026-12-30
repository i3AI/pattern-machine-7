import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r876.unit import *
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
def sample(k):
    x,o=sample872(k);x=x.reshape(-1,12)
    return x,o,np.random.default_rng([876,k]).random(x.shape).argsort(1)<np.repeat([8,4,8],24576)[:,None]
def run(k):
    x,o,m=sample(k);d=online(x,m)
    np.savez(here/f'raw{k}.npz',**d)
    cost=[];data=[]
    for v in range(3):
        for j in range(3):
            lo=24576*v+8192*o.argsort()[j]
            for h in [1,32]:
                ix=np.arange(lo,lo+8192,h)
                pred=d['p'][ix] if h==1 else d['s'][ix//8]
                y=x[lo:lo+8192].reshape(-1,h,12).mean(1)
                e=((pred-y[:,None])**2).mean(2)
                cost.append(e.mean(0))
                def ex(t):
                    i=ix[t];l=max(i-8,0)
                    return dict(i=i,obs=np.where(m[l:i],x[l:i],-1),prior=d['p'][l:i],fast=d['f'][i],slow=d['s'][i//8],w=d['w'][i//64,:,0],truth=y[t],pred=pred[t])
                data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,3]),cost
def stats(a):
    idx=np.random.default_rng([876,1]).integers(0,12,(50000,12))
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
