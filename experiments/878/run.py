import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r878.unit import *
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
def previous(k):
    x,o=sample872(k);x=x.reshape(-1,12)
    return x,o,np.random.default_rng([876,k]).random(x.shape).argsort(1)<np.repeat([8,4,8],24576)[:,None]
def sample(k):
    x,o,m=previous(k)
    cut=np.arange(0,len(x),128)+np.random.default_rng([877,k]).integers(16,105,len(x)//128)
    region=np.full(len(x),2)
    region[cut[:,None]+np.arange(2)]=-1
    region[cut[:,None]+np.arange(2,8)]=0
    region[cut[:,None]+np.arange(8,16)]=1
    m[region<=0]=False
    return x,o,m,region
def setup(k):
    x,o,m,_=sample(k)
    ix=np.arange(len(x),step=32);ix=ix[ix%8192>=64]
    with np.load(here.parent/f'877/raw{k}.npz') as d:
        a=summaries(x,m,ix,d['f'][:,1],d['s'][:,1])
    return x,o,m,ix,a
def run(k):
    x,o,m,ix,features=setup(k)
    pre=ix<24576;test=ix>=49152
    g,v=labels(x,m,ix,8);y,z=labels(x,m,ix,32)
    basis,a=encode(features,g,v,pre)
    ids=ix[test];src=o[(ids//8192)%3]
    u=x[ids[:,None]+np.arange(32)]
    truth=np.c_[u.mean(1),u.var(1)]
    cost=[];data=[]
    for n in [16,128]:
        train=np.where(~(test|pre))[0].reshape(3,-1)[:,np.linspace(0,253,n,dtype=int)].ravel()
        d=study(a,basis,train,test,y,z)
        np.savez(here/f'raw{k}_{n}.npz',**d,basis=basis,train=train)
        for j in range(3):
            q=np.where(src==j)[0]
            for sl in [slice(12,24),slice(0,12)]:
                pred=d['pred'][q,:,sl]
                e=((pred-truth[q,None,sl])**2).mean(2)
                cost.append(e.mean(0))
                def ex(t):
                    i=q[t];h=np.where(test)[0][i]
                    return dict(i=ids[i],x=features[h],code=a[h]@basis,pred=pred[t],truth=truth[i,sl])
                data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,3]),cost
def stats(a):
    idx=np.random.default_rng([878,1]).integers(0,12,(50000,12))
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
