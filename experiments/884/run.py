import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r884.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def samplebase(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    from itertools import permutations
    order=np.array(list(permutations(range(3)))[k%6])
    z=np.stack([digits(k)[:,1:13,1:13].reshape(-1,12)[:24576],bits('434/code.txt',36864*k,24576),bits('618/corpus.txt',36864*k,24576)])
    return z.reshape(3,2,12288,12)
def sample(k,n):
    rng=np.random.default_rng([881,k,n])
    a=samplebase(k)[:,:n//36].transpose(2,1,0,3).reshape(12288,n)
    p=np.stack([rng.permutation(n),rng.permutation(n)])
    x=np.vstack([a[:6144,p[0]],a[6144:,p[1]]])
    return x,rng.random(x.shape)<.5,p
periods=[(4096,6144),(6144,7168),(10240,12288)]
def source(k,n):
    x,m,p=sample(k,n)
    with np.load(here.parent/f'883/raw{k}_{n}.npz') as d:return x,m,p,d['contacts']
times=[5888,6912,12032]
def run(k):
    cost=[];data=[];same=[]
    for n in [36,72]:
        x,m,p,links=source(k,n)
        for t in times:
            route=p[int(t>6144)]
            d=evaluate(x,m,route,links[t//256],t,[884,k,n,t])
            np.savez(here/f'raw{k}_{n}_{t}.npz',anchors=d['anchors'],sim=d['sim'])
            for j in range(3):
                mask=d['free']&((route//12%3)==j)[None,:]
                e=d['err'][mask];cost.append(e.mean(0));same.append(d['same'][mask].mean(0))
                def ex(u):
                    a,i=np.argwhere(mask)[u]
                    q=d['anchors'][a]
                    return dict(i=i,anchor=q,ports=links[t//256,:,i,:4],truth=route[i]//12,pred=d['sim'][:,i,q],loss=e[u])
                data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,same=same,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([884,1]).integers(0,12,(50000,12))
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
