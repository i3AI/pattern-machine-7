import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r886.unit import *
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
periods=[(t+l,t+h) for t in [0,6144] for l,h in [(4096,5120),(5120,5376),(5632,6144)]]
def run(k):
    cost=[];data=[];rates=[]
    for n in [36,72]:
        x,_,p=sample(k,n);order=schedule(k,n,len(x))
        d=live(x,order,[886,k,n,1]);np.savez(here/f'raw{k}_{n}.npz',**d)
        audit=np.zeros_like(x,bool);np.put_along_axis(audit,order[:,:n//4],True,1)
        m=d['mask']
        for lo,hi in periods:
            route=p[int(lo>=6144)]
            for j in range(3):
                ix=np.where((route//12)%3==j)[0]
                rates.append(m[lo:hi,:,ix].mean((0,2)))
                for l in [1,0]:
                    mask=audit[lo:hi,ix]
                    pred=d['pred'][lo:hi,:,l][:,:,ix]
                    e=((pred-x[lo:hi,None,ix])**2)*mask[:,None]
                    cost.append(e.sum((0,2))/mask.sum())
                    def ex(t):
                        i=lo+t
                        return dict(i=i,site=ix,obs=np.where(m[i],x[i],-1),prev=np.where(m[i-1],x[i-1],-1),partners=d['contacts'][i//256][:,ix],truth=x[i,ix],pred=pred[t],sel=mask[t])
                    data.append([ex(mask.any(1).argmax()),ex((e[:,0].sum(1)/np.maximum(1,mask.sum(1))).argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,rates=rates,win=cost[:,0]<cost[:,2]),cost
def stats(a):
    idx=np.random.default_rng([886,1]).integers(0,12,(50000,12))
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
