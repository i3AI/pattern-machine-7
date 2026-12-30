import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r888.unit import *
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
periods=[(512,768),(1280,1536)]
def source(k,n):
    x,m,p=sample(k,n)
    return *persistent(x,k),m,p
def run(k):
    cost=[];data=[];rates=[]
    for n in [36,72]:
        x,g,s,c,state,m,p=source(k,n)
        base=live(x,m,[883,k,n])['pred'][:,0,0]
        d=infer(x,m,base,g,s,c)
        d.update(slow(x,m,base[::8],c,d))
        np.savez(here/f'raw{k}_{n}.npz',base=base,**d)
        truth=x.reshape(-1,8,n).mean(1)
        for a,(lo,hi) in enumerate(periods):
            mask=~m[lo*8:hi*8:8]
            err=d['pred'][lo:hi,:,1]-x.reshape(-1,8,n)[lo:hi,1:].mean(1)[:,None]
            for j in range(3):
                ix=np.where((p[a]//12)%3==j)[0]
                rates.append((err[:,:,ix]**2).transpose(0,2,1)[mask[:,ix]].mean(0))
                pred=d['future'][lo:hi][:,:,ix]
                e=(pred-truth[lo:hi,None,ix])**2
                cost.append(e.mean((0,2)))
                def ex(t):
                    i=lo+t
                    return dict(i=i,site=ix,base=base[i*8,ix],cmd=c[i],action=d['action'][i,ix],feat=d['feat'][:,i][:,ix],truth=truth[i,ix],pred=pred[t])
                data.append([ex(0),ex(e[:,0].mean(1).argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,rates=rates,win=cost[:,0]<cost[:,5]),cost
def stats(a):
    idx=np.random.default_rng([888,1]).integers(0,12,(50000,12))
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
