import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r889.unit import *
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
periods=[(768,1024),(1280,1536)]
def source(k,n):
    x,m,p=sample(k,n)
    return *persistent(x,k),m,p
def run(k):
    cost=[];data=[];rates=[]
    for n in [36,72]:
        x,g,s,c,state,m,p=source(k,n)
        goals=np.random.default_rng([889,k,n]).normal(size=c.shape[:1]+(n,))
        d=play(x,m,k,g,s,c,state,goals)
        base=d['base'];actual=d['x'];cmd=d['cmd']
        q=infer(actual,m,base,g,s,cmd)
        z=slow(actual,m,base[::8],cmd,q)
        assert np.array_equal(z['action'],d['action'])
        assert np.allclose(z['future'][768:,0],(base[6144::8]+d['shifts'][768:,0]*d['choices'][768:,0,None]).clip(0,1))
        truth=actual.reshape(-1,8,n).mean(1)
        effect=.15*s*state[:,g]
        value=(effect*goals).sum(1)/abs(goals).sum(1)
        loss=abs(value[:,None])-value[:,None]*d['choices']
        np.savez(here/f'raw{k}_{n}.npz',**d,future=z['future'],pred=q['pred'],loss=loss)
        for lo,hi in periods:
            mask=~m[lo*8:hi*8:8];err=(q['pred'][lo:hi,:,1]-actual.reshape(-1,8,n)[lo:hi,1:].mean(1)[:,None])**2
            fast=[];prior=[]
            for j in range(3):
                ix=np.where((p[1]//12)%3==j)[0]
                fast.append(err[:,:,ix].transpose(0,2,1)[mask[:,ix]].mean(0))
                prior.append(((z['future'][lo:hi][:,:,ix]-truth[lo:hi,None,ix])**2).mean((0,2)))
            rates.append(np.r_[np.mean(fast,0),np.mean(prior,0)])
            cost.append(loss[lo:hi].mean(0))
            def ex(i):
                return dict(i=i,goal=goals[i],cmd=c[i],pred=d['shifts'][i],truth=effect[i],choices=d['choices'][i],value=value[i],loss=loss[i])
            data.append([ex(lo),ex(lo+loss[lo:hi,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,rates=rates,win=cost[:,0]<cost[:,5]),cost
def stats(a):
    idx=np.random.default_rng([889,1]).integers(0,12,(50000,12))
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
