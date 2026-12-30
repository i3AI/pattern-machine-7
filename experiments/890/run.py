import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r888.unit import persistent
from pm7.integrated.r890.unit import *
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
        old=dict(np.load(here.parent/f'889/raw{k}_{n}.npz'))
        rot=np.linalg.qr(np.random.default_rng([890,k,n]).normal(size=(len(g)//6,)*2))[0]
        b=old['base'][::8]
        d=directions(old['x'],m,b,old['cmd']@rot,c@rot)
        shift=np.concatenate([d['shifts'],old['shifts'][:,:1]],1)
        choice=np.where((shift*goals[:,None]).sum(2)<0,-1,1)
        pred=b[:,None]+shift*old['choices'][:,0,None,None]
        pred[:,4]+=d['bias']
        pred=pred.clip(0,1)
        truth=old['x'].reshape(-1,8,n).mean(1)
        effect=.15*s*state[:,g]
        value=(effect*goals).sum(1)/abs(goals).sum(1)
        loss=abs(value[:,None])-value[:,None]*choice
        np.savez(here/f'raw{k}_{n}.npz',**d,choice=choice,forecast=pred,loss=loss,rot=rot)
        for lo,hi in periods:
            peers=d['contacts'][lo//32-1:hi//32-1]
            rates.append((g[peers]==g[None,:,None]).mean())
            for j in range(2):
                e=((pred-truth[:,None])**2).mean(2) if j else loss
                cost.append(e[lo:hi].mean(0))
                def ex(i):
                    return dict(i=i,goal=goals[i],cmd=c[i]@rot,named=c[i],base=b[i],executed=old['choices'][i,0],pred=shift[i],truth=effect[i],choices=choice[i],value=value[i],loss=loss[i],forecast=pred[i],actual=truth[i])
                data.append([ex(lo),ex(lo+e[lo:hi,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,rates=rates,win=cost[:,0]<cost[:,4]),cost
def stats(a):
    idx=np.random.default_rng([890,1]).integers(0,12,(50000,12))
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
