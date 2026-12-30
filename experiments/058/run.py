import importlib.util,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'057/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def group(x,n,cut):
    sim=m.groups(x,n)[1]
    c=np.arange(n)
    for a,b in zip(*np.where(np.triu(sim>=cut,1))):c[c==c[b]]=c[a]
    return np.unique(c,return_inverse=True)[1]
def counts(x,n,h=1):
    return np.bincount(x[:-h]*n+x[h:],minlength=n*n).reshape(n,n)
def world(seed,stay):
    rng=np.random.default_rng(seed+10000*stay)
    perm=rng.permutation(48)
    place=perm//4;region=place//4
    p=np.arange(12)
    move=.8/3*((p[:,None]//4==p//4)&(p[:,None]!=p))+.05*((p[:,None]//4+1)%3==p//4)
    T=np.eye(12)*(1-1/stay)+move/stay
    N=32768
    R=rng.random(N+8192+16)
    z=np.zeros(len(R),int);z[0]=rng.integers(12)
    cdf=T.cumsum(1)
    for i in range(1,len(z)):z[i]=np.searchsorted(cdf[z[i-1]],R[i])
    x=np.argsort(perm)[4*z+rng.integers(4,size=len(z))]
    train=x[:N+1];test=x[N:N+8192];y=x[N+16:]
    freq=np.bincount(train,minlength=48)
    assert freq.min()>0
    truth=np.linalg.matrix_power(T,16)[place][:,place]/4
    demo=np.array([0,64,128,256])
    cache={}
    def forecast(c,method='power'):
        key=(tuple(c),method)
        if key in cache:return cache[key]
        n=int(c.max()+1)
        t=c[train]
        k=counts(t,n,16 if method=='long' else 1)+1/n
        k/=k.sum(1,keepdims=True)
        if method=='power':k=np.linalg.matrix_power(k,16)
        prior=freq/np.bincount(c,weights=freq)[c]
        pred=k[c][:,c]*prior
        if method=='uniform':pred[:]=1/48
        assert np.allclose(pred.sum(1),1)
        eq=c[:,None]==c
        same=region[:,None]==region
        a=np.diff(c[test])!=0;b=np.diff(region[test])!=0
        stat=dict(groups=n,map=c.tolist(),matches=float(np.array_equal(eq,same)),merge=int(np.triu(eq&~same,1).sum()),
                  split=int(np.triu(~eq&same,1).sum()),f1=float(2*(a&b).sum()/max(1,a.sum()+b.sum())),
                  distance=abs(pred-truth).sum(1)[test].mean()/2,log=-np.log(pred[test,y]).mean(),
                  examples=pred[test[demo]].round(6).tolist())
        cache[key]=stat
        return stat
    raw=np.arange(48)
    # The product of sequential probabilities under a symmetric Dirichlet prior.
    import math
    C=counts(train,48)
    online=(sum(math.lgamma(v+1) for v in C.sum(1))-sum(math.lgamma(v+1/48)-math.lgamma(1/48) for v in C.flat))/N
    out=dict(online=online,stream=test[:96].tolist(),input=test[demo].tolist(),actual=y[demo].tolist(),truth=truth[test[demo]].round(6).tolist(),
        common=dict(raw=forecast(raw),long=forecast(raw,'long'),places=forecast(place),regions=forecast(region),
                    pooled=forecast(raw*0),uniform=forecast(raw*0,'uniform')),cuts=[])
    for cut in [.4,.5,.6]:
        first=group(train,48,cut)
        seq=first[train];n=first.max()+1
        emitted=m.collapse(seq)
        interval=max(1,round(len(seq)/len(emitted)))
        models=dict(first=forecast(first),events=forecast(group(emitted,n,cut)[first]))
        for name,stride in [('measured',interval)]+[(str(k),k) for k in [1,2,4,8,12,16]]:
            models[name]=forecast(group(seq[::stride],n,cut)[first])
        out['cuts'].append(dict(interval=interval,models=models))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,rates=[world(i,j) for j in (2,4,12)]) for i in range(1120,1140)]))
