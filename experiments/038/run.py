import numpy as np
import json,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('net',here.parent/'037/run.py')
net=importlib.util.module_from_spec(spec)
spec.loader.exec_module(net)
E=np.eye(16)
def init(rng,heads):
    return [rng.normal(size=(32,64))/4,np.zeros(64),rng.normal(size=(64,16*heads))/8,np.zeros(heads*16)]
def predict(t,x):
    h=np.maximum(0,x@t[0]+t[1])
    z=(h@t[2]+t[3]).reshape(len(x),-1,16)
    e=np.exp(z-z.max(2,keepdims=True))
    return e/e.sum(2,keepdims=True),h
# 037's optimizer looks up this function in its own module.
net.forward=predict
def codes(t,x):
    return predict(t,x)[0].argmax(2)
def groups(c,nxt):
    eq=(c[:,None]==c).all(2)
    return dict(count=len(np.unique(c,axis=0)),conflicts=int((eq[:,:,None]&~eq[nxt[:,None,:],nxt[None,:,:]]).sum()//2))
def run(seed):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(16)
    states=np.arange(16)
    nxt=(2*states[:,None]+np.arange(2))%16
    end=(4*states[:,None]+np.arange(4))%16
    x=np.pad(E[perm],((0,0),(0,16)))
    p,a,b=rng.integers([16,2,2],size=(8192,3)).T
    f=nxt[p,a]
    j=2*a+b
    u=slice(4096)
    source,L=next(net.fit(init(rng,2),x[p[u]],E[perm[f[u]],None,:],np.eye(2)[a[u],:,None],[4096]))
    z=codes(source,x)
    rep=E[z].reshape(16,32)
    composed=z[np.argsort(perm)[z]].reshape(16,4)
    def score(c,truth):
        same=lambda t:(t[:,None]==t).all(2)
        return dict(code=c.tolist(),acc=(c==truth).mean(),wrong=int((same(c)!=same(truth)).sum()//2),**groups(c,nxt))
    out=dict(seed=seed,symbol=perm.tolist(),first=score(z,perm[nxt]),loss=L,compose=score(composed,perm[end]),models={})
    start=init(rng,4)
    for name,data in [('repeat',rep),('damaged',rep[states&13]),('direct',x),('all',x)]:
        direct=name in ['direct','all']
        offset=4096 if name=='all' else 0
        i=slice(4096-offset,8192)
        y=E[perm[end[p,j]],None,:] if direct else np.tile(E[z[f]],(1,2,1))
        mask=np.eye(4)[j] if direct else np.repeat(np.eye(2)[a],2,1)/2
        out['models'][name]=[dict(loss=loss,**score(codes(t,data),perm[end])) for t,loss in net.fit(start,data[p[i]],y[i],mask[i,:,None],[512+offset,4096+offset])]
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(720,740)]))
