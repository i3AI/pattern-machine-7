from pathlib import Path
import numpy as np,json,importlib.util
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'086/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def matrix(n,ids,y):
    a=np.zeros((n,n));i,j=ids.T;np.add.at(a,(i,j),2*y-1)
    return a+a.T-np.diag(a.diagonal())
def align(z,t):return max((z==t).mean(),(z!=t).mean())
def run(seed):
    rng=np.random.default_rng(seed)
    types=rng.permutation(np.arange(64)%8)
    bits=types[:,None]>>np.arange(3)&1
    x=rng.integers(64,size=(1536,2))
    lights=bits[x[:,0]]^bits[x[:,1]]^(rng.random((1536,3))<.05)
    labels=rng.permutation(np.arange(8)%2)
    while max(align(labels[types],b) for b in bits.T)==1:labels=rng.permutation(labels)
    sign=int(rng.integers(2));members=np.array([np.where(types==j)[0] for j in range(8)])
    cycle=rng.permutation(8);ring={tuple(sorted((int(i),int(j)))) for i,j in zip(cycle,np.roll(cycle,1))}
    rest=sorted(set(zip(*np.triu_indices(8,1)))-ring)
    rng.shuffle(rest)
    def sample(edges,n,offset):
        pairs=np.array(edges)[rng.integers(len(edges),size=n)]
        ids=members[pairs,rng.integers(4,size=(n,2))+offset]
        truth=labels[pairs[:,0]]^labels[pairs[:,1]]^sign
        return ids,truth,truth^(rng.random(n)<.05)
    tr,_,train=sample(sorted(ring)+rest[:6],128,0);te,truth,test=sample(rest[6:],2048,4)
    assert not set(tr.ravel())&set(te.ravel())
    noise=rng.integers(2,size=128);null=rng.integers(2,size=2048)
    out=dict(seed=seed,ids=te[:8].tolist(),lowerIds=x[:4].tolist(),lights=lights[:4].tolist(),target=test[:8].tolist(),random=null[:8].tolist())
    for n,key in [(96,'sparse'),(1536,'strong')]:
        m.N=64
        fits=[m.fit(x[:n],v[:n]) for v in lights.T]
        z=np.stack([v[0] for v in fits],1);code=z@np.array([1,2,4])
        d=dict(first=[align(a,b) for a,b in zip(z.T,bits.T)],codes=code.tolist(),lower=[f[1][tuple(x[:4].T)].round(5).tolist() for f in fits])
        for w,y,t,actual in [('signal',train,truth,test),('control',noise,null,null)]:
            m.N=8
            u=code[tr];ix=tuple(code[te].T);h,q,_,table,_=m.fit(u,y)
            oracle=m.fit(types[tr],y)[1][tuple(types[te].T)]
            a=matrix(8,u,y);val,vec=np.linalg.eigh(a);k=abs(val).argmax()
            direct=.5+.5*np.clip(val[k]*np.outer(vec[:,k],vec[:,k])*14/128,-.9,.9)
            paths=a@a;two=.5+.45*np.sign(paths)*(1 if np.trace(paths@a)>=0 else -1)
            m.N=64;raw=m.fit(tr,y)[1][tuple(te.T)]
            models={}
            for name,p in dict(repeat=q[ix],informed=oracle,counts=table[ix],raw=raw,two=two[ix],direct=direct[ix]).items():
                models[name]=dict(clean=((p>=.5)==t).mean(),acc=((p>=.5)==actual).mean(),loss=-np.log2(np.where(actual,p,1-p)).mean(),outputs=p[:8].round(5).tolist())
            d[w]=dict(models=models,alignment=align(h[code],labels[types]),groups=h.tolist())
        out[key]=d
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(1700,1720)]))
