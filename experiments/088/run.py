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
        boot=np.random.default_rng(seed+80000)
        freq=np.zeros((64,8))
        for _ in range(32):
            weights=boot.exponential(size=n)
            signs=[]
            for j in range(3):
                a=matrix(64,x[:n],(.5+weights*(lights[:n,j]-.5)))
                vals,vec=np.linalg.eigh(a);h=(vec[:,abs(vals).argmax()]>=0).astype(int)
                if (h==z[:,j]).sum()<32:h=1-h
                signs.append(h)
            freq[np.arange(64),np.stack(signs,1)@np.array([1,2,4])]+=1/32
        hard=np.eye(8)[freq.argmax(1)]
        d.update(freq=freq.tolist(),confidence=freq.max(1).mean())
        for w,y,t,actual in [('signal',train,truth,test),('control',noise,null,null)]:
            m.N=8
            def learn(f):
                left,right=f[tr.T]
                a=(left.T*(2*y-1))@right
                a=a+a.T-np.diag(a.diagonal())
                vals,vec=np.linalg.eigh(a);g=(vec[:,abs(vals).argmax()]>=0).astype(int)
                r=left@g;s=right@g
                cnt=np.stack([(1-r)*(1-s),r+s-2*r*s,r*s])
                p=(cnt@y+.5)/(cnt.sum(1)+1)
                return g,p
            def apply(model,f):
                g,p=model
                l,r=f[te.T];a=l@g;b=r@g
                q=p[0]*(1-a)*(1-b)+p[1]*(a+b-2*a*b)+p[2]*a*b
                assert np.allclose(q,((l@p[g[:,None]+g[None,:]])*r).sum(1))
                return q
            hm=learn(hard);sm=learn(freq);orig=np.eye(8)[code]
            ref=m.fit(code[tr],y)[1][tuple(code[te].T)]
            assert np.allclose(ref,apply(learn(orig),orig))
            base=apply(hm,hard)
            models={}
            for name,p in dict(original=ref,hard=base,shrink=.5+(base-.5)*freq.max(1)[te].prod(1),read=apply(hm,freq),train=apply(sm,hard),soft=apply(sm,freq),constant=np.full(len(te),.5)).items():
                models[name]=dict(clean=((p>=.5)==t).mean(),acc=((p>=.5)==actual).mean(),loss=-np.log2(np.where(actual,p,1-p)).mean(),brier=((actual-p)**2).mean(),outputs=p[:8].round(5).tolist())
            d[w]=dict(models=models,groups=sm[0].tolist(),hardGroups=hm[0].tolist())
        out[key]=d
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(1720,1740)]))
