import numpy as np,json
from pathlib import Path
def connected(mask):
    adj=mask@mask.T
    reached=adj[0]
    for _ in range(32):reached=adj[reached].any(0)
    return reached.all() and mask.any(0).all()
def factors(M):
    return (np.linalg.svd(M,full_matrices=False)[0][:,0]>=0).astype(int)
def reference(M):
    i=np.abs(M).sum(1).argmax()
    return (M@M[i]>=0).astype(int)
def readout(code,M,n):
    keys=code[:,None]*16+np.arange(16)
    counts=np.bincount(keys.ravel(),n.ravel())
    sums=np.bincount(keys.ravel(),(M*n).ravel())
    return .5+.5*sums[keys]/(counts[keys]+1)
def run(seed):
    rng=np.random.default_rng(seed)
    bits=rng.permutation(np.arange(32)%4)
    hidden=np.stack([bits//2,bits%2])
    modes=rng.integers(2,size=(2,16))
    mask=rng.random((32,16)).argsort(1).argsort(1)<8
    while not connected(mask):mask=rng.random((32,16)).argsort(1).argsort(1)<8
    a,b,c=np.indices((32,32,32))
    triples=(bits[a]^bits[b]==2)&(bits[a]^bits[c]==1)
    i,j,k=np.where(triples)
    demo=np.argwhere(~mask)[::32]
    out=dict(seed=seed,hidden=hidden.tolist(),demo=demo.tolist())
    for key,Y in [('structured',hidden[:,:,None]^modes[:,None,:]),('random',rng.integers(2,size=(2,32,16)))]:
        total=np.zeros_like(Y,dtype=float)
        n=np.zeros_like(mask,int)
        pre=0.
        results=[]
        for rep in range(1,5):
            y=Y^(rng.random(Y.shape)<.1)
            for s,t in rng.permutation(np.argwhere(mask)):
                q=.5+.5*total[:,s,t]/(n[s,t]+1)
                pre+=np.mean((q-y[:,s,t])**2)
                total[:,s,t]+=2*y[:,s,t]-1
                n[s,t]+=1
            if rep not in (1,4):continue
            M=total/rep
            shared=factors(np.concatenate(M,axis=1))
            systems=dict(separate=np.stack([factors(v) for v in M]),reference=np.stack([reference(v) for v in M]),
                         shared=np.stack([shared,shared]),raw=np.tile(np.arange(32),(2,1)),pool=np.zeros((2,32),int))
            if key=='structured':systems['oracle']=hidden
            scores={}
            for name,C in systems.items():
                p=np.stack([readout(d,v,n) for d,v in zip(C,M)])
                assert np.all((p>=0)&(p<=1))
                eq=C[:,:,None]==C[:,None,:]
                rev=(~eq[0,i,j]&eq[0,i,k]&eq[1,i,j]&~eq[1,i,k]).mean()
                hits=np.where(p==.5,.5,(p>.5)==Y)
                scores[name]=dict(code=C.tolist(),example=p[:,demo[:,0],demo[:,1]].tolist(),
                    error=((p[:,~mask]-(.1+.8*Y[:,~mask]))**2).mean(),acc=hits[:,~mask].mean(),
                    reversal=rev,agreement=[(eq[l][np.triu_indices(32,1)]==(hidden[l,:,None]==hidden[l,None,:])[np.triu_indices(32,1)]).mean() for l in range(2)])
            results.append(dict(online=pre/(rep*256),models=scores,observations=total[:,demo[:,0],:].astype(int).tolist()))
        out[key]=dict(results=results,truth=Y[:,demo[:,0],demo[:,1]].tolist(),visible=mask[demo[:,0]].tolist())
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(900,920)]))
