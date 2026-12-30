import numpy as np,json,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'047/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def run(seed):
    rng=np.random.default_rng(seed)
    pair=rng.permutation(np.arange(32)%4)
    H=np.stack([pair//2,pair%2])
    modes=rng.integers(2,size=(2,16))
    M=rng.random((32,16)).argsort(1).argsort(1)<8
    while not m.connected(M):M=rng.random((32,16)).argsort(1).argsort(1)<8
    rng.integers(2,size=(2,32,16))
    obs=np.zeros((2,32,16))
    for _ in range(4):
        y=(H[:,:,None]^modes[:,None,:])^(rng.random((2,32,16))<.1)
        rng.permutation(np.argwhere(M))
        obs+=(2*y-1)*M
    rng=np.random.default_rng(seed+1600)
    mask=rng.random((4,16)).argsort(1).argsort(1)<8
    while not m.connected(mask):mask=rng.random((4,16)).argsort(1).argsort(1)<8
    s=np.stack([rng.permutation(np.flatnonzero(pair==i)) for i in range(4)])
    test=s[:,4:].ravel()
    known=mask[pair].copy()
    known[test]=False
    order=rng.permutation(np.argwhere(known))
    effects=rng.integers(2,size=16)
    noise=rng.random((32,16))<.1
    bit=rng.choice(np.stack([H[0],H[1],H[0]^H[1]]))
    agree=np.zeros(16,bool)
    agree[rng.choice(16,4,replace=False)]=True
    missing=~mask[pair[test]]
    only=~((bit[test,None,None]==bit[None,:,None])&known).any(1)
    assert not (only&~missing).any()
    demo=np.vstack([np.argwhere(missing)[::32],np.argwhere(only&agree)[:1],np.argwhere(only&~agree)[:1]])
    I,J=demo.T
    F=np.stack([np.linalg.svd(v,full_matrices=False)[0][:,0]*np.sqrt(32) for v in obs],1)
    X=np.column_stack([np.ones(32),F,F.prod(1)])
    codes={key:2*fn(obs[0])+fn(obs[1]) for key,fn in [('repeat',m.factors),('reference',m.reference)]}
    out=dict(seed=seed,examples=np.stack([test[I],J],1).tolist(),pair=pair[test[I]].tolist(),bit=bit[test[I]].tolist(),
        agree=agree[J].tolist(),only=only[I,J].tolist(),initial={k:v[test[I]].tolist() for k,v in codes.items()},
        features=X[test[I]].tolist(),firstTruth=H[:,test[I]].tolist())
    for name,changes in [('opposite',np.zeros_like(agree)),('mixed',agree)]:
        truth=(bit[:,None]*(~changes))^effects
        Y=truth^noise
        signed=(2*Y-1)*known
        before=0.
        counts=np.zeros((16,2))
        for i,j in order:
            before+=((counts[j,1]+.5)/(counts[j].sum()+1)-Y[i,j])**2
            counts[j,Y[i,j]]+=1
        second={}
        for k,c in codes.items():
            n=np.eye(4)[c].T@known
            v=(np.eye(4)[c].T@signed)/np.maximum(n,1)
            second[k]=(m.factors if k=='repeat' else m.reference)(v)[c]
        second['oracle']=bit
        pred={}
        for k,c in second.items():
            pred[k]=m.readout(c,signed,known.astype(int))[test]
            sign=2*c-1
            pred[k+'Signed']=.5+.5*sign[test,None]*(sign@signed)/(known.sum(0)+1)
        flat=[]
        for j in range(16):
            x=X[known[:,j]]
            b=np.linalg.solve(x.T@x+np.eye(4),x.T@signed[known[:,j],j])
            flat.append(.5+.5*np.clip(X[test]@b,-1,1))
        pred['flat']=np.stack(flat,1)
        stats={}
        for k,q in pred.items():
            loss=(q-(.1+.8*truth[test]))**2
            hit=np.where(q==.5,.5,(q>.5)==truth[test])
            d=dict(examples=q[I,J].tolist(),acc=hit.mean(),error=loss.mean())
            for label,subset in [('missing',missing),('only',only),('conflict',only&changes)]:
                d[label]=dict(n=int(subset.sum()),loss=loss[subset].sum(),hits=hit[subset].sum())
            stats[k]=d
        out[name]=dict(stats=stats,truth=truth[test[I],J].tolist(),online=before/128,
            code={k:c[test[I]].tolist() for k,c in second.items()},observed=[signed[:,j][known[:,j]].tolist() for j in J])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(940,960)]))
