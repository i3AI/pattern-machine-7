import numpy as np,json,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'047/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def run(seed):
    src=m.run(seed)
    rng=np.random.default_rng(seed+1600)
    H=np.array(src['hidden'])
    pair=2*H[0]+H[1]
    mask=rng.random((4,16)).argsort(1).argsort(1)<8
    while not m.connected(mask):mask=rng.random((4,16)).argsort(1).argsort(1)<8
    s=np.stack([rng.permutation(np.flatnonzero(pair==i)) for i in range(4)])
    train=s[:,:4].ravel()
    test=s[:,4:].ravel()
    visible=mask[pair[test]]
    known=mask[pair].copy()
    known[test]=False
    order=rng.permutation(np.argwhere(known))
    effects=rng.integers(2,size=16)
    noise=rng.random((32,16))<.1
    bit=rng.choice(np.stack([H[0],H[1],H[0]^H[1]]))
    assert not known[test].any() and known.sum()==128
    demo=np.vstack([np.argwhere(v)[::32] for v in [visible,~visible]])
    I,J=demo.T
    out=dict(seed=seed,source=src,examples=np.stack([test[I],J],1).tolist(),test=test.tolist(),mask=mask.tolist())
    # Reconstruct the exact signed first-stage observations using the 047 generation order.
    rr=np.random.default_rng(seed)
    assert np.array_equal(rr.permutation(np.arange(32)%4),pair)
    modes=rr.integers(2,size=(2,16))
    M=rr.random((32,16)).argsort(1).argsort(1)<8
    while not m.connected(M):M=rr.random((32,16)).argsort(1).argsort(1)<8
    rr.integers(2,size=(2,32,16))
    obs=np.zeros((2,32,16))
    history=[]
    for r in range(4):
        y=(H[:,:,None]^modes[:,None,:])^(rr.random((2,32,16))<.1)
        rr.permutation(np.argwhere(M))
        obs+=(2*y-1)*M
        if r in [0,3]:
            saved=src['structured']['results'][len(history)]
            assert np.array_equal(obs[:,np.array(src['demo'])[:,0]],saved['observations'])
            assert np.array_equal([m.factors(q) for q in obs],saved['models']['separate']['code'])
            history.append(np.concatenate(obs,1))
    for name,sign in [('linked',bit),('independent',rng.integers(2,size=32))]:
        truth=sign[:,None]^effects[None,:]
        Y=truth^noise
        signed=(2*Y-1)*known
        before=0.
        counts=np.zeros((16,2))
        for i,j in order:
            before+=((counts[j,1]+.5)/(counts[j].sum()+1)-Y[i,j])**2
            counts[j,Y[i,j]]+=1
        results=[]
        for b,x in enumerate(history):
            source=src['structured']['results'][b]['models']
            def coded(n):
                h=np.array(source[n]['code'])
                return 2*h[0]+h[1]
            def second(key,fn):
                sums=np.eye(4)[key].T@signed
                n=np.eye(4)[key].T@known
                return fn(sums/np.maximum(n,1))[key]
            q=coded('separate')
            codes=dict(repeat=second(q,m.factors),reference=second(coded('reference'),m.reference),pool=q,
                       raw=m.factors(signed),oracle=second(pair,m.factors))
            preds={k:m.readout(c,signed,known.astype(int))[test] for k,c in codes.items()}
            preds['raw'][:]=.5
            X=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1)
            sim=X[test]@X.T
            flat=np.zeros((16,16))
            for j in range(16):
                ix=np.argsort(-np.where(known[:,j],sim,-2),axis=1,kind='stable')[:,:4]
                assert known[ix,j].all()
                flat[:,j]=(Y[ix,j].sum(1)+.5)/5
            preds['flat']=flat
            stats={}
            for key,p in preds.items():
                hit=np.where(p==.5,.5,(p>.5)==truth[test])
                error=(p-(.1+.8*truth[test]))**2
                stats[key]=dict(acc=hit.mean(),missing=hit[~visible].mean(),seen=hit[visible].mean(),error=error.mean(),
                    gap=error[~visible].mean(),examples=p[I,J].tolist(),code=codes[key].tolist() if key in codes else [])
            results.append(stats)
        out[name]=dict(results=results,truth=truth[test[I],J].tolist(),online=before/128)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(920,940)]))
