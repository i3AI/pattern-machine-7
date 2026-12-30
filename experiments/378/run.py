import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.live_v1 import Ridge,Live

def run(seed):
    rng=np.random.default_rng(seed);n=384*64
    e=np.linalg.qr(rng.normal(size=(12,3)))[0]
    s=np.cumprod(np.where(rng.random((n,2))<.025,-1,1),0)*rng.choice([-1,1],2)
    strength=np.repeat(np.clip((np.arange(384)-127)/32,0,2),64)
    x=rng.normal(size=(n,12));a=rng.normal(size=n)
    y=((x@e)*np.column_stack([np.ones(n),s[:,0],strength*s[:,1]])).sum(1)+rng.normal(0,.05,n)
    target=a[:,None]*s+rng.normal(0,.05,(n,2))
    from pm7.infer_v1 import Evidence
    history=Evidence()
    net=Live(12)
    readers=[[Ridge(k) for k in [3]*6] for j in range(2)]
    logs=[];examples=[]
    for b in range(384):
        i=slice(64*b,64*b+64)
        base,h,bases=net.observe(x[i],y[i])
        history.observe(x[i],y[i]-base)
        if b<32:continue
        if b==32:frozen=bases[0].copy()
        if b==128:prev=np.stack([row.w for row in readers[0][:3]])
        joint,diag=history.infer(bases[0])
        codes=[joint,diag,h@bases[0],history.infer(frozen)[0],history.infer(e[:,1:])[0],s[i]]
        z=[a[i,None]*np.column_stack([v,np.ones(len(v))]) for v in codes]
        out=np.stack([np.stack([m@r.w for m,r in zip(z,bank)],1) for bank in readers],1)
        loss=(out-target[i,:,None])**2
        overlap=[((u.T@e[:,1:])**2).sum(0) for u in [bases[0],frozen]]
        logs.append(dict(b=b,score=loss.mean(0),overlap=overlap,strength=strength[b*64]))
        if b in (110,160,240,300,330,383):
            for k in [0,int(loss[:,0,0].argmax())]:
                examples.append(dict(b=b,k=k,design=history.x[k]@bases[0],residual=history.r[k],x=x[i][k],result=y[i][k],base=base[k],cmd=a[i][k],codes=[v[k] for v in codes],pred=out[k],loss=loss[k],truth=target[i][k]))
        for j,active in enumerate([b<128,160<=b<320]):
            if active:
                for m,r in zip(z,readers[j]):r.update(m,target[i,j])
    assert np.array_equal(prev,np.stack([row.w for row in readers[0][:3]]))
    assert net.n==n-1
    def score(j,b,c):return np.mean([l['score'][j] for l in logs if b<=l['b']<c],0)
    old=score(0,96,128);first=score(0,320,384);new=score(1,320,384)
    gates=[old[0]<=.45,first[0]<=1.25*old[0]+.03,new[0]<=.45,first[0]<=1.25*first[4]+.03,new[0]<=1.25*new[4]+.03]
    return dict(seed=seed,log=logs,examples=examples,score=[old,first,new,score(1,288,320)],gates=gates,passes=bool(all(gates)),beats=bool(first[0]<=.8*min(first[1:3]) and new[0]<=.8*new[3]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37800,37820)],default=lambda x:x.tolist(),allow_nan=False))
