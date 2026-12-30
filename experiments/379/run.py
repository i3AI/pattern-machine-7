import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.live_v1 import Ridge,Live

def stream(seed,null):
    rng=np.random.default_rng(seed);n=384*64
    e=np.linalg.qr(rng.normal(size=(12,3)))[0]
    s=np.cumprod(np.where(rng.random((n,2))<.025,-1,1),0)*rng.choice([-1,1],2)
    strength=np.repeat(np.clip((np.arange(384)-127)/32,0,2),64)
    if null:strength*=0
    x=rng.normal(size=(n,12));a=rng.normal(size=n)
    y=((x@e)*np.column_stack([np.ones(n),s[:,0],strength*s[:,1]])).sum(1)+rng.normal(0,.05,n)
    target=a[:,None]*s+rng.normal(0,.05,(n,2))
    from pm7.infer_v2 import Evidence
    from pm7.append_v1 import Append
    history=Evidence();previous=np.zeros(13)
    net=Live(12)
    readers=[[Ridge(k) for k in [3]*5] for j in range(2)]
    logs=[];examples=[]
    for b in range(384):
        i=slice(64*b,64*b+64)
        base,h,bases=net.observe(x[i],y[i])
        block=np.column_stack([x[i],y[i]-base])
        window=np.vstack([previous,block])
        history.observe(window[:,:-1],window[:,-1])
        previous=block[-1]
        history.tail=block[-8:-1]
        if b==31:unit=Append(net)
        if b<32:continue
        if b==128:prev=np.stack([row.w for row in readers[0][:3]])
        basis=unit.basis
        single=history.infer(unit.first)[0]
        both=history.infer(basis)[0]
        one=np.column_stack([single[1:,0],np.zeros(64)])
        active=unit.accepted>=0
        codes=[both[1:] if active else one,both[1:],one,history.infer(bases[0])[0][1:],both[1:] if b>=192 else one]
        unit.assess(b,net,y[i]-base,x[i],single[:-1],both[:-1])
        z=[a[i,None]*np.column_stack([v,np.ones(len(v))]) for v in codes]
        out=np.stack([np.stack([m@r.w for m,r in zip(z,bank)],1) for bank in readers],1)
        loss=(out-target[i,:,None])**2
        overlap=[((u.T@e[:,1:])**2).sum(0) for u in [basis,bases[0]]]
        logs.append(dict(b=b,score=loss.mean(0),overlap=overlap,strength=strength[b*64]))
        if b in (110,160,240,300,330,383):
            for k in [0,int(loss[:,0,0].argmax())]:
                examples.append(dict(b=b,k=k,active=active,design=history.x[k+1]@basis,residual=history.r[k+1],x=x[i][k],result=y[i][k],base=base[k],cmd=a[i][k],codes=[v[k] for v in codes],pred=out[k],loss=loss[k],truth=target[i][k]))
        for j,active in enumerate([b<128,160<=b<320]):
            if active:
                for m,r in zip(z,readers[j]):r.update(m,target[i,j])
    assert np.array_equal(prev,np.stack([row.w for row in readers[0][:3]]))
    assert net.n==n-1
    def score(j,b,c):return np.mean([l['score'][j] for l in logs if b<=l['b']<c],0)
    old=score(0,96,128);first=score(0,320,384);new=score(1,320,384)
    return dict(log=logs,examples=examples,score=[old,first,new],added=unit.accepted,checks=unit.checks)

def run(seed):
    a,b=stream(seed,False),stream(seed,True)
    assert a['checks'][:3]==b['checks'][:3]
    o,f,n=a['score']
    gates=[128<=a['added']<=223,b['added']==-1,o[0]<=.45,n[0]<=.45,f[0]<=1.25*o[0]+.03,n[0]<=.75*n[2]]
    return dict(seed=seed,rows=[a,b],gates=gates,passes=bool(all(gates)),beats=bool(f[0]<=.8*f[1]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(37900,37920)],default=lambda x:x.tolist(),allow_nan=False))
