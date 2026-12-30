from run import *
from pm7.integrated.r529.scale import pool,unit,patches
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k=r['seed'];y,visits=world(k)
    assert not {frozenset(tuple(s[-2:]) for s in v) for v in visits[:24]}&{frozenset(tuple(s[-2:]) for s in v) for v in visits[24:40]}
    if k==0:
        alt=y.copy();alt[209:]=1-alt[209:]
        for (_,a),(_,b) in zip(network(y,k),network(alt,k)):
            if _>208:break
            for m,n in zip(a,b):check(m[0],n[0])
    ex={e['t']:e for e in r['samples']}
    for j,(t,levels) in enumerate(network(y,k)):
        assert t==24*(j//4)+4*(j%4+1)
        for i,(p,target,x,prev,arms) in enumerate(levels):
            d=2**i;h=2*d-1;n=28//d
            def reduce(a):return a.reshape(n,d,n,d).mean((1,3))
            check(reduce(y[t+h]),target);check(reduce(y[t]),p[3])
            if i:check(pool(levels[i-1][0][0]),x)
            else:check(p[0],p[1]);check(p[1],p[2]);check(p[0],p[4])
            check(((p-target)**2).mean((1,2)),r['values'][j][i])
            if t not in ex:continue
            e=ex[t]['levels'][i]
            for key,val in [('out',p),('x',x),('prev',prev),('target',target),('choice',arms[0][1]),('bank',arms[0][2])]:check(e[key],val)
            check(ex[t]['cost'][i],r['values'][j][i])
            for m,(_,choice,B) in enumerate(arms):
                v,a=(x,prev) if m==0 else (reduce(y[t]),reduce(y[t-(h if m==1 else d)]))
                X,F=patches(np.stack([a,v]))
                err=((X@B.T-v.ravel()[:,None])**2).reshape(n,n,-1)
                score=sum(np.roll(err,(u,b),axis=(0,1)) for u in range(-3,4) for b in range(-3,4)).reshape(n*n,-1)
                check(score[np.arange(n*n),choice],score.min(1))
                check(np.clip(np.sum(F*B[choice],axis=1),0,1),p[m].flatten())
            val=y[t];_,ids,bank=levels[0][-1][0]
            for a in range(h):val=np.clip((patches(val[None])[0]*bank[ids]).sum(1).reshape(28,28),0,1)
            check(reduce(val),p[4])
    for i in range(3):
        v=y[:12]
        for _ in range(i):v=pool(v)
        _,_,B=list(unit(v,1,1,k,i))[1];n=v.shape[-1]
        X=patches(v[:1])[0].reshape(n,n,9);fits=[]
        for a in range(0,n,7):
            for b in range(0,n,7):
                A=X[a:a+7,b:b+7].reshape(49,9);z=v[1,a:a+7,b:b+7].flatten()
                fits.append(np.linalg.lstsq(np.vstack([A,np.eye(9)]),np.r_[z,np.zeros(9)],rcond=None)[0])
        assert min(np.linalg.norm(f-B[0]) for f in fits)<1e-7
    a=np.array(r['values']).reshape(60,4,3,5)
    check(np.concatenate([v.mean((0,1)) for v in [a,a[:24],a[24:40],a[40:48],a[48:],a[24:]]]),r['cost'])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([529,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);check(s['cost'],c.mean(0))
for i,j in np.ndindex(18,5):
    v=c[:,i,j];a=v-c[:,i,0]
    for key in ['absolute','effects']:
        if key=='effects' and min(v)==0:assert s[key][i][j] is None;continue
        d=a if key=='absolute' else 100*a/v
        check(s[key][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified horizon alignment, prefix perturbation, filters, choices, rolling forecasts, scores and intervals')
