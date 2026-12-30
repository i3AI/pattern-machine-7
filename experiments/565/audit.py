from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
eq=lambda a,b:np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-10)
q=np.arange(49)
adj=np.stack([((q//7+a)%7)*7+(q%7+b)%7 for a,b in [(-1,0),(1,0),(0,-1),(0,1)]],1)
for k,r in enumerate(rows):
    y=old.old.world(k)
    m=y.reshape(-1,7,4,7,4).mean((2,4))
    times=[];prior=None
    dims=[20]*4+[16,80]
    G=[np.eye(d) for d in dims];H=[np.zeros(d) for d in dims]
    for t,p,o,xx in predict(y):
        x=np.stack([y[t-3:t+1].reshape(4,7,4,7,4)[:,:,2*a:2*a+2,:,2*b:2*b+2].mean((2,4)) for a in range(2) for b in range(2)],-1).transpose(1,2,0,3).reshape(49,16)-.5
        z=m[t].flatten()
        maps=[p,m[t],p[:,(np.arange(7)-3)%7],m[t]-m[t-2]]
        X=[np.c_[x,a.flatten()[adj]-(z[:,None] if i!=3 else 0)] for i,a in enumerate(maps)]+[x,np.c_[x,x[adj].reshape(49,64)]]
        if prior is not None:
            for j,u in enumerate(prior):
                G[j]=G[j]*.9+u.T@u
                H[j]=H[j]*.9+u.T@(z-m[t-2].flatten())
        prior=X
        if t%24 not in (4,8,12,16):continue
        times.append(t)
        for a,b in zip(X,[u for batch in xx for u in batch]):eq(a,b)
        out=np.array([z+v@np.linalg.solve(g+.1*np.eye(len(h)),h) for v,g,h in zip(X,G,H)]+[z]).reshape(7,7,7).clip(0,1)
        eq(out,o)
        for e in r['samples']:
            if e['t']==t:
                for name,a in dict(x=y[t-3:t+1],group=p,out=out,target=m[t+2],later=m[t+4],flag=r['flags'][len(times)-1]).items():eq(a,e[name])
        eq((out-m[t+2])**2,r['values'][len(times)-1])
    t=np.array(times)
    assert len(t)==192
    f=np.where(abs(m[t]-m[t-2])>.01,3,1+(abs(m[t+2]-m[t])<.035))
    eq(f,r['flags'])
    v=np.moveaxis(r['values'],1,-1)
    for i,c in enumerate(r['cost']):
        mask=((t//192+k)%2==i//12)&(t>=384)
        if i%12>=4:mask&=t//384==i%12//4
        take=mask[:,None,None] & ((f==i%4) if i%4 else (f!=0))
        assert take.sum()==r['counts'][i]
        if take.any():eq(v[take].mean(0),c)
        else:assert c is None
    assert r['win']==[r['cost'][i][0]<r['cost'][i][4] for i in [0,1,12,13]]
rng=np.random.default_rng([565,2])
draw={n:rng.choice(n,(50000,n)) for n in range(12,0,-1)}
for i in range(24):
    ids=np.array([k for k,r in enumerate(rows) if r['counts'][i]])
    a=np.array([rows[k]['cost'][i] for k in ids])
    eq(a.mean(0),s['cost'][i])
    assert len(ids)==s['support'][i] and sum(r['counts'][i] for r in rows)==s['counts'][i]
    for name,j in [('effects',0),('raw',1),('recent',3),('flat',5)]:
        for h in range(7):
            d=a[:,h]-a[:,j]
            eq([d.mean(),*np.quantile(d[draw[len(ids)]].mean(1),[.025,.975]),(d>0).sum(),min(d),ids[d.argmin()]],s[name][i][h])
other=y.copy();other[509:]=1-y[509:]
for a,b in zip(predict(y),predict(other)):
    if a[0]>508:break
    eq(a[1],b[1]);eq(a[2],b[2])
print('All delayed fits, masks, examples, summaries and future perturbation verified')
