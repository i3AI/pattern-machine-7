from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=dict(np.load(here/f'raw{k}.npz'))
    y,perm,rng=stream(k)
    P,Q,E,C=D['short'],D['long'],D['edges'],D['pools']
    assert np.isfinite(P).all() and np.isfinite(Q).all()
    for b in range(48):
        n=12 if b<24 else 24
        assert (C[b,:,:n,0]==np.arange(n)).all()
        assert np.all(np.diff(np.sort(C[b,:,:n],axis=2),axis=2)>0)
        assert (C[b,:,:n]<n).all()
        for l,h in enumerate([0,3,6,7]):
            assert (E[b,h,:n,:4,None]==C[b,l,:n,None,:]).any(2).all()
            if b:
                old=12 if b<=24 else 24
                assert np.array_equal(C[b,l,:old,:4],E[b-1,h,:old,:4])
        assert np.array_equal(E[b,8,:n],C[b,3,:n])
        for p,z in [(perm,1),(np.arange(24),2)]:
            assert np.array_equal(p[E[b,z,:n,:4]]%12,(p[:n,None]+[0,-1,1,2])%12)
        if k==0 and b in [1,23,24,25,28,29,47]:
            end=b*128
            for j in [0,n-1]:
                if j>=12 and b==24:continue
                for m,x in enumerate([y,y,y,*P,D['mean'],y,y]):
                    h=1 if m<3 else 4
                    l=3 if m>=7 else 2
                    t=np.arange(max(l-1,end-h-512,3072+l-1 if j>=12 else 0),end-h)
                    ed=E[b,m,j];ed=ed[ed>=0]
                    u=np.arange(end,end+128)
                    def make(ts):return np.column_stack([x[ts-i][:,ed] for i in range(l)])
                    X=make(t);Y=y[t+h,j]
                    A=X-X.mean(0)
                    w=np.linalg.lstsq(np.vstack([A,np.eye(len(ed)*l)*np.sqrt(.01*len(t))]),np.r_[Y-Y.mean(),np.zeros(len(ed)*l)],rcond=None)[0]
                    pred=np.clip((make(u)-X.mean(0))@w+Y.mean(),0,1)
                    assert np.allclose(pred,(P[m] if m<3 else Q[m-3])[u,j])
    if k==0:
        z=y.copy();z[3999:]=1-z[3999:]
        check=run_stream(z,perm,rng)
        for name in ['short','long']:assert np.array_equal(check[name][:,:3999],D[name][:,:3999])
    for i,(visit,lane) in enumerate([(6,0),(7,0),(2,0),(3,0),(6,1),(7,1)]):
        j=slice(lane*12,lane*12+12)
        for m,h in enumerate([4,1,2]):
            ts=np.arange(visit*768,(visit+1)*768-h)
            l=3*i+m
            f=P[[0,1,2,0,0,0]][:,ts,j]
            pred=f+(Q[:,ts,j]-f)*((h-1)/3)
            err=((pred-y[ts+h,j])**2).mean(2)
            assert np.allclose(err.mean(1),r['cost'][l])
            for e,u in zip(r['data'][l],[0,err[0].argmax()]):
                assert e['i']==ts[u] and np.allclose(e['pred'],pred[:,u]) and np.array_equal(e['truth'],y[ts[u]+h,j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([831,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print(a[[0,3],1:].round(5))
for h in [0,1,3,4]:
    print(h,a[h,1,1:3], [np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,6)])
