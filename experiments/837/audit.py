from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=dict(np.load(here/f'raw{k}.npz'))
    old=here/'first-run'/f'raw{k}.npz'
    if old.exists():
        with np.load(old) as z:
            for name in z.files:assert np.array_equal(D[name],z[name],equal_nan=True)
    y,m=stream(k)
    with np.load(here.parent/f'836/raw{k}.npz') as z:a=restore(z)
    base=advance(a,y,m)
    for name in vars(a):assert np.array_equal(base[name],D[name])
    assert np.array_equal(base['F'],D['F'])
    assert np.array_equal(base['P'][:,:,[0]][:,[1,4]],D['P'][:,:,[0]][:,[1,5]])
    assert np.array_equal(base['P'][:,[1,4]],D['P'][:,[1,5]])
    Q=D['Q'];F=D['F'];T=D['T'];S=D['S'];G=D['G'];Z=D['Z']
    P=D['P'][:,[0,1,2,3,5]]
    assert np.isfinite(P).all() and np.isfinite(S[:,:3]).all()
    assert np.flatnonzero(~np.isfinite(S[:,3]).all((1,2)))[0]==r['failure']
    assert np.array_equal(S[4:,1],S[:-4,0]) and np.array_equal(S[1:,2],T[:-1])
    assert np.allclose(Z[:,:3],np.einsum('bkmn,btn->btkm',S[:,:3],Q.reshape(-1,4,25)).reshape(-1,3,12))
    truth=np.einsum('bti,btj->bij',((y-F)*m).reshape(-1,4,12),Q.reshape(-1,4,25))/m.reshape(-1,4,12).sum(1)[:,:,None]
    assert np.allclose(truth,T)
    assert np.allclose(P[3::4][:,[0,2,3]],np.clip(F[3::4,None]+G[3::4,:3]*Z[3::4,:3],0,1))
    if k==0:
        W=np.zeros((25,51))
        for i in range(len(S)):
            h=np.zeros((12,51));h[:,-1]=1
            if i:h[:,25:50]=T[i-1]
            if i>1:h[:,:25]=T[i-2]
            assert np.allclose(S[i,0],h@W.T)
            W+=((T[i]-h@W.T)*(.35/(1+(h*h).sum(1)))[:,None]).T@h
        assert np.allclose(W,D['top_slow'][0])
    B=np.zeros((len(T),5,12,25));B[:,[0,2,3]]=S[:,:3]
    for b,(visit,size) in enumerate([(6,1024),(7,1024),(4,1024),(5,1024),(6,128),(7,128)]):
        t=visit*1024+np.arange(size)
        for h in range(3):
            j=b*3+h
            if h==2:
                idx=t[::4]
                a=B[idx//4]
                target=T[idx//4]
                err=np.square(a-target[:,None]).mean((2,3))
            else:
                idx=t[m[t].all(1)==bool(h)]
                a=P[idx];target=y[idx]
                v=np.square(a-target[:,None]).transpose(0,2,1)
                err=(v if h else v[~m[idx]].reshape(len(idx),6,5)).mean(1)
            assert np.allclose(r['cost'][j],err.mean(0))
            for e,l in zip(r['data'][j],[0,err[:,0].argmax()]):
                assert e['i']==idx[l] and np.array_equal(e['pred'],a[l]) and np.array_equal(e['truth'],target[l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([837,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for h in [0,1,2,3,4,5]:
    print(h,a[h,1:,1:3].round(6),[np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,5 if h%3==0 else 2)])
