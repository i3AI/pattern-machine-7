from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=dict(np.load(here/f'raw{k}.npz'))
    y,m=stream(k)
    P,G,S,F,O=[D[h] for h in ['P','G','S','F','O']]
    old=here/'superseded'/f'raw{k}.npz'
    if old.exists():
        with np.load(old) as z:
            for key in z.files:assert np.array_equal(z[key],D[key])
    assert np.isfinite(P).all() and np.isfinite(S).all()
    assert np.array_equal(S[4:,2],S[:-4,0]) and np.array_equal(S[1:,3],O[:-1])
    assert np.array_equal(P[3::4,1],F[3::4])
    assert np.allclose(O,((y-F)*m).reshape(-1,4,12).sum(1)/m.reshape(-1,4,12).sum(1))
    assert np.allclose(P[3::4,:4],np.clip(F[3::4,None]+G[3::4]*S,0,1))
    assert not np.diag(D['fill']).any() and not np.diagonal(D['side'],axis1=1,axis2=2).any()
    if k==0:
        z=y.copy();z[~m]=123
        alt=advance(Learner(),z,m)
        for name in D:assert np.array_equal(alt[name],D[name])
        z=y.copy();z[4000:]=1-z[4000:]
        alt=advance(Learner(),z[:4004],m[:4004])
        assert np.array_equal(alt['P'][:4000],P[:4000]) and np.array_equal(alt['S'][1000],S[1000])
        for i in (0,3,764,1321,7199,8191):
            past=np.arange(i)
            for j in range(12):
                idx=past[m[:i,j]]
                w=.98**np.arange(len(idx)-1,-1,-1)
                a=S[idx//4,:,j]
                g=((y[idx,j]-F[idx,j])*w)@a/(.1+w@(a*a))
                assert np.allclose(np.clip(g,0,1),G[i,:,j])
    truth=(y-F).reshape(-1,4,12).mean(1)
    for b,(visit,size) in enumerate([(6,1024),(7,1024),(4,1024),(5,1024),(6,128),(7,128)]):
        t=visit*1024+np.arange(size)
        for h in range(3):
            j=b*3+h
            if h==2:
                idx=t[::4]
                a=S[idx//4][:,[0,1,2,3,1,1]]
                target=truth[idx//4]
                err=np.square(a-target[:,None]).mean(2)
            else:
                idx=t[m[t].all(1)==bool(h)]
                a=P[idx];target=y[idx]
                v=np.square(a-target[:,None]).transpose(0,2,1)
                err=(v if h else v[~m[idx]].reshape(len(idx),6,6)).mean(1)
            assert np.allclose(r['cost'][j],err.mean(0))
            for e,l in zip(r['data'][j],[0,err[:,0].argmax()]):
                assert e['i']==idx[l] and np.array_equal(e['pred'],a[l]) and np.array_equal(e['truth'],target[l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([836,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for h in [0,1,2,3,4,5]:
    print(h,a[h,1:,1:3].round(6),[np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,6 if h%3==0 else 2)])
