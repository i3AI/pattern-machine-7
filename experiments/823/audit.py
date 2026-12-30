from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    I,B,P,D,L=[np.load(here/f'{l}{k}.npy') for l in ['ink','duo','path','ids','peak']]
    assert np.isfinite(P).all() and np.isfinite(L).all()
    rgen=np.random.default_rng([823,k,3])
    assert (D[:,:4,16:]==-1).all()
    for i in range(18):
        assert np.array_equal(D[i,0,:16],L[i,0])
        assert np.array_equal(D[i,1,:16],np.arange(max(0,i-1),max(0,i-1)+16))
        assert np.array_equal(D[i,3,:16],np.arange(16))
        assert np.array_equal(D[i,4,:16+max(i-1,0)],np.arange(16+max(i-1,0)))
        if i>=2:
            for m,p in [(0,np.argmin(L[i-1,2])),(2,rgen.integers(16))]:
                assert np.array_equal(D[i,m,:16],np.r_[np.delete(D[i-1,m,:16],p),14+i])
            previous=np.r_[np.delete(L[i-1,2],np.argmin(L[i-1,2])),0]
            assert np.allclose(L[i,2],np.maximum(previous,L[i,1]))
    assert np.array_equal(r['survive'],((D[-1]>=0)&(D[-1]<16)).sum(1))
    duo=environment(k,True);ink=list(jobs(k))[1][7][2656:]
    assert not set(map(tuple,np.sort(duo[5],axis=1)))&set(map(tuple,np.sort(environment(k)[5][:224],axis=1)))
    T=intervening(k)[7]
    for m,(p,t,idx) in enumerate([(I,ink,np.arange(416)),(B,duo[9],np.arange(512)),(I,ink,np.arange(64)),(B,duo[9],np.arange(64)),(np.concatenate([P,P[:,3:4]],1),T,np.flatnonzero(np.arange(9216)%3072>=2048))]):
        choice=(p if m in [1,3] else p[:,:,:,0]).argmax(2)
        z=t if m in [1,3] else t[:,:,0]
        regret=z.max(1)[:,None]-z[np.arange(len(z))[:,None],choice]
        error=((p-t[:,None])**2).reshape(len(z),6,-1).mean(2)
        for j,v in enumerate([regret,error]):
            assert np.allclose(v[idx].mean(0),r['cost'][2*m+j])
            for ex,b in zip(r['data'][2*m+j],[idx[0],idx[v[idx,0].argmax()]]):
                assert ex['i']==b and np.array_equal(ex['truth'],t[b]) and np.array_equal(ex['pred'],p[b])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([823,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print('original models retained',np.array([r['survive'] for r in rows]).mean(0))
print(v.mean(0).round(5));print(a[[0,1,2,3,8,9],1:,1:3].round(5))
for i in [0,2,8,9]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in (1,2,3)])
