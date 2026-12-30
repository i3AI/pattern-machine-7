from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    def old(key):return np.load(here.parent/'768'/f'{key}{k}.npy')
    A,P,B,N,H,V,L,x,q=[load(key) for key in ['actions','pred','before','next','history','votes','prior','x','q']]
    assert np.array_equal(A[:,5],old('actions')[::2,0])
    assert np.allclose(P[:,5],old('pred')[::2,0]) and np.allclose(L[:,5],old('prior')[-1440:])
    assert np.array_equal(q,old('q')) and np.array_equal(x,source(k)[0][22400:])
    assert (np.diff(np.sort(A,2),axis=2)>0).all() and (A[:,:,:,None]==q[::2,None,None,8:]).any(3).all()
    assert np.array_equal(np.take_along_axis(H,A,2),np.take_along_axis(x[3::8,None],A,2))
    assert np.allclose(np.take_along_axis(H[:,:5],q[::2,None,:4],2),P[:,:5])
    for i in range(12):
        a=i//3;j=i%3
        times=np.arange(720)//240;I=times==a if a<3 else times!=1
        out=[P,B,N][j];y=[x[3::8][np.arange(720)[:,None],q[::2,:4]],x[7::8],x[4::8]][j]
        e=((out[I]-y[I,None])**2).mean(2)
        assert np.allclose(e.mean(0),s[k,i])
        for o in r['data'][i]:
            u=(o['t']-22403)//8
            assert I[u] and np.allclose(o['true'],y[u]) and np.allclose(o['pred'],out[u]) and np.array_equal(o['choice'],A[u])
        assert np.isclose(((out[u,0]-y[u])**2).mean(),e[:,0].max())
    if k==0:
        f,_,_=start(k)
        for l,name in enumerate(names[:-1]):
            alt=x.copy()
            alt[3::8]=1-x[3::8]
            ix=(np.arange(3,len(x),8)[:,None],A[:,l])
            alt[ix]=x[ix]
            for new,original in zip(life(f,alt,q,name),[A,P,B,N,H,V,L]):
                assert np.array_equal(new,original[:,l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([769,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6))
for i in [3,4,5,9,10,11]:
    for j in ([1,2,3,5] if i%3==0 else [2,4]):
        print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
