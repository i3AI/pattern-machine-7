from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    X,Y,s,x,y,t,q,T=series(k)
    P,I,W,S,C=[np.load(here/f'{name}{k}.npy') for name in ['out','winner','weight','share','check']]
    n=np.arange(1024,len(t));count=n//512-1
    assert (s!=t).all() and len(t)==9064 and np.isfinite(P).all()
    assert not P[:1024].any() and (I[n]<2*count[:,None]).all()
    assert np.allclose(W[n,2],1) and np.allclose(W[n,3],1/(2*count)) and np.allclose(S[n,3],.5)
    assert (I[n,4]//2==count-1).all()
    for j,i in enumerate(n[n%97==0]):
        w,e=C[j]
        assert np.allclose(w.sum((1,2)),1)
        assert np.array_equal(I[i],w.reshape(5,-1).argmax(1)) and np.allclose(S[i],w[:,:,0].sum(1))
    for start in [1024,7168,8192]:
        stop=start+97-start%97
        z=slice(start-1024,start)
        u=Actor([dict(X=X[z],Y=Y[z],s=s[z],x=x[z],y=y[z],h=np.zeros(16),loss=np.zeros(2),basis=None)])
        for i in range(start,stop+1):
            O,e=u.step(X[i],Y[i],s[i],x[i],y[i],t[i],q[i])
            if i==stop:
                j=np.flatnonzero(n[n%97==0]==i)[0]
                assert np.allclose(C[j,1,0,i//512-2],e)
            if start==1024:
                assert np.allclose(P[i,0],S[i,0]*O[0]+(1-S[i,0])*O[1])
            p=P[i,0,:,0].argmax();u.update(t[i],q[i,p],T[i,p])
    reg=T[:,:,0].max(1)[:,None]-np.take_along_axis(T[:,:,0],P[:,:,:,0].argmax(2),1)
    err=np.square(P-T[:,None]).mean((2,3))
    for j,m in enumerate(masks(k,len(t))):
        z=np.flatnonzero(m)
        for i,H in enumerate([reg,err]):
            assert np.allclose(r['cost'][j*2+i],H[m].mean(0))
            for ex,l in zip(r['data'][j*2+i],[z[0],z[H[z,0].argmax()]]):
                assert ex['i']==l and np.array_equal(ex['truth'],T[l]) and np.array_equal(ex['pred'],P[l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([820,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in range(8,14):print(i,a[i,1:,1:3].round(4),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in (1,2,3,4)])
print('return change',np.quantile((v[:,10:14]-v[:,:4])[idx].mean(1),[.025,.975],0).round(4))
