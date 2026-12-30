from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    I=digits(k);X,Y,U,V,mask=views(I)
    rng=np.random.default_rng([813,k]);t=rng.integers(4,size=len(I));s=(t+rng.integers(1,4,size=len(I)))%4
    n=np.arange(len(I));T=V[n,t];P=np.load(here/f'out{k}.npy')
    assert np.isfinite(P).all() and (s!=t).all()
    for j in range(4):
        c=3+4*(j//2);r0=7*(j%2)+3
        assert mask[r0:r0+4,c:c+4].all()
        assert np.array_equal(V[:,j],I[:,r0:r0+4,c:c+4].transpose(0,2,1))
        assert np.array_equal(U[:,j,:,:3],I[:,r0-3:r0,c:c+4].transpose(0,2,1))
    other=I.copy();other[:,mask]=99
    xx,yy,*_=views(other)
    assert np.array_equal(X,xx) and np.array_equal(Y,yy)
    assert np.array_equal(P[:,3],np.repeat(U[n,t,:,2:3],4,axis=2))
    for end in (2048,2944):
        for h in range(4):
            ix=np.flatnonzero(s[:end]==h)
            x=np.concatenate([np.broadcast_to(np.column_stack([X[ix].reshape(len(ix),-1),Y[ix].reshape(len(ix),-1)])[:,None],(len(ix),4,128)),U[ix,h]],2).reshape(-1,132)
            y=V[ix,h].reshape(-1,4)
            W=np.linalg.solve(x.T@x/len(x)+.01*np.eye(132),x.T@y/len(x))
            for j in range(end,end+128):
                if t[j]==h:assert np.allclose(features(X[j],Y[j],U[j,h])@W,P[j,4])
    reg=T[:,:,0].max(1)[:,None]-T[n[:,None],P[:,:,:,0].argmax(2),0]
    err=np.square(P-T[:,None]).mean((2,3))
    for m,h in enumerate([-1,0,1,2,3]):
        sel=(n>=2048)&((t==h)|(h<0))
        for l,H in enumerate([reg,err]):
            idx=2*m+l
            assert np.allclose(H[sel].mean(0),r['cost'][idx])
            z=np.flatnonzero(sel)
            for ex,j in zip(r['data'][idx],[z[0],z[H[sel][:,0].argmax()]]):
                assert ex['i']==j and np.array_equal(ex['pred'],P[j]) and np.array_equal(ex['truth'],T[j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([813,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
print(a[:2,:,1:3].round(6))
for i in range(2):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
