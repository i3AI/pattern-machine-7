from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    P,A,R,H,U,L=[D[h] for h in ['P','A','R','shadow','now','train']]
    X,Y,T,keep,s=challenge(k)
    assert np.isfinite(P).all() and np.isfinite(R).all()
    assert (keep[:2048].sum(1)!=2).all() and (keep[2048:].sum(1)==2).all()
    assert np.array_equal(A,R.argmax(2)) and np.array_equal(A[:,5],s[2048:])
    assert np.array_equal(A[:,0],A[:,-1]) and np.array_equal(P[:,-1],H[:,-1])
    assert np.array_equal(P[A[:,:,None]!=np.arange(4)],H[A[:,:,None]!=np.arange(4)])
    loss=np.square(T[2048:,None,1]-P).reshape(2048,7,64).mean(2)
    for j,idx in enumerate([np.arange(2048),np.arange(1024),np.arange(1024,2048)]):
        assert np.allclose(loss[idx].mean(0),r['cost'][j])
        assert np.allclose(keep[2048+idx[:,None],A[idx]].mean(0),r['hit'][j])
        for e,i in zip(r['data'][j],[idx[0],idx[loss[idx,0].argmax()]]):
            assert e['i']==i and np.array_equal(e['pred'],P[i]) and np.array_equal(e['truth'],T[2048+i,1])
            assert np.array_equal(e['observed'],T[2048+i,0,A[i]]) and np.array_equal(e['rank'],R[i])
    if k==0:
        model=restore(k);predictions(model,environment(k))
        z=[features(model,X[:,i],Y[:,i]) for i in range(2)]
        masked=T.copy()
        masked[:2048][np.broadcast_to(s[:2048,None,None]!=np.arange(4),(2048,2,4))]=np.nan
        masked[2048:,1]=np.nan
        for h,w in Loop(model).run(*z,masked,s).items():assert np.array_equal(w,D[h])
        for i in range(30):
            q=np.broadcast_to(2*np.eye(4),(1,4,4,4))
            def readout(j):return read(model,X[i:i+1,j],Y[i:i+1,j],q).reshape(4,4,4)[s[i]]
            model.h*=.9
            err=np.square(readout(0)-T[i,0,s[i]]).mean()
            before=model.h.copy()
            model.h*=.9**4;prior=readout(1)
            model.h=before/.9
            score,n=model.score.copy(),model.n.copy()
            model.choose(X[i,0],Y[i,0],s[i],q[0,0],T[i,0,s[i]],0,q[0,0])
            model.score,model.n=score,n
            model.h*=.9**4
            gain=np.square(prior-T[i,1,s[i]]).mean()-np.square(readout(1)-T[i,1,s[i]]).mean()
            assert np.allclose([gain,err],L[i])
        for j,f in enumerate([z[0][0].reshape(4096,64),z[0][1],z[0][2],z[0][0].reshape(4096,64)]):
            f=np.column_stack([f,np.full(4096,2.)])
            for m in range(4):
                take=s[:2048]==m;B=f[:2048][take]
                w=np.linalg.solve(B.T@B+.01*len(B)*np.eye(B.shape[1]),B.T@L[take,int(j==3)])
                assert np.allclose(f[2048:]@w,R[:,j,m])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([826,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6));print(a[0].round(6));print(a[2,:,1:3].round(6))
print(np.mean([r['hit'] for r in rows],0).round(4))
for i in range(1,7):print(i,np.flatnonzero(d[:,0,i]<=0))
