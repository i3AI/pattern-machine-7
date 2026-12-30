from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    X,Y,tests,long,s=paired(k)
    assert np.array_equal(tests[0][:,0],tests[1][:,0])
    assert np.array_equal(tests[0][:,1][long],tests[1][:,1][long])
    assert np.all(long.sum(1)==2)
    assert np.allclose(r['change'],(D['A8']!=D['A1']).mean(0))
    assert np.array_equal(D['A8'][:,1],D['A1'][:,0])
    for m,age in enumerate([8,1]):
        P,U,B,H,W,A,R=[D[h+str(age)] for h in 'PUBHWAR']
        T=tests[m]
        assert np.array_equal(A,R.argmax(2)) and np.array_equal(A[:,2],s)
        assert np.array_equal(R[:,3],np.roll(R[:,0],1,axis=1))
        assert np.array_equal(R[:,0],R[:,5]) and np.array_equal(U[:,0],U[:,5])
        assert np.allclose(W[:,-1],.9**age)
        i=np.arange(len(s))[:,None]
        assert np.allclose(W[:,:5],R[i,0,A[:,:5]])
        assert np.allclose(P[i,np.arange(6),A],B+(H-B)*W[:,:,None,None])
        assert np.allclose((P[:,0]-P[:,5])[A[:,0,None]!=np.arange(4)],0)
        err=np.square(P-T[:,None,1]).reshape(len(s),6,64).mean(2)
        assert np.allclose(err.mean(0),r['cost'][m])
        assert np.allclose(long[i,A].mean(0),r['hit'][m])
        for e,l in zip(r['data'][m],[0,err[:,0].argmax()]):
            assert e['i']==l and np.array_equal(e['pred'],P[l]) and np.array_equal(e['truth'],T[l,1])
            assert np.array_equal(e['observed'],T[l,0,A[l]]) and np.array_equal(e['rank'],R[l])
    if k==0:
        model=restore(k)
        M,F,Z=features(model,X[:,0],Y[:,0])
        previous=np.load(here.parent/'828/raw0.npz')
        _,_,T,_,a,t=clocks(k)
        n=4096
        f=design(previous['M'][:n],np.zeros((n,64)),t[:n])[0]
        B=previous['B'][:n];delta=previous['H'][:n]-B
        err=T[np.arange(n),1,a[:n]]-B
        q=delta.reshape(n,16);z=err.reshape(n,16)
        gain=(np.square(z)-np.square(z-q*(.9**t[:n,None]))).mean(1)
        for j in range(4):
            sel=a[:n]==j;g=f[sel]
            reg=.01*len(g)*np.eye(g.shape[1])
            op=np.linalg.solve(g.T@g+reg,g.T@gain[sel])
            trust=np.linalg.solve((g.T*(q[sel]**2).sum(1))@g+reg,g.T@(q[sel]*z[sel]).sum(1))
            for age in (1,8):
                u=design(M,Z,np.full(len(X),age))[0]
                assert np.allclose(u@op,D['R'+str(age)][:,4,j])
                assert np.allclose(np.clip(u@trust,0,1),D['R'+str(age)][:,0,j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([829,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print(a.round(5))
for h in ['hit','change']:print(h,np.mean([r[h] for r in rows],0))
for i in range(1,6):print(i,np.flatnonzero(d[:,0,i]<=0))
