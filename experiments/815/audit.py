from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    X=digits(k)[:,1:13,1:13].reshape(-1,144)
    for l,(a,b,t,order) in enumerate(layout(k)):
        assert len(np.unique(order))==144 and len(np.unique(np.r_[a,b,t]))==3072
        A,B,C=X[:,order].transpose(1,0,2)
        P=np.load(here/f'p{k}_{l}.npy')
        mu=np.stack([C[b].mean(0)]*6+[C[a].mean(0)])
        def ridge(x,y,z):
            u=x-x.mean(0);v=y-y.mean(0)
            return y.mean(0)+(z-x.mean(0))@np.linalg.solve(u.T@u+.01*len(u)*np.eye(u.shape[1]),u.T@v)
        L=ridge(A[a],B[a],A[t])
        phi=np.cov(B[:2048].T,bias=True)+.01*np.eye(48)
        s,U=np.linalg.eigh(phi)
        D=U/np.sqrt(s)
        assert np.allclose(P[:,2],ridge(B[b]@D,C[b],L@D))
        assert np.allclose(P[:,6],ridge(A[a],C[a],A[t]))
        J=(A[a]-A[a].mean(0)).T@(B[a]-B[a].mean(0))/len(a)
        K=(B[b]-B[b].mean(0)).T@(C[b]-C[b].mean(0))/len(b)
        W=D@np.linalg.eigh(D.T@(J.T@J+K@K.T)@D)[1][:,-8:]
        assert np.allclose(P[:,0],ridge(B[b]@W,C[b],L@W))
        err=np.zeros((1024,7))
        for j in range(7):
            for n in range(0,1024,8):
                picks=((P[n:n+8,j]-mu[j])@(C[t[n:n+8]]-mu[j]).T).argmax(1)
                err[n:n+8,j]=picks!=np.arange(8)
        mse=np.mean((P-C[t,None])**2,axis=2)
        for i,H in enumerate([err,mse]):
            assert np.allclose(r['cost'][2*l+i],H.mean(0))
            for ex in r['data'][2*l+i]:
                j=ex['i']
                assert np.array_equal(ex['truth'],C[t[j]]) and np.array_equal(ex['pred'],P[j])
                assert np.array_equal(ex['options'][j%8],C[t[j]])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([815,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6));print(a[:,:,1:3].round(6))
print('pair errors',np.array([r['parts'] for r in rows]).mean(0))
for i in range(4):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,7)])
