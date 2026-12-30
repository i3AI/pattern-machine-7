from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    x,ids=source(k);P=load('pred');Z=load('messages')
    assert np.array_equal(ids,np.load(here.parent/'763'/f'ids{k}.npy'))
    base=0;previous=None
    for j,d in enumerate((2,4,8,16,32)):
        n=64//d
        p=P[:,base:base+n].reshape(-1,5,16);z=Z[:,base:base+n].reshape(-1,4,16)
        y=np.stack([x[h::d] for h in range(d)]).mean(0)
        if d==2:assert np.allclose(p,p[:,:1],atol=1e-8)
        assert np.allclose(y,z[:,2]) and np.array_equal(z[:,3],x[d-1::d])
        for phase in range(5):
            lo=4480*phase//d;hi=lo+4480//d-1;i=j*5+phase
            e=((p[lo:hi]-y[lo+1:hi+1,None])**2).mean(2)
            assert np.allclose(e.mean(0),s[k,i])
            for o in r['data'][i]:
                q=o['t']//d
                assert lo<=q<hi and np.allclose(o['pred'],p[q]) and np.allclose(o['true'],y[q+1]) and np.allclose(o['x'],x[q*d:(q+1)*d])
            assert np.isclose(e[q-lo,0],e[:,0].max())
        if k==0:
            for l in range(5):
                A=x.reshape(-1,d*16) if d==2 or l==4 else previous[:,l].reshape(-1,32)
                X=np.column_stack([A,np.ones(len(A))])
                for b in [69,140,283,349]:
                    t=n*b;M=X[:t-1];V=y[1:t];B=np.linalg.solve(M.T@M+.5*np.eye(M.shape[1]),M.T@V)
                    assert np.allclose((X[t:t+n]@B).clip(0,1),p[t:t+n,l],atol=1e-7)
                    if l<2:
                        R=np.linalg.eigh(np.cov((M@B).T))[1][:,-4:]
                        m=V.mean(0)
                        a=p[t:t+n,l] if l==0 else A[t:t+n].reshape(n,2,16).mean(1)
                        assert np.allclose((a-m)@R@R.T+m,z[t:t+n,l],atol=1e-7)
        previous=z;base+=n
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([772,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0)[[3,4,13,14,23,24]].round(6))
for i in (13,14,23,24):
    for j in range(1,5):print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
