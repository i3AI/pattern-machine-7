from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    R,A,P,L=[D[h] for h in ['R','A','P','labels']]
    x,m,y,s=sources(k)
    typ=np.arange(4096)//64%2
    original=np.column_stack([x,m.reshape(-1,48),y])
    assert np.array_equal(original[typ==0],digits(k)[:2048,1:13,1:13].reshape(-1,144))
    assert np.packbits(original[typ==1].astype('uint8')).tobytes()==(here.parent/'434/code.txt').read_bytes()[k*36864:(k+1)*36864]
    observed=m[np.arange(4096),s]
    plain=np.column_stack([x,np.full(len(x),2)])
    measured=np.column_stack([x,observed,np.full(len(x),2)])
    def ridge(f,v):
        return np.linalg.solve(f.T@f+.01*len(f)*np.eye(f.shape[1]),f.T@v)
    for j in range(4):
        for b in range(1024,3072,128):
            ti=np.flatnonzero(s[:b]==j);vi=np.flatnonzero(s[b:b+128]==j)+b
            p=measured[vi]@ridge(measured[ti],y[ti])
            g=plain[vi]@ridge(plain[ti],np.column_stack([y[ti],observed[ti]]))
            assert np.allclose(L[vi-1024,0],((g[:,:48]-y[vi])**2-(p-y[vi])**2).mean(1))
            assert np.allclose(L[vi-1024,1],((g[:,48:]-observed[vi])**2).mean(1))
        take=np.flatnonzero(s[1024:3072]==j)
        assert np.allclose(plain[3072:]@ridge(plain[1024+take],L[take]),R[:,[0,4],j])
        assert np.allclose(R[:,2,j],L[take,0].mean())
        ti=np.flatnonzero(s[:3072]==j)
        assert np.allclose(D['lower'][j,:,0],fit(inputs(x[:3072],observed[:3072]),s[:3072],y[:3072,0],np.ones(3072,bool))[:,j])
        for h in range(6):
            ii=np.flatnonzero(A[:,h]==j)
            vv=ii+3072
            f=plain[vv] if h==5 else np.column_stack([x[vv],m[vv,j],np.full(len(ii),2)])
            assert np.allclose(P[ii,h],f@ridge((plain if h==5 else measured)[ti],y[ti]))
    assert np.array_equal(A,R.argmax(2)) and np.array_equal(A[:,1],s[3072:])
    assert np.array_equal(A[:,5],A[:,0]) and np.array_equal(A[:,3],(A[:,0]+1)%4)
    err=((P-y[3072:,None])**2).mean(2)
    for i in range(6):
        ids=np.flatnonzero(typ[3072:]==i//3)
        idx=[ids,ids[:256],ids[256:]][i%3]
        assert np.allclose(r['cost'][i],err[idx].mean(0))
        assert np.allclose(r['shares'][i],np.eye(4)[A[idx]].mean(0))
        for e,j in zip(r['data'][i],[idx[0],idx[err[idx,0].argmax()]]):
            assert e['i']==j and np.array_equal(e['pred'],P[j]) and np.array_equal(e['truth'],y[j+3072])
            assert np.array_equal(e['observed'],m[j+3072,A[j]])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([830,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6));print(a[[0,3]].round(6))
print(np.mean([r['shares'] for r in rows],0)[[0,3],0].round(3))
for h in [0,3]:
    for i in range(1,6):print(h,i,np.flatnonzero(d[:,h,i]<=0))
