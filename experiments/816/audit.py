from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    domains=list(jobs(k))
    p,g,h,l=[np.load(here/f'{s}{k}.npy') for s in ['probeout','probeinfo','trainout','traininfo']]
    assert np.isfinite(p).all() and np.isfinite(h).all()
    assert np.array_equal(h[20:24].reshape(p[-1].shape),p[-1])
    assert (l[:,:,:,2]<np.arange(40)[:,None,None]).all()
    assert (g[:,:,0,1]<=16).all() and (l[:,:,0,1]<=16).all()
    assert np.array_equal(p[:,:,0],np.where(g[:,:,0,0,None,None]==1,p[:,:,5],p[:,:,4]))
    assert (g[:2,:,:,2]<24).all()
    assert (g[2:4,:,:,2]<40).all()
    assert np.array_equal(p[0,:,3],p[2,:,3])
    assert (g[1,:,2,1]==0).all()
    for m,start in enumerate([3072,2048,3072,2048,2560]):
        X,Y,s,x,y,t,q,T=[v[start:start+512] for v in domains[m%2]]
        assert (s!=t).all()
        choice=p[m,:,:,:,0].argmax(2)
        reg=T[:,:,0].max(1)[:,None]-T[np.arange(512)[:,None],choice,0]
        err=((p[m]-T[:,None])**2).mean((2,3))
        for j,V in enumerate([reg,err]):
            assert np.allclose(V.mean(0),r['cost'][m*2+j])
            for ex,i in zip(r['data'][m*2+j],[0,V[:,0].argmax()]):
                assert ex['i']==start+i and np.array_equal(ex['truth'],T[i]) and np.array_equal(ex['pred'],p[m,i])
        if m==2:
            C=np.column_stack([X.mean((1,2,3)),(X*X).mean((1,2,3))])
            B=domains[1][0][:2048].reshape(16,-1)
            Z=np.column_stack([B.mean(1),(B*B).mean(1)])
            assert np.min(np.linalg.norm(C[:,None]-Z,axis=2))>.25
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([816,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print('routes',np.array([r['routes'] for r in rows]).mean(0))
for i in range(4,8):
 e=v[:,i,0]-v[:,i-4,0]
 print(i,'change',np.quantile(e[idx].mean(1),[.025,.975]),'saving',a[i,1:,1:3].round(5),'loss worlds', [np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
