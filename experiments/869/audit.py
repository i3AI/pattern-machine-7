from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,y,w,f,l,t=world(k)
    for z in [l,t]:
        assert np.all(np.prod(z[:128],1)==-1) and np.all(np.prod(z[128:],1)==1)
        assert len(np.unique(z[:16],axis=0))==8
    for off,n in [(0,16),(4,128)]:
        d=dict(np.load(here/f'raw{k}_{n}.npz'))
        assert np.array_equal(np.sort(d['order']),np.arange(n))
        if k==0:
            g=y.copy();g[n:]=12
            a=forecast(x,g,w,f,n,d['order'])
            assert np.allclose(a['maps'],d['maps']) and np.allclose(a['pred'][:,:,0],d['pred'][:,:,0])
        u=encode(x[:n],w,f[0])[0];v=encode(y[:n],w,f[0])[0]
        a,b,m,h=encode(x[128:129],w,f[0])
        c=np.linalg.lstsq(np.vstack([u-u.mean(0),np.sqrt(n*.01)*np.eye(12)]),np.vstack([v-v.mean(0),np.zeros((12,12))]),rcond=None)[0]
        q=(a-u.mean(0))@c+v.mean(0)
        assert np.allclose(q,d['codes'][0,0,1])
        assert np.allclose((m+h.T*q)@f[0],d['maps'][0,0])
        assert np.allclose(.5+(np.concatenate([x[128:,-1:],y[128:,:7]],1)[:,None]-.5)@d['maps'],d['pred'])
        for j in range(4):
            z=d['pred']-y[128:,None,:8]
            if j<2:z=z[:,:,:1]
            if not j%2:z=z@f[2,4:8].T
            e=(z**2).mean((2,3))
            assert np.allclose(e.mean(0),r['cost'][off+j])
            for a,i in zip(r['data'][off+j],[0,e[:,0].argmax()]):
                assert np.allclose(a['truth'],y[i+128,0]) and np.allclose(a['pred'],d['pred'][i,:,0]) and np.allclose(a['x'],x[i+128,-1])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([869,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(8):
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6))
print([[np.where(d[:,i,j]<=0)[0].tolist() for j in range(1,9)] for i in [0,4,5]])
