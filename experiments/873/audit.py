from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,u,m,y,o=source(k)
    f,inv,cov=features(x,u,y)
    for j in range(3):
        train,test=split(j,o)
        assert len(train)==16384 and (o[train//8192]!=j).all() and (o[(test-24576)//8192]==j).all()
        d=dict(np.load(here/f'raw{k}_{j}.npz'))
        if k==0:
            v=y.copy();v[test[20:]]=1-v[test[20:]]
            alt=predict(x,u,m,v,train,test)
            for key in ['w','v','s','l']:assert np.array_equal(alt[key],d[key])
            assert np.allclose(alt['pred'][:21],d['pred'][:21])
        a=(f[train]*(u-x)[train,:,None]).reshape(-1,12)
        q=np.linalg.lstsq(np.vstack([a,np.eye(12)*np.sqrt(.0001*len(a))]),np.r_[(y-x)[train].ravel(),np.zeros(12)],rcond=None)[0]
        assert np.allclose(q,d['w'])
        for t in [0,1,511,8191]:
            i=test[t];h=slice(i-32,i)
            w=np.clip(((u[h]-x[h])*(y[h]-x[h])).mean()/(((u[h]-x[h])**2).mean()+.5e-9),0,1)
            assert np.allclose(w,cov[i])
        assert np.allclose(x[test]+np.clip(f[test]@q,0,1)*(u-x)[test],d['pred'][:,0])
        for l,n in enumerate([512,8192]):
            e=((d['pred'][:n]-y[test[:n],None])**2).mean(2)
            assert np.allclose(r['cost'][2*j+l],e.mean(0))
            for a,t in zip(r['data'][2*j+l],[0,e[:,0].argmax()]):
                assert np.allclose(a['truth'],y[test[t]]) and np.allclose(a['pred'],d['pred'][t]) and np.allclose(a['weight'],d['h'][t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([873,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(6):
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),a[i,:,2].round(6))
 print([np.where(d[:,i,j]<=0)[0].tolist() for j in (1,2,3)])
