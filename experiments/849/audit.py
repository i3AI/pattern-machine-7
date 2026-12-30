from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    for l,w in enumerate([12,48]):
        x,m,maps,g,pair=stream(k,w)
        d=dict(np.load(here/f'raw{k}_{w}.npz'))
        assert (m.sum(2)==w//2).all() and (g.sum(1)==w//2).all()
        assert (d['W'][:13]==d['W'][0]).all() and (d['W'][:,2]==d['W'][0,0]).all()
        assert np.allclose(d['W'].diagonal(axis1=2,axis2=3),0)
        z=(2.*x[:,:5]-1)*m
        if k==0:
            alt=learn(z[:2240],maps,g[:2240])
            assert np.array_equal(alt['P'],d['P'][:704])
            for a in (0,16,35,59):
                ix=np.delete(np.arange(w),a%w)
                j=1536+32*a
                b=np.array([i for i in range(j) if i<1536 or i>=1920])[-384:]
                q=d['early'][b][:,ix]
                for u,name in enumerate(['late','early']):
                    y=d[name][b,a%w]
                    coef=np.linalg.solve(q.T@q+.1*len(q)*np.eye(len(ix)),q.T@y)
                    assert np.allclose(coef,d['W'][a,u,a%w,ix])
        for i in range(6):
            sel=(d['s'][:,i]>0).astype(int)
            idx=maps.argmax(2)[sel,np.arange(w)];strength=maps.max(2)[sel,np.arange(w)]
            p=z[1536:,-1]
            for h in range(3):
                p=p[np.arange(len(p))[:,None],idx]*strength
                if h!=1:assert np.allclose(.5+.5*p,d['P'][:,h//2,i])
        assert (d['P'][:,:,-1]==.5).all()
        for j,h in enumerate([5,7]):
            for a,b in enumerate(splits(pair)):
                if a:assert ((pair[b-384,0]==pair[b-384,1])==(a==5)).all()
                e=(d['P'][b,j]-x[1536+b,None,h])**2
                row=12*l+2*a+j
                assert np.allclose(e.mean((0,2)),r['cost'][row])
                for ex in r['data'][row]:
                    i=ex['i']
                    assert i-1536 in b and np.array_equal(ex['truth'],x[i,h]) and np.array_equal(ex['pred'],d['P'][i-1536,j])
                    assert np.array_equal(ex['x'],np.where(m[i],x[i,:5],-1))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([849,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(4))
for i in range(24):
 if i%12 in (0,1,4,5,6,7,8,9):
    print(i,a[i,[1,2,3,4,6],1].round(5),np.flatnonzero(d[:,i,1]<=0))
