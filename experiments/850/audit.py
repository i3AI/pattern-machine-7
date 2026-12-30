from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    for l,w in enumerate([12,48]):
        x,m,maps,bank,context,pair,switch=stream(k,w)
        d=dict(np.load(here/f'raw{k}_{w}.npz'))
        assert (m.sum(2)==w//2).all() and np.array_equal(context[1:]!=context[:-1],switch[1:])
        assert r['counts'][l]==switch[1536:].sum()
        with np.load(here.parent/f'849/raw{k}_{w}.npz') as old:assert np.array_equal(bank,old['W'][[0,35],0])
        z=(2.*x[:,:5]-1)*m
        y=d['err'][:,0]-d['err'][:,1]
        assert np.allclose(np.lib.stride_tricks.sliding_window_view(y,8)[:-1].mean(1),d['choice'][8:,2])
        if k==0:
            alt=learn(z[:1600],maps,bank,1-context[:1600])
            assert np.allclose(alt['choice'],d['choice'][:1600])
            assert np.allclose(alt['P'][:,:,:5],d['P'][:1600,:,:5])
            i,j=np.triu_indices(w,1)
            for t in [1536,2816]:
                u=d['e'][t-1032:t]
                for j0,v in enumerate([u[:,i]*u[:,j],u]):
                    a=np.lib.stride_tricks.sliding_window_view(v,8,axis=0).mean(2)
                    q=a[:-1]
                    b=np.linalg.solve(q.T@q+10.24*np.eye(q.shape[1]),q.T@y[t-1024:t])
                    assert np.isclose(a[-1]@b,d['choice'][t,j0])
        for j in range(3):
            assert np.allclose(d['s'][:,j],d['e']+d['msg'][np.arange(len(x)),(d['choice'][:,j]>0).astype(int)])
        assert np.allclose(d['s'][:,4],d['e']+d['msg'].mean(1))
        assert np.allclose(d['s'][:,5],d['e']+d['msg'][np.arange(len(x)),context])
        for i in range(7):
            sel=(d['s'][:,i]>0).astype(int)
            idx=maps.argmax(2)[sel,np.arange(w)];strength=maps.max(2)[sel,np.arange(w)]
            p=z[:,-1]
            for h in range(3):
                p=p[np.arange(len(p))[:,None],idx]*strength
                if h!=1:assert np.allclose(.5+.5*p,d['P'][:,h//2,i])
        for j,h in enumerate([5,7]):
            for a,b in enumerate(splits(pair,switch)):
                assert (b>=1536).all()
                if a==2:assert all(switch[i-7:i+1].any() for i in b)
                e=(d['P'][b,j]-x[b,None,h])**2
                row=6*l+2*a+j
                assert np.allclose(e.mean((0,2)),r['cost'][row])
                for ex in r['data'][row]:
                    i=ex['i']
                    assert i in b and np.array_equal(ex['truth'],x[i,h]) and np.array_equal(ex['pred'],d['P'][i,j])
                    assert np.array_equal(ex['hist'],d['e'][i-8:i]) and np.array_equal(ex['x'],np.where(m[i],x[i,:5],-1))
print(np.mean([r['acc'] for r in rows],0),np.sum([r['counts'] for r in rows],0))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([850,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in [0,1,2,3,6,7,8,9]:
    print(i,a[i,1:,1].round(5),np.flatnonzero(d[:,i,4]<=0))
    print('Recent vs Rolling,Equal and Known vs Equal',np.quantile((v[:,i,[3,4,4]]-v[:,i,[2,2,5]])[idx].mean(1),[.025,.975],axis=0).round(5))
