from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    for l,w in enumerate([12,48]):
        x,m,maps,g,random,ops,rule,wire=stream(k,w)
        d=dict(np.load(here/f'raw{k}_{w}.npz'))
        assert (m.sum(2)==w//2).all() and g.sum()==w//2
        assert not np.any((rule[:1536]==1-g).all(1))
        assert (rule[1536:1920]==1-g).all() and (rule[1920:2304]==g).all()
        assert (g[ops]!=g).any()
        z=(2.*x[:,:5]-1)*m
        e=np.zeros_like(d['e'])
        for j in range(4):
            for i in range(2):
                e+=(2*i-1)*z[:,j+1]*z[:,j,maps[i].argmax(1)]*maps[i].max(1)
        assert np.allclose(e,d['e'])
        if k==0:
            alt=learn(z[:1537],maps,1-g,random,ops[:1537])
            assert np.array_equal(alt['P'],d['P'][:1537])
            v=np.linalg.svd(e[:1536]-e[:1536].mean(0),full_matrices=False)[2][0]
            a=v>np.median(v)
            assert (a==d['labels'][0]).all() or (a!=d['labels'][0]).all()
        for u,b in enumerate(d['labels']):
            s=e@(b[:,None]==b[None,:])
            diff=(s>0)!=d['sel'][:,u]
            assert (abs(s[diff])<1e-12).all()
            if diff.any():print('roundoff',k,w,u,diff.sum())
        for i in range(8):
            p=z[:,-1]
            for h in range(3):
                p=p[np.arange(len(p))[:,None],d['idx'][:,i]]*d['gain'][:,i]
                if h!=1:assert np.allclose(.5+.5*p,d['P'][:,h//2,i])
        for j,h in enumerate([5,7]):
            for a in range(3):
                b=np.arange(384*a,384*(a+1))+1536
                e=(d['P'][b,j]-x[b,None,h])**2
                row=6*l+2*a+j
                assert np.allclose(e.mean((0,2)),r['cost'][row])
                for ex in r['data'][row]:
                    i=ex['i']
                    assert i in b and np.array_equal(ex['truth'],x[i,h]) and np.array_equal(ex['pred'],d['P'][i,j])
                    assert np.array_equal(ex['x'],np.where(m[i],x[i,:5],-1))
print(np.mean([r['match'] for r in rows],0),np.mean([r['acc'] for r in rows],0))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([848,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in [0,1,2,3,6,7,8,9]:print(i,a[i,[1,2,3,4,5,7],1].round(6),a[i,1,2],np.flatnonzero(d[:,i,1]<=0))
