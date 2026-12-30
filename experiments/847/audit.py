from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    for l,w in enumerate([12,48]):
        x,m,rule,wire,rng=stream(k,w)
        d=dict(np.load(here/f'raw{k}_{w}.npz'))
        assert (m.sum(2)==w//2).all() and not (wire[0]*wire[1]).any() and not wire.diagonal(axis1=1,axis2=2).any()
        assert (rule[:4096].reshape(-1,2).sum(1)<2).all() and rule[4096:4864].all()
        z=(2.*x[:,:5]-1)*m
        if k==0:
            alt=fit(z,1-rule,wire,rng)
            assert np.array_equal(alt['P'][:,:,:3],d['P'][:,:,:3])
            for g in range(2):
                t=z[:4096][d['sel'][:4096,0]==g]
                a=t[:,:-1].reshape(-1,w);b=t[:,1:].reshape(-1,w)
                assert np.allclose(b.T@a/np.maximum(1,abs(b).T@abs(a)),d['corr'][g])
                assert np.allclose(abs(b).T@abs(a),d['count'][g])
        assert np.allclose(d['mats'][4],wire*.84)
        for j,h in enumerate([5,7]):
            for i in range(7):
                sel=d['sel'][4096:,i]
                p=z[4096:,-1]
                for _ in range(3 if j and i!=5 else 1):
                    mat=d['slow' if j and i==5 else 'mats'][i]
                    p=np.take_along_axis(p,mat.argmax(2)[sel],1)*mat.max(2)[sel]
                assert np.allclose(.5+.5*p,d['P'][:,j,i])
            for a in range(2):
                b=np.arange(768*a,768*(a+1))
                e=(d['P'][b,j]-x[4096+b,None,h])**2
                row=4*l+2*a+j
                assert np.allclose(e.mean((0,2)),r['cost'][row])
                for ex in r['data'][row]:
                    i=2*ex['i']
                    assert np.array_equal(ex['truth'],x[i:i+2,h]) and np.array_equal(ex['pred'],d['P'][i-4096:i-4094,j].transpose(1,0,2))
                    assert np.array_equal(ex['x'],np.where(m[i:i+2],x[i:i+2,:5],-1))
print(np.array([r['acc'] for r in rows]).round(3))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([847,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in [0,1,4,5]:print(i,a[i,1:,1:3].round(6),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [1,2,6]])
