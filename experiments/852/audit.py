from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,m,ref,shift=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    assert (m.sum(2)==6).all() and (abs(shift[384:1152])==.22).all() and (shift[1152:]==0).all()
    assert np.array_equal(d['R'][:,5],shift) and np.array_equal(d['R'][1:,3],d['R'][:-1,0])
    assert np.array_equal(d['snap'][:,1],d['snap'][:,4])
    with np.load(here.parent/f'851/raw{k}.npz') as old:
        assert (d['snap'][0]==old['fast'][0]).all()
        assert np.allclose(d['R'][0,0],np.clip(old['upper'][1]@np.r_[old['buf'][1].ravel(),1],-.5,.5))
        if k==0:
            z=np.where(m,x,89.)
            z[200:]=92
            alt=learn(old,z[:201],m[:201],ref,np.zeros_like(shift))
            assert np.array_equal(alt['P'][:200,:,:5],d['P'][:200,:,:5])
            assert np.array_equal(alt['P'][200,0,:5],d['P'][200,0,:5])
            for l in range(6):
                w=old['fast'][0].copy();a=old['tail'][-2:].copy()
                for i in range(128):
                    for t in range(8):
                        q=np.r_[a.ravel(),1]
                        p=np.clip(.5+d['R'][i,l]+w@q,0,1)
                        if l!=4:assert np.allclose(p,d['P'][i,t,l])
                        w+=.175*np.outer((x[i,t]-p)*m[i,t],q)/(1+q@q)
                        a[0]=a[1];a[1]=m[i,t]*(x[i,t]-.5-d['R'][i,l])
                assert np.allclose(w,d['snap'][1,l])
    for j,(z,v) in enumerate(ref):
        q=np.column_stack([np.where(v,z-.5,0)[1:-1,-2:].reshape(-1,24),np.ones(len(z)-2)])
        p=np.clip(.5+q@d['snap'].transpose(0,1,3,2),0,1)
        assert np.allclose(((p-z[2:,0])**2).mean((2,3)),d['probes'][:,:,j])
    for j in range(3):
        for u,cycles in enumerate([[1,2],[3]]):
            ix=np.hstack([np.arange(128)+128*j+384*i for i in cycles])
            for h,sl in enumerate([slice(0,1),slice(1,8)]):
                n=4*j+2*u+h
                assert np.allclose(((d['P'][ix,sl]-x[ix,sl,None])**2).mean((0,1,3)),r['cost'][n])
                for ex in r['data'][n]:
                    i,t=ex['i'],ex['t']
                    assert i in ix and np.array_equal(ex['pred'],d['P'][i,t]) and np.array_equal(ex['truth'],x[i,t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([852,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in range(12):print(i,a[i,1:,1].round(5),np.flatnonzero(d[:,i,1]<=0))
p=np.array([r['probes'] for r in rows])[:,4:10].mean((1,3))
print('probe',p.mean(0),np.quantile((p-p[:,1:2])[idx].mean(1),[.025,.975],axis=0))
for i in [1,5,9]:print('Last vs Plain savings',np.quantile((v[:,i,1]-v[:,i,2])[idx].mean(1),[.025,.975]))
