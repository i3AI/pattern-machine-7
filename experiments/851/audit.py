from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,m,ref=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    assert (m.sum(2)==6).all()
    with np.load(here.parent/f'845/raw{k}.npz') as old:
        assert np.array_equal(d['W'][0,0],old['fast'][3,0])
        assert np.array_equal(d['past'][0,-2:],old['tail'][3])
        assert (d['W'][:,1]==old['fast'][3,0]).all()
        if k==0:
            z=np.where(m,x,12.)
            z[400:]=9.
            alt=learn(old,z[:401],m[:401],ref)
            assert np.array_equal(alt['P'],d['P'][:401])
    for j,(z,v) in enumerate(ref):
        for b in range(13):
            w=d['W'][128*b,0] if b<12 else d['fast'][0]
            p=[np.clip(.5+w@np.r_[np.where(v[i-1,-2:],z[i-1,-2:]-.5,0).ravel(),1],0,1) for i in range(2,32)]
            assert np.isclose(((p-z[2:,0])**2).mean(),d['probes'][b,j])
    a=np.where(m,x-.5,0)
    mean=a.sum(1)/np.maximum(1,m.sum(1))
    obs=np.stack([a[:,0],mean],1)
    mask=np.stack([m[:,0],m.any(1)],1)
    delta=d['msg'][:,:,None]-d['base']
    for i in [3,130,777,1024,1535]:
        assert np.allclose(d['past'][i],a[:i].reshape(-1,12)[-18:])
        assert np.allclose(d['hist'][i,1],mean[i-2:i])
        for l,u in enumerate([0,1,3,2]):
            q=d['hist'][i,u] if u<3 else d['past'][i,-2:]
            assert np.allclose(d['msg'][i,[0,1,3,4][l]],np.clip(d['U'][i,u]@np.r_[q.ravel(),1],-.5,.5))
        assert np.allclose(d['msg'][i,2],np.clip(d['D'][i]@np.r_[d['past'][i].ravel(),1],-.5,.5))
        w=.97**np.arange(i-1,-1,-1)[:,None,None,None]*mask[:i,None]
        weight=np.clip((w*delta[:i]*(obs[:i,None]-d['base'][:i])).sum((0,3))/(.01+(w*delta[:i]**2).sum((0,3))),0,1)
        weight[-1]=0
        assert np.allclose(weight,d['alpha'][i])
    assert np.array_equal(d['msg'][1:,5],d['msg'][:-1,0])
    assert np.allclose(.5+d['base']+d['alpha'][:,:,:,None]*delta,d['P'])
    for j in range(3):
        ix=np.r_[np.arange(768+128*j,896+128*j),np.arange(1152+128*j,1280+128*j)]
        for h,target in enumerate([x[:,0],x.mean(1)]):
            assert np.allclose(((d['P'][ix,:,h]-target[ix,None])**2).mean((0,2)),r['cost'][2*j+h])
            for ex in r['data'][2*j+h]:
                i=ex['i']
                assert i in ix and np.array_equal(ex['truth'],target[i]) and np.array_equal(ex['pred'],d['P'][i,:,h])
print(np.mean([r['probes'] for r in rows],0).round(4))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([851,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in range(6):print(i,a[i,1:,1:3].round(6),np.flatnonzero(d[:,i,1]<=0))
