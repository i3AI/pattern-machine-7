from run import *
rows=json.loads((here/'results.json').read_text())
effects=[]
for k,r in enumerate(rows):
    x,m,ref=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    if (here/'invalid-control').exists():
        with np.load(here/'invalid-control'/f'raw{k}.npz') as prior:
            for key in ('P','S'):
                assert np.array_equal(d[key][...,:7,:],prior[key][...,:7,:])
    assert (m.sum(2)==6).all()
    with np.load(here.parent/f'854/raw{k}.npz') as old:
        assert (d['snap'][0,:,:,:25]==old['fast']).all()
        assert (d['snap'][0,:,:,25:]==0).all()
        if k==0:
            z=np.where(m,x,12.)
            z[400:]=9.
            alt=learn(old,z[:401],m[:401],ref)
            assert np.array_equal(alt['P'][:400],d['P'][:400])
            assert np.array_equal(alt['P'][400,0],d['P'][400,0])
            W=old['fast'].copy();t=old['tail'].copy()
            for i in range(128):
                for j in range(8):
                    q=np.r_[t.ravel(),1]
                    f=np.clip(.5+W@q,0,1)
                    assert np.allclose(f,d['P'][i,j,7])
                    W+=.175*np.outer((x[i,j]-f)*m[i,j],q)/(1+q@q)
                    t[0]=t[1];t[1]=(x[i,j]-.5)*m[i,j]
            assert np.allclose(W,d['snap'][1,7,:,:25])
    assert np.allclose(d['q'][:,[0,2],37:],d['S'][:,[0,2]]-.5)
    assert np.allclose(d['q'][1:,5,37:],d['S'][:-1,5]-.5)
    assert np.allclose(d['u'][1:,:2,37:],d['P'][:-1,:,:2].mean(1)-.5)
    assert np.allclose(d['u'][2:,5,37:],d['P'][:-2,:,5].mean(1)-.5)
    assert not d['q'][:,[1,3,7],37:].any() and not d['u'][:,[2,3,7],37:].any()
    assert np.allclose(d['q'][1:,:7,25:37],d['P'][:-1,-1,:7]-.5)
    for j,(z,v) in enumerate(ref):
        q=np.column_stack([np.where(v,z-.5,0)[1:-1,-2:].reshape(-1,24),np.ones(len(z)-2)])
        p=np.clip(.5+q@d['snap'][:,:,:,:25].transpose(0,1,3,2),0,1)
        assert np.allclose(((p-z[2:,0])**2).mean((2,3)),d['probes'][:,:,j])
    effects.append([abs(d['P'][768:,:,0]-d['nocross'][768:,:,0]).mean(),abs(d['S'][768:,0]-d['noslow'][768:,0]).mean()])
    for j in range(3):
        ix=np.r_[np.arange(768+128*j,896+128*j),np.arange(1152+128*j,1280+128*j)]
        for h,e in enumerate([d['P'][ix]-x[ix,:,None],d['S'][ix]-x[ix].mean(1)[:,None]]):
            n=j*2+h
            assert np.allclose(np.square(e.reshape(-1,8,12)).mean((0,2)),r['cost'][n])
            for ex in r['data'][n]:
                i,t=ex['i'],ex['t']
                assert i in ix and np.array_equal(ex['pred'],d['S'][i] if h else d['P'][i,t])
                assert np.array_equal(ex['truth'],x[i].mean(0) if h else x[i,t])
print('effect',np.mean(effects,0))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([855,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in range(6):print(i,a[i,1:,1:3].round(6),np.flatnonzero(d[:,i,1+i%2]<=0))
