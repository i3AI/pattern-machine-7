from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,m,v=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    assert x.shape==(2304,8,12) and (m.sum(2)==6).all()
    with np.load(here.parent/f'852/raw{k}.npz') as old:
        assert (d['fast'][6]==old['fast'][1]).all()
        assert np.array_equal(d['past'][0],old['past'][1])
        assert np.allclose(d['P'][0,0],np.clip(.5+old['fast'][1]@np.r_[old['past'][1].ravel(),1],0,1))
        if k==0:
            z=np.where(m,x,77.)
            z[500:]=9.
            alt=learn(old,z[:501],m[:501],(v[:501]+1)%3,k)
            assert np.allclose(d['P'][:500,:,:7],alt['P'][:500,:,:7])
            assert np.allclose(d['S'][:501,:7],alt['S'][:501,:7])
            W=old['fast'][1].copy()
            for i in range(200):
                w=W.copy()
                t=d['past'][i].copy()
                for j in range(8):
                    q=np.r_[t.ravel(),1]
                    f=np.clip(.5+w@q,0,1)
                    assert np.allclose(f,d['P'][i,j,4])
                    w+=.175*np.outer((x[i,j]-f)*m[i,j],q)/(1+q@q)
                    t[0]=t[1];t[1]=(x[i,j]-.5)*m[i,j]
                assert np.allclose((w-W).ravel()/np.linalg.norm(w-W),d['updates'][i])
                W=w
    assert (d['sel'][:,7]==v%3).all()
    assert (d['sel'][:128,:4]==0).all()
    assert np.array_equal(d['sel'][128:,:4],np.einsum('bij,bj->bi',d['axes'][128:],(d['features']-d['center'])[128:])>0)
    for i in [128,768,1600,2240]:
        s=slice(max(i-768,0),i)
        q=d['features'][s]
        c=(q-q.mean(0)).T@d['updates'][s]
        assert abs(np.linalg.svd(c,full_matrices=False)[0][:,0]@d['axes'][i,0])>.99999
    for j in range(3):
        ix=np.flatnonzero((v>=9)&(v%3==j))
        start=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]])
        assert np.allclose(d['sel'][ix,:4].mean(0),r['routing'][j])
        for l,b in enumerate([ix[ix-start[v[ix]]<8],ix]):
            for h,e in enumerate([d['P'][b]-x[b,:,None],d['S'][b]-x[b].mean(1)[:,None]]):
                n=j*4+l*2+h
                assert np.allclose(np.square(e.reshape(-1,8,12)).mean((0,2)),r['cost'][n])
                for ex in r['data'][n]:
                    i,t=ex['i'],ex['t']
                    assert i in b and np.array_equal(ex['pred'],d['S'][i] if h else d['P'][i,t])
                    assert np.array_equal(ex['truth'],x[i].mean(0) if h else x[i,t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([853,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in range(12):print(i,a[i,1:,1].round(5),np.flatnonzero(d[:,i,4]<=0))
print(np.array([r['routing'] for r in rows])[:,:,0].round(2))
