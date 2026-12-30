from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,o=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    m=d['mask'];p=d['P']
    assert (m.sum(3)==6).all() and (m[1536:]==(o[1536:,:,None]<6)).all() and (m[:,:,3]==(o<6)).all()
    for l in [0,1,2]:
        score=d['risk'][:1536,:,l] if l<2 else d['cal'][:1536]
        h=m[:1536,:,l]
        forced=o[:1536]<(0 if l==1 else 3)
        assert h[forced].all()
        assert (np.where(h&~forced,score,np.inf).min(2)>=np.where(~h,score,-np.inf).max(2)).all()
    with np.load(here.parent/f'857/raw{k}.npz') as old:
        q=np.r_[old['buf'][-2:].ravel(),1,old['prior'],old['up']]
        assert np.allclose(np.clip(.5+old['upper']@q,0,1),d['S'][0])
        if k==0:
            for l in range(4):
                z=np.where(m[:64,:,l],x[:64],73.)
                alt=live(old,z,o[:64])
                for key in ['P','risk','mask']:assert np.array_equal(alt[key][:,:,l],d[key][:64,:,l])
            for t in [0,101,2005]:
                i,j=divmod(t,8)
                score=np.stack([d['risk'][i,j,0],d['risk'][i,j,1],d['cal'][i,j]])
                for l,a in enumerate(score):
                    rank=o[i,j]
                    s=sorted(range(12),key=lambda b:(l!=1 and rank[b]>=3,-a[b],rank[b]))
                    assert set(s[:6])==set(np.flatnonzero(m[i,j,l]))
    for j in range(3):
        for a,cycles in enumerate([[2,3],[4]]):
            ix=np.hstack([np.arange(128)+384*b+128*j for b in cycles])
            if not a:assert np.allclose(r['coverage'][j],m[ix].mean((0,1)))
            for l,z in enumerate([p[ix],np.where(m[ix],x[ix,:,None],p[ix]),d['S'][ix]]):
                err=z-(x[ix].mean(1)[:,None] if l==2 else x[ix,:,None])
                n=j*6+a*3+l
                assert np.allclose((err.reshape(-1,4,12)**2).mean((0,2)),r['cost'][n])
                for ex in r['data'][n]:
                    i,t=ex['i'],ex['t']
                    assert i in ix and np.array_equal(ex['pred'],d['S'][i] if l==2 else p[i,t])
                    assert np.array_equal(ex['truth'],x[i].mean(0) if l==2 else x[i,t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([858,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in range(18):
 if i%6<4:print(i,a[i,1:,1].round(6),np.flatnonzero(d[:,i,3]<=0))
print('minimum coverage',np.mean([np.min(r['coverage'],axis=2) for r in rows],0))
