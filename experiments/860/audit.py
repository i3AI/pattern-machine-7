from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,m,src,age,idx=stream(k)
    for j in range(3):
        for l in range(12):assert np.array_equal(idx[src[:,l]==j,l],np.arange(192))
    for h,n in enumerate([3,12]):
        d=dict(np.load(here/f'raw{k}_{n}.npz'))
        assert np.allclose(d['links'].sum(3),1) and (m.sum(3)==6).all()
        assert not d['links'][:,:3].diagonal(axis1=2,axis2=3).any()
        if n==3:small=d
        else:assert np.allclose(d['P'][:,3,:3],small['P'][:,3])
        with np.load(here.parent/f'859/raw{k}.npz') as old:
            assert np.allclose(d['P'][0,:,:,0],np.clip(.5+old['fast'][1]@d['q'][0,0,0],0,1))
            if k==0:
                alt=population(old,np.where(m[:64,:n],x[:64,:n],99),m[:64,:n],(src[:64,:n]+np.arange(n))%3)
                for a in ['P','S','links']:assert np.array_equal(alt[a][:,:4],d[a][:64,:4])
        for i in [5,127,192,421,575]:
            for u,y in enumerate([d['P'][i-3:i+1,0]-.5,np.where(m[i-3:i+1,:n],x[i-3:i+1,:n]-.5,0)]):
                f=y.mean((0,2))
                dist=np.linalg.norm(f[:,None]-f[None],axis=2);np.fill_diagonal(dist,np.inf)
                assert np.array_equal(d['links'][i,u].argmax(1),dist.argmin(1))
        for j in range(2):
            mask=age[:,:n]<4 if j==0 else age[:,:n]>=4
            mask[:192]=False
            for l in [0,1]:
                row=4*h+2*j+l
                p=d['S'].transpose(0,2,1,3) if l else d['P'].transpose(0,2,3,1,4)
                y=x[:,:n].mean(2) if l else x[:,:n]
                e=(p[mask]-y[mask][...,None,:])**2
                assert np.allclose(e.reshape(-1,5,12).mean((0,2)),r['cost'][row])
                for ex in r['data'][row]:
                    i,a,t=ex['i'],ex['j'],ex['t']
                    assert mask[i,a] and np.allclose(ex['truth'],y[i,a] if l else y[i,a,t])
                    assert np.array_equal(ex['pred'],p[i,a] if l else p[i,a,t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([860,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in range(8):
    print(i,a[i,1:,1:3].round(6),np.flatnonzero(d[:,i,3]<=0))
    if i%2==0:print('match',np.mean([r['diag'][i]['match'] for r in rows],0),'availability',np.mean([r['diag'][i]['available'] for r in rows]))
