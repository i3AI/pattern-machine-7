from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,o=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    m=d['mask'];p=d['P']
    assert (m.sum(3)==6).all() and (m|(o[:,:,None]>=3)).all() and np.array_equal(m[:,:,4],o<6)
    assert not d['gain'][~m].any() and not d['gain'][:,7].any()
    with np.load(here.parent/f'858/raw{k}.npz') as old:
        w=old['fast'][0].copy();t=old['tail'][0,-2:].copy()
        q=np.r_[t.ravel(),1,old['last'][0],d['S'][0,0]-.5]
        assert np.allclose(.5+np.clip(w@q,-.5,.5),p[0,0])
        if k==0:
            for l in range(5):
                z=np.where(m[:32,:,l],x[:32],88.)
                alt=live(old,z,o[:32])
                for key in ('P','gain','value','mask'):assert np.array_equal(alt[key][:,:,l],d[key][:32,:,l])
            for j in range(7):
                f=p[0,j,0];y=x[0,j];gate=m[0,j,0]
                ix=o[0,j+1]<3
                for i in [*np.flatnonzero(gate),-1]:
                    a=gate.copy()
                    if i>=0:a[i]=False
                    wp=w+.175*np.outer((y-f)*a,q)/(1+q@q)
                    b=np.r_[t[1],(y-.5)*a,1,f-.5,d['S'][0,0]-.5]
                    est=np.clip(.5+wp@b,0,1)
                    gain=10*(((est-x[0,j+1])[ix]**2).mean()-((p[0,j+1,0]-x[0,j+1])[ix]**2).mean())
                    if i>=0:assert np.isclose(gain,d['gain'][0,j,0,i])
                    else:assert np.allclose(est,p[0,j+1,0])
                t[0]=t[1];t[1]=(y-.5)*gate
                q=b;w=wp
    for j in range(3):
        ix=np.r_[np.arange(128)+768+j*128,np.arange(128)+1152+j*128]
        for l,z in enumerate([p[ix,1:],np.where(m[ix,1:],x[ix,1:,None],p[ix,1:]),d['S'][ix]]):
            err=z-(x[ix].mean(1)[:,None] if l==2 else x[ix,1:,None])
            n=j*3+l
            assert np.allclose((err.reshape(-1,5,12)**2).mean((0,2)),r['cost'][n])
            for ex in r['data'][n]:
                i,t=ex['i'],ex['t']
                assert i in ix and np.array_equal(ex['pred'],d['S'][i] if l==2 else p[i,t])
                assert np.array_equal(ex['truth'],x[i].mean(0) if l==2 else x[i,t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([859,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in range(9):print(i,a[i,1:,1].round(6),np.flatnonzero(d[:,i,4]<=0))
print(np.mean([r['diag'] for r in rows],0))
