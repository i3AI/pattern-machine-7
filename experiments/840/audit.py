from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=dict(np.load(here/f'raw{k}.npz'))
    y,m,t=stream(k)
    x,v,h=[z.reshape(-1,16,12) for z in (y,m,t)]
    hidden=~(v|h);P=D['P']
    assert (v.sum(2)==6).all() and (h.sum(2)==3).all() and (hidden.sum(2)==3).all()
    assert np.isfinite(P).all() and np.array_equal(P[:,4],D['F'])
    if k==0:
        z=y.copy();z[~m]=13.
        with np.load(here.parent/'839/raw0.npz') as old:
            alt=forward(old,z,m)
        for name in alt:assert np.array_equal(alt[name],D[name])
        z=x.copy();z[hidden]=33.
        alt=repair(z,v,h,D)
        for name in alt:assert np.array_equal(alt[name],D[name])
        z[400:][h[400:]]=7.
        alt=repair(z,v,h,D)
        assert np.array_equal(alt['P'][:401],P[:401])
        base,extra,local=features(x,v,D)
        for i in [1,127,129,512,767]:
            for j in range(4):
                a=np.concatenate([base,np.broadcast_to(extra[:,j,None,:,None],(*x.shape,1))],3)
                start=max(0,i-128)
                sel=h[start:i];f=a[start:i][sel]
                b=(x[start:i]-D['F'][start:i])[sel]
                w=np.linalg.lstsq(np.vstack([f,np.eye(10)*np.sqrt(.01*len(b))]),np.r_[b,np.zeros(10)],rcond=None)[0]
                assert np.allclose(w,D['w'][i,j])
                assert np.allclose(P[i,j],np.clip(D['F'][i]+a[i]@w,0,1))
    for j in range(3):
        b=np.r_[np.arange(384+j*64,448+j*64),np.arange(576+j*64,640+j*64)]
        u=hidden[b]
        out=P[b].transpose(0,2,3,1)
        pred=(out*u[:,:,:,None]).sum(1)/np.maximum(1,u.sum(1))[:,:,None]
        truth=(x[b]*u).sum(1)/np.maximum(1,u.sum(1))
        err=(out[u]-x[b][u,None])**2
        a=u.any(1)
        assert np.allclose(err.mean(0),r['cost'][j*2])
        assert np.allclose(np.square(pred[a]-truth[a,None]).mean(0),r['cost'][j*2+1])
        for l in (0,1):
            for ex in r['data'][j*2+l]:
                i=ex['i'];assert i in b and np.array_equal(ex['pred'],P[i]) and np.array_equal(ex['truth'],x[i])
                assert np.array_equal(ex['mask'],hidden[i]) and np.array_equal(ex['x'],np.where(v[i],x[i],-1))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([840,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for h in range(6):print(h,a[h,1:,1:3].round(6),[np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,4)])
