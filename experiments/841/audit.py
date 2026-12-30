from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=dict(np.load(here/f'raw{k}.npz'))
    y,m,t=stream(k)
    x,v,h=[z.reshape(-1,16,12) for z in (y,m,t)]
    hidden=~(v|h);P=D['P']
    assert (v.sum(2)==6).all() and (h.sum(2)==3).all() and (hidden.sum(2)==3).all()
    assert (v[384:]==v[384:,:1]).all() and ((v[384:]!=np.roll(v[384:],1,2)).sum(2)==2).all()
    for name in ('axes','maps','w'):assert np.all(D[name][384:]==D[name][384])
    if k==0:
        z=y.copy();z[~m]=13
        with np.load(here.parent/'840/raw0.npz') as old:alt=forward(old,z,m)
        for name in alt:assert np.array_equal(alt[name],D[name])
        z=x.copy();z[hidden|((np.arange(len(x))[:,None,None]>=384)&h)]=33
        for alt in [forecast(z,v,h,D,k),repair(z,v,h,D)]:
            for name in alt:assert np.array_equal(alt[name],D[name])
        z=x.copy();z[128:]=12
        assert np.array_equal(forecast(z,v,h,D,k)['advance'][:129],D['advance'][:129])
        for i in [16,128,384,767]:
            end=min(i,384)
            past=np.where(v,x-.5,0)
            u=np.concatenate([past[:end-2],past[1:end-1]],1).transpose(0,2,1).reshape(-1,32)
            u=np.c_[u,np.ones(len(u))]
            w=np.where(h,x-.5,0)[2:end].transpose(0,2,1).reshape(-1,16)*4
            B=np.linalg.lstsq(np.vstack([u,np.eye(33)*np.sqrt(.01*len(u))]),np.vstack([w,np.zeros((33,16))]),rcond=None)[0]
            assert np.allclose(B,D['maps'][i])
            dir=np.linalg.svd(u@B,full_matrices=False)[2][0]
            f=np.c_[past[i-2:i].reshape(32,12).T,np.ones(12)]@B
            assert np.allclose(np.clip(np.outer(dir,f@dir)+.5,0,1),D['advance'][i,0])
            base=features(x,v,D)[0]
            a=np.concatenate([base,D['advance'][:,0,:,:,None]-.5],3)
            s=slice(max(0,end-128),end)
            q=a[s][h[s]];b=(x-D['F'])[s][h[s]]
            c=np.linalg.solve(q.T@q+.01*len(q)*np.eye(10),q.T@b)
            assert np.allclose(np.clip(D['F'][i]+a[i]@c,0,1),P[i,0])
    for j in range(3):
        b=np.r_[np.arange(384+j*64,448+j*64),np.arange(576+j*64,640+j*64)]
        for l,out in enumerate([D['advance'],P]):
            u=hidden[b]
            e=(out[b].transpose(0,2,3,1)[u]-x[b][u,None])**2
            assert np.allclose(e.mean(0),r['cost'][j*2+l])
            for ex in r['data'][j*2+l]:
                i=ex['i'];assert i in b and np.array_equal(ex['pred'],out[i]) and np.array_equal(ex['truth'],x[i])
                assert np.array_equal(ex['mask'],hidden[i]) and np.array_equal(ex['x'],np.where(v[i],x[i],-1))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([841,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for h in range(6):print(h,a[h,1:,1:3].round(6),np.flatnonzero(d[:,h,1]<=0))
