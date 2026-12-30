from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');seen=set()
for k,r in enumerate(rows):
    x,ids=source(k)
    assert not seen.intersection(ids) and len(set(ids))==960;seen.update(ids)
    p,C,b,z,a,h,g=[np.load(here/f'{key}{k}.npy') for key in keys]
    u=x.reshape(-1,4,4);y=u[:,k%4];X=np.delete(u,k%4,axis=1)
    assert np.allclose(p[:,6],b.clip(0,1)) and np.allclose(C.mean((1,2)),a[:,4]) and np.all(g[:,[1,3]]==0)
    for i,(phase,length) in enumerate([(v,4480) for v in range(5)]+[(2,512),(4,512)]):
        t=phase*4480;end=t+length-1
        e=((p[t:end]-y[t+1:end+1,None])**2).mean(2)
        assert np.allclose(e.mean(0),s[k,i])
        for o in r['data'][i]:
            q=o['t'];assert t<=q<end and np.allclose(X[q],o['x']) and np.allclose(p[q],o['pred']) and np.array_equal(y[q+1],o['true']) and np.allclose(g[q],o['down'])
        assert np.isclose(e[q-t,0],e[:,0].max())
    print(k,np.sum(np.all(z[:,0]==0,0)),np.max(abs(z[-1024:,0]),axis=0).round(2))
    for block in [1,70,140,211,349]:
        t=64*block;w=.9**(block-1-np.arange(1,t)//64)
        wt=.9**(block-1-np.arange(t)//64)
        assert np.allclose(C[t],X[t]-np.average(X[:t],0,weights=wt))
        Q=np.column_stack([y,np.ones(len(y))]);A=Q[:t-1]
        assert np.allclose(Q[t]@np.linalg.solve((A.T*w)@A+.5*np.eye(5),(A.T*w)@y[1:t]),b[t])
        E=y[1:t]-b[:t-1];R=a[:t-1]
        W=((R.T*w)@E)/(.5+(R**2).T@w)[:,None]
        assert np.allclose((b[t]+a[t,:,None]*W).clip(0,1),p[t,:5])
        assert np.allclose(W@E[-1]/np.linalg.norm(W,axis=1).clip(1e-12),h[t-2])
        for j in (0,1):
            U=(w*h[:t-1,j])@z[:t-1,j]
            assert np.isclose(z[t,j]@U/max(1e-12,np.linalg.norm(U)),a[t,j])
        for j in (0,2,4):
            l=(w*g[:t-1,j,0])@C[:t-1,0]
            assert np.isclose(C[t,0]@l/max(1e-12,np.linalg.norm(l)),z[t,j,0])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([777,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6))
for i in (3,4):
    for j in range(1,8):print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
