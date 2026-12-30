from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    saved=np.load(here/f'pred{k}.npy')
    assert np.allclose(s[k].reshape(12,2,2,2,6).mean(0).reshape(8,6),r['cost'])
    raw=stream(k)[:-1].reshape(68,256,4,8);mem=Memory();shadow=Memory();worst=np.zeros(4)
    for j,(x,v,a) in enumerate(trials(k)):
        assert np.allclose(4*H.T@x,raw[j]) and (v.sum((1,2))==24).all() and v[:,0].all()
        if j>=44:
            for u,A in enumerate([a,np.eye(3)[abs(a).argmax(2)]]):
                truth=np.stack([(x[4+lag:252+lag,1:]*A[:,i+1,:,None]).sum(1) for i,lag in enumerate([1,4])],1)
                p=saved[j-44,u]
                e=((p-truth[:,:,None])**2).mean(-1)
                assert np.allclose(e.mean(0),s[k,j-44,u],atol=1e-8)
                i=2*(j%2)+u;worst[i]=max(worst[i],e[:,:,0].mean(1).max())
                for o in r['data'][i]:
                    if o['t']!=j:continue
                    z=o['j']-4;assert np.allclose(o['p'],p[z],atol=1e-7) and np.allclose(o['target'],truth[z])
                    assert np.allclose(o['y'],A[z,0]@x[z+4,1:]) and np.allclose(o['past'],x[z:z+4,0])
                    if u==0:
                        aa,C,reg=mem.read()
                        prior,R,_=prepare((aa,C,reg),'Joint',x[z:z+4,0].reshape(1,32),x[z+4:z+5,0])
                        B=np.kron(A[z,0][None],np.eye(8))
                        obs=B@R[:24,:24]@B.T+reg*np.eye(8)
                        est=prior[0,24:]+R[24:,:24]@B.T@np.linalg.solve(obs,o['y']-B@prior[0,:24])
                        assert np.allclose([A[z,l+1]@est.reshape(2,3,8)[l] for l in range(2)],p[z,:,0],atol=1e-7)
        mem.learn(x,v);shadow.learn(np.where(v,x,777),v)
        if j==0:
            for left,right in [(0,33),(41,44),(55,78),(67,101)]:
                def single(i):
                    return np.concatenate([x[i:i+4,0].flatten(),x[i+4].flatten(),x[i+5,1:].flatten(),x[i+8,1:].flatten()]),np.concatenate([v[i:i+4,0].flatten(),v[i+4].flatten(),v[i+5,1:].flatten(),v[i+8,1:].flatten()])
                pairs=[z[[left,right]] for z,w in map(single,range(248)) if w[left] and w[right]]
                assert len(pairs)==mem.n[left,right] and np.isclose(np.prod(pairs,axis=1).sum(),mem.p[left,right])
    for i,(_,o) in enumerate(r['data']):assert np.isclose(((np.array(o['p'])[:,0]-o['target'])**2).mean(),worst[i])
    for key in ['n','s','p']:assert np.array_equal(getattr(mem,key),getattr(shadow,key))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([745,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(7))
print('given upper pct',-100*a[:,5,1]/v[:,:,5].mean(0))
print('familiar upper pct',-100*a[[2,3,6,7],1,1]/v[:,[2,3,6,7],1].mean(0))
for i in (0,4):
 x=d[:,i:i+2].mean(1)
 print('pooled',x.mean(0),np.quantile(x[idx].mean(1),[.025,.975],axis=0))
 for j in range(1,6):print(j,np.flatnonzero(x[:,j]<=0))

