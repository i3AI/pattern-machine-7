from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
seen=set()
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    x,ids=source(k);p=load('pred');m=load('maps');f=load('fast')
    assert np.array_equal(ids,load('ids')) and len(set(ids))==1024 and not seen.intersection(ids)
    seen.update(ids)
    assert p.min()>=0 and p.max()<=1
    def fit(X,Y):return np.linalg.solve(X.T@X+.5*np.eye(X.shape[1]),X.T@Y)
    for t in (0,8,10):
        assert np.allclose(f[801,t],fit(patch(x[801,t]),x[801,t+1]))
    for l in range(2):
        X=np.column_stack([f[:768,l:11+l].reshape(-1,4),np.ones(768*11)])
        Y=f[:768,1-l:12-l].reshape(-1,4);B=fit(X,Y)
        U=f[768:,:11]
        for h in range(2):
            U=np.concatenate([U,np.ones_like(U[:,:,:1])],2)@B
            assert np.allclose(U,m[768:,:,h,l])
    X=np.concatenate([patch(x[:,:11])[...,:3],patch(x[:,1:12])],-1)
    now=np.repeat(x[:,1:12,None],3,axis=2)
    for h in range(2):
        G=np.concatenate([m[:,:,h],f[:,:11,None]],2)
        now=(patch(now)*G[:,:,:,None,:]).sum(-1).clip(0,1)
        assert np.allclose(now,p[:,:,h,:3]) and np.array_equal(p[:,:,h,3],x[:,1:12])
        Y=x[:,2+h:13+h]
        for j,A in enumerate([X,np.concatenate([X,p[:,:,h,0,:,None]],-1)]):
            B=fit(A[:768].reshape(-1,7+j),Y[:768].ravel())
            assert np.allclose((A[768:]@B).clip(0,1),p[768:,:,h,4+j])
        for i,(lo,hi) in enumerate([(768,1024),(0,64)]):
            e=((p[lo:hi,:,h]-Y[lo:hi,:,None])**2).mean(-1)
            assert np.allclose(e.mean((0,1)),s[k,2*i+h])
            for o in r['data'][2*i+h]:
                a,t=o['i'],o['t'];assert lo<=a<hi and np.allclose(p[a,t,h],o['pred']) and np.allclose(Y[a,t],o['true']) and np.allclose(o['x'],x[a])
            assert np.isclose(e[a-lo,t,0],e[:,:,0].max())
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([761,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6),a[:2,:,1:4].round(6))
diff=v[:,:2,4]-v[:,:2,5]
print(np.quantile(diff[idx].mean(1),[.025,.975],0))
for i in range(2):print('vs direct misses',np.flatnonzero(d[:,i,4]<=0),'plus misses',np.flatnonzero(diff[:,i]<=0))
