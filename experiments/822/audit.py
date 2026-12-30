from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    d=environment(k);X,Y,s,x,y,t,Q,T,pick,reward,pay=d
    Z,P=[np.load(here/f'{l}{k}.npy') for l in ('z','out')]
    assert not (t==s[:,None]).any() and (t[:,0]!=t[:,1]).all()
    A,B=[set(map(tuple,np.sort(u,axis=1))) for u in [t[:224],t[224:]]]
    assert len(A)==len(B)==3 and not A&B
    assert np.allclose(reward,np.einsum('tni,ij,tnj->tn',T[:,:,0],pay,T[:,:,1])/4)
    assert np.array_equal(Z[:,1],Q[128:]) and np.array_equal(Z[:,-1],T[128:])
    if k==0:
        T=T.copy();T[np.arange(4)[None,:]!=pick[:,None]]=37
        altered=predictions(restore(k),(*d[:7],T,pick,None,None))
        assert np.array_equal(altered[:,:4],Z[:,:4])
    for l,n in enumerate([32,96]):
        idx=np.arange(n);u=pick[idx+128];v=reward[idx+128,u]
        for j,c in enumerate([0,1,0,2,3,4]):
            z=Z[:,c].copy()
            if j==2:
                for h in [slice(0,n),slice(96,None)]:z[h,:,1]=np.roll(z[h,:,1],1,0)
            f=np.einsum('abi,abj->abij',z[:,:,0],z[:,:,1]).reshape(480,4,16)/4
            train=f[idx,u];a=train.mean(0);h=train-a
            w=np.linalg.solve(h.T@h+.01*(h*h).sum()*np.eye(16),h.T@(v-v.mean()))
            assert np.allclose(P[l,:,j],v.mean()+(f[96:]-a)@w)
        truth=reward[224:]
        reg=truth.max(1)[:,None]-truth[np.arange(384)[:,None],P[l].argmax(2)]
        for h,H in enumerate([reg,((P[l]-truth[:,None])**2).mean(2)]):
            assert np.allclose(H.mean(0),r['cost'][2*l+h])
            for ex,j in zip(r['data'][2*l+h],[0,H[:,0].argmax()]):
                assert ex['i']==j and np.array_equal(ex['pred'],P[l,j]) and np.array_equal(ex['truth'],truth[j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([822,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print('responses',np.mean([r['old'] for r in rows],0));print(v.mean(0).round(5));print(a[:,1:,1:3].round(4))
for i in range(4):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
