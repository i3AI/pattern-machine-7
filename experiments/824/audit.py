from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    P,A,U,F,R=[D[h] for h in 'PAUFR']
    X,Y,s,x,y,t,Q,T,pick,reward,_=environment(k,True)
    assert not set(map(tuple,np.sort(t,axis=1)))&set(map(tuple,np.sort(environment(k)[5][:224],axis=1)))
    assert np.allclose(P[:,4],np.load(here.parent/f'823/duo{k}.npy')[:,-1])
    H=F-F.mean(0)
    W=H.T@np.linalg.solve(H@H.T+.01*np.square(H).sum()*np.eye(96),R-R.mean())
    b=R.mean()-F.mean(0)@W
    Z=np.repeat(U[:,None],9,1)
    for i in range(8):Z[:,i,i//2,i%2]=T[:,i//2,i%2]
    V=(product(Z)@W+b).squeeze(-1)
    assert np.allclose(V[np.arange(512)[:,None],A],P)
    val=reward[np.arange(512)[:,None],V[:,:8].argmax(2)]
    assert np.allclose(val.max(1),val[np.arange(512),A[:,5]])
    hidden=T.copy();hidden[np.arange(4)!=pick[:,None]]=39
    _,check=attention(U,t,hidden,pick,-reward,(F,R),k)
    assert np.array_equal(check[:,:5],A[:,:5])
    c=P.argmax(2)
    assert np.allclose(r['change'],(c!=c[:,4:5]).mean(0)) and np.allclose(r['agree'],(A==A[:,:1]).mean(0))
    for j,m in enumerate([0,256]):
        for l,loss in enumerate([reward.max(1)[:,None]-reward[np.arange(512)[:,None],c],((P-reward[:,None])**2).mean(2)]):
            assert np.allclose(r['cost'][2*j+l],loss[m:].mean(0))
            for e,i in zip(r['data'][2*j+l],[m,m+loss[m:,0].argmax()]):
                assert e['i']==i and np.array_equal(e['pred'],P[i]) and np.array_equal(e['truth'],reward[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([824,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print(a[:2].round(5))
for h in ['agree','change']:print(h,np.mean([r[h] for r in rows],0))
for i in range(1,6):print(i,np.flatnonzero(d[:,0,i]<=0))
