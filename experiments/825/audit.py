from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    P,A,U,F,R=[D[h] for h in 'PAUFR']
    im=digits(k)[2656:]
    X,Y,B,C,mask=views(im)
    rgen=np.random.default_rng([825,k])
    a=rgen.integers(2,size=416)
    s=1-a+2*rgen.integers(2,size=416)
    pick=rgen.integers(4,size=416)
    t=np.stack([a,a+2],1)
    T=np.stack([np.stack([z[3+7*h:7+7*h,3:7].T,z[3+7*h:7+7*h,7:11].T],1) for z,h in zip(im,a)])
    assert np.array_equal(T,C[np.arange(416)[:,None],t].transpose(0,2,1,3))
    reward=np.minimum(T[:,:,0],T[:,:,1]).mean(2)
    assert np.array_equal(R.ravel(),reward[np.arange(96),pick[:96]])
    altered=im.copy()
    for i,h in enumerate(a):altered[i,3+7*h:7+7*h,3:11]=99
    G,J,L,M,_=views(altered)
    assert np.array_equal(G,X) and np.array_equal(J,Y) and np.array_equal(L,B)
    assert np.array_equal(M[np.arange(416),s],C[np.arange(416),s])
    t,T,pick,reward=[h[96:] for h in [t,T,pick,reward]]
    assert np.array_equal(A[:,6]//2,P[:,4].argmax(1))
    H=F-F.mean(0)
    W=H.T@np.linalg.solve(H@H.T+.01*np.square(H).sum()*np.eye(96),R-R.mean())
    b=R.mean()-F.mean(0)@W
    Z=np.repeat(U[:,None],9,1)
    for i in range(8):Z[:,i,i//2,i%2]=T[:,i//2,i%2]
    V=(product(Z)@W+b).squeeze(-1)
    assert np.allclose(V[np.arange(320)[:,None],A],P)
    val=reward[np.arange(320)[:,None],V[:,:8].argmax(2)]
    assert np.allclose(val.max(1),val[np.arange(320),A[:,5]])
    hidden=T.copy();hidden[np.arange(4)!=pick[:,None]]=39
    _,check=attention(U,t,hidden,pick,-reward,(F,R),k)
    assert np.array_equal(check[:,:5],A[:,:5])
    c=P.argmax(2)
    assert np.allclose(r['change'],(c!=c[:,4:5]).mean(0)) and np.allclose(r['agree'],(A==A[:,:1]).mean(0))
    for j,m in enumerate([0,160]):
        for l,loss in enumerate([reward.max(1)[:,None]-reward[np.arange(320)[:,None],c],((P-reward[:,None])**2).mean(2)]):
            assert np.allclose(r['cost'][2*j+l],loss[m:].mean(0))
            for e,i in zip(r['data'][2*j+l],[m,m+loss[m:,0].argmax()]):
                assert e['i']==i and np.array_equal(e['pred'],P[i]) and np.array_equal(e['truth'],reward[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([825,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print(a[:2].round(5))
for h in ['agree','change']:print(h,np.mean([r[h] for r in rows],0))
for i in range(1,7):print(i,np.flatnonzero(d[:,0,i]<=0))
