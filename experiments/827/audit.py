from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    P,A,R,H,U,L=[D[h] for h in ['P','A','R','shadow','now','labels']]
    X,Y,T,keep,s,probe=changes(k)
    assert (keep.sum(1)==2).all()
    rng=np.random.default_rng([826,k])
    configs=np.array([[(i>>j)&1 for j in range(4)] for i in range(16)])
    two=configs.sum(1)==2
    rng.choice(configs[~two],2048);rng.choice(configs[two],2048)
    perm=rng.permutation(4)
    c=np.random.default_rng([827,k]).choice(configs[two],6144)
    assert np.array_equal(1-keep[:2048],c[:2048,perm]) and np.array_equal(keep[4096:],c[4096:,perm])
    chosen=R.argmax(2)
    for h in (0,2,3,4):chosen[probe,h]=s[probe]
    assert np.array_equal(chosen,A) and np.array_equal(A[:,5],s)
    assert np.array_equal(P[A[:,:,None]!=np.arange(4)],H[A[:,:,None]!=np.arange(4)])
    i=np.arange(len(X))[:,None];j=np.arange(6)
    speed=T[i,1,A]
    target=(((speed-H[i,j,A])**2)-((speed-P[i,j,A])**2)).mean((2,3))
    target[:,3]=np.square(T[i,0,A]-U[i,j,A]).mean((2,3))[:,3]
    assert np.allclose(L,target)
    loss=np.square(T[:,None,1]-P).reshape(6144,6,64).mean(2)
    for h,idx in enumerate([np.arange(6144)]+[np.arange(t+a,t+b) for a,b in [(1024,2048),(0,256)] for t in (0,2048,4096)]):
        assert np.allclose(loss[idx].mean(0),r['cost'][h])
        assert np.allclose(keep[idx[:,None],A[idx]].mean(0),r['hit'][h])
        for e,u in zip(r['data'][h],[idx[0],idx[loss[idx,0].argmax()]]):
            assert e['i']==u and np.array_equal(e['pred'],P[u]) and np.array_equal(e['truth'],T[u,1])
            assert np.array_equal(e['observed'],T[u,0,A[u]]) and np.array_equal(e['rank'],R[u])
    if k==0:
        m=restore(k);predictions(m,environment(k))
        x,y,_,_,s0=challenge(k)
        old=features(m,x[:2048,0],y[:2048,0])[0].reshape(2048,64)
        new=features(m,X[:,0],Y[:,0])[0].reshape(6144,64)
        train=np.load(here.parent/'826/raw0.npz')['train']
        for t in [0,64,512,2112,4480,6080]:
            for j in range(5):
                if j==4 or not t:f,ac,l=old,s0[:2048],train[:,int(j==3)]
                else:
                    mask=probe[:t] if j==2 else np.ones(t,bool)
                    ok=np.r_[np.ones(2048,bool),mask][-512:]
                    f=np.vstack([old,new[:t]])[-512:][ok]
                    ac=np.r_[s0[:2048],A[:t,j]][-512:][ok]
                    l=np.r_[train[:,int(j==3)],L[:t,j]][-512:][ok]
                assert np.allclose(upper(np.vstack([f,new[t:t+64]]),ac,l),R[t:t+64,j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([827,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print(a[0].round(5));print(a[1:4,5,1:3].round(5))
print(np.mean([r['hit'] for r in rows],0).round(3))
for i in range(1,6):print(i,np.flatnonzero(d[:,0,i]<=0))
for j in [4,5]:
    print('vs self',j,np.percentile((v[:,:,j]-v[:,:,1])[idx].mean(1),[2.5,97.5],axis=0).round(5))
