from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    P=np.load(here/f'out{k}.npy');parts=list(paired(k))
    for l in [0,1,2,3,5,6,8]:
        assert np.array_equal(parts[0][l],parts[1][l])
    _,_,_,g,rules=stream(k,4)
    rng=np.random.default_rng([812,k]);order=rng.permutation(4)
    flip=rng.random((8192,4))<.025;flip[:,order[-1]]=0
    C=rng.integers(2,size=(8192,4));rel=rng.integers(2,size=4)
    saved=rel^(flip[:3072].sum(0)%2)
    assert (parts[0][-1]==saved).all() and (parts[1][-1][:,order[-1]]==saved[order[-1]]).all()
    assert np.array_equal(P[0,:,5],P[1,:,5])
    for b,(X,Y,s,x,y,t,q,T,h,H) in enumerate(parts):
        assert (s!=t).all()
        c=np.random.default_rng([817,k]).integers(2,size=(512,4))
        assert (h==(t!=order[-1])).all()
        def res(u,a,v):
            idx=rules[1,a,c[np.arange(512),g[1,a]]^H[np.arange(512),a]]
            return v-u[np.arange(512)[:,None,None],np.arange(4)[None,:,None],idx[:,None,:]]
        if not b:e,f=res(x,s,y),res(q,t,T)
        else:assert np.allclose(e,res(x,s,y)) and np.allclose(f,res(q,t,T))
        reg=T[:,:,0].max(1)[:,None]-T[np.arange(512)[:,None],P[b,:,:,:,0].argmax(2),0]
        err=np.square(P[b]-T[:,None]).mean((2,3))
        for m,mask in enumerate([np.ones(512,bool),h,~h]):
            z=np.flatnonzero(mask)
            for j,V in enumerate([reg,err]):
                i=b*6+m*2+j
                assert np.allclose(r['cost'][i],V[z].mean(0))
                for ex,l in zip(r['data'][i],[z[0],z[V[z,0].argmax()]]):
                    assert ex['i']==l and np.array_equal(ex['truth'],T[l]) and np.array_equal(ex['pred'],P[b,l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([817,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print(a[[0,1,2,3,8,9],1:,1:3].round(5))
for i in [0,1,2,3,8,9]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [2,3,5]])
